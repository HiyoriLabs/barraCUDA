// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/solmat.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

// SOLMAT's solves and clears, with solmat_alias's start of the back
// substitution, the order it needs and a device's stop at the first frequency
// where Aliases (solmat.hpp).
template <bool Aliases>
// nvcc renames anonymous namespaces (-rdc), so GCC stops inlining solve and swaps a NaN operand.
// NOLINTNEXTLINE(misc-use-anonymous-namespace)
static BARRACUDA_HD void solve_frequencies(model::Sweep& m, fortran::Io& io, const int* idcmin_,
                                           const int* idcmax_, float* ac2_, float* imatra_,
                                           float* imatda_, const float* imatua_,
                                           const float* imatla_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatla(imatla_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 2> imatua(imatua_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const int kcgrd = c3.kcgrd(1);

    // Each frequency's system is solved on its own, by the Thomas algorithm
    // over its directions.
    const auto solve = [&](int is) {
        const int id_min = idcmin(is);
        const int id_max = idcmax(is);
        for (int iddum = id_min + 1; iddum <= id_max; ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const int idm1 = fortran::mod(iddum - 2 + mdc, mdc) + 1;
            const float sp = imatda(idm1, is);
            float temp = 0.F;
            if (std::abs(sp) <= 1.E-20F) {
                temp = imatla(id, is) / fortran::sign(1.E-20F, sp);
            } else {
                temp = imatla(id, is) / sp;
            }
            imatda(id, is) = imatda(id, is) - (temp * imatua(idm1, is));
            imatra(id, is) = imatra(id, is) - (temp * imatra(idm1, is));
        }
        int id = fortran::mod(id_max - 1 + mdc, mdc) + 1;
        // The bin the back substitution starts at, which for a frequency with
        // no direction in the sweep may be the previous frequency's.
        const SolmatBin start = Aliases ? solmat_alias(id, is, mdc) : SolmatBin{.id = id, .is = is};
        float sp = imatda(start.id, start.is);
        float temp = 0.F;
        if (std::abs(sp) <= 1.E-20F) {
            temp = fortran::sign(1.E-20F, sp);
        } else {
            temp = sp;
        }
        ac2(start.id, start.is, kcgrd) = imatra(start.id, start.is) / temp;
        for (int j = 1; j <= id_max - id_min; ++j) {
            id = fortran::mod(id_max - j - 1 + mdc, mdc) + 1;
            const int idp1 = fortran::mod(id_max - j + mdc, mdc) + 1;
            sp = imatda(id, is);
            if (std::abs(sp) <= 1.E-20F) {
                temp = fortran::sign(1.E-20F, sp);
            } else {
                temp = sp;
            }
            ac2(id, is, kcgrd) = (imatra(id, is) - (imatua(id, is) * ac2(idp1, is, kcgrd))) / temp;
        }
        if (m.ocpcomm4.itest >= 120 && m.swcomm4.testfl) {
            io.write(printf, "(' SOLMAT: POINT ID_MIN ID_MAX :',3I5)") << kcgrd << id_min << id_max;
            for (int iddum = id_min; iddum <= id_max; ++iddum) {
                id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(printf, "(' IS ID AC2()         :',2I5,2X,E12.4)")
                    << is << id << ac2(id, is, kcgrd);
            }
        }
    };
    // Where solmat_alias moves a frequency's start of the back substitution
    // to the previous frequency, the start reads and writes that frequency's
    // bins after its own solve, so the frequencies are solved in SWAN's order,
    // in an ordinary loop, which a device runs on one lane. That needs a
    // frequency with no direction in the sweep (SWPSEL's IDCMIN 9, IDCMAX -9)
    // and 3, 4 or 6 to 9 directions; elsewhere the frequencies are
    // independent, a DO CONCURRENT, which a device's lanes share out. Every
    // lane looks for an alias. Both loops call solve from one place
    // (do_concurrent_if), so that GCC compiles it on the host as before:
    // called from two, it loaded two products' operands the other way round,
    // and kept the other NaN than gfortran's where two meet. Without Aliases,
    // as the normal device image compiles SOLMAT, the DO CONCURRENT alone.
    if constexpr (Aliases) {
        bool aliased = false;
        if (mdc < 10) {
            for (int is = 1; is <= msc; ++is) {
                const int id = fortran::mod(idcmax(is) - 1 + mdc, mdc) + 1;
                aliased = aliased || solmat_alias(id, is, mdc).is != is;
            }
        }
#ifdef __CUDA_ARCH__
        // Where the first frequency starts at a direction 0 or less, SWAN
        // reads before IMATDA and IMATRA, which the host keeps: a device stops
        // instead. Every lane gets here, and one gives MSGERR's message, which
        // stops the device unless the diagnostic image's ring takes it, as in
        // the serial mode and at the split sweep's writers; a trap follows it
        // there, as at SWBIDW's guard.
        if (mdc < 10 && fortran::mod(idcmax(1) - 1 + mdc, mdc) + 1 <= 0) {
            fortran::on_one_lane([&] {
                msgerr(m, io, 4,
                       "SOLMAT would read before IMATDA: the first frequency has no direction "
                       "in the sweep");
            });
#ifdef BARRACUDA_DEVICE_DIAGNOSTICS
            __trap();
#endif
            return;
        }
#endif
        fortran::do_concurrent_if(!aliased, 1, msc, solve);
    } else {
        fortran::do_concurrent(1, msc, solve);
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        imatra(id, is) = 0.F;
        imatda(id, is) = 0.F;
    });

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 40) {
        io.write(printf, "(' SOLMAT: point :',2I5)")
            << (c3.ixcgrd(1) + m.m_parall.mxf) - 2 << (c3.iycgrd(1) + m.m_parall.myf) - 2;
        io.write(printf, "*");
    }
}

BARRACUDA_HD void solmat(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* ac2_, float* imatra_, float* imatda_, const float* imatua_,
                         const float* imatla_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SOLMAT");
    }
    solve_frequencies<BARRACUDA_DEVICE_HEAVY != 0>(m, io, idcmin_, idcmax_, ac2_, imatra_, imatda_,
                                                   imatua_, imatla_);
}

#if defined(__CUDACC__)
__device__ void solmat_with_aliases(model::Sweep& m, fortran::Io& io, const int* idcmin_,
                                    const int* idcmax_, float* ac2_, float* imatra_, float* imatda_,
                                    const float* imatua_, const float* imatla_) {
    solve_frequencies<true>(m, io, idcmin_, idcmax_, ac2_, imatra_, imatda_, imatua_, imatla_);
}
#endif

}  // namespace barracuda::swan
