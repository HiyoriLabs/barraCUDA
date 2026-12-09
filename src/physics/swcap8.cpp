// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.f.

#include "physics/swcap8.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "physics/calc_sds.hpp"

namespace barracuda::swan {

namespace {

// SWCAP8 for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swcap8_body(M& m, fortran::Io& io, const float* /*spcdir_*/, const float* spcsig_,
                              const float* kwave_, const float* ac2_, const int* idcmin_,
                              const int* idcmax_, int isstop, float etot, float* imatda_,
                              float* /*imatra_*/, float* plwcap_, const float* cgo_,
                              float /*ufric*/, const float* /*dep2_*/, float* dissc1_,
                              float* /*dissc0_*/) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& wcap_totals = m.m_wcap;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 3> plwcap(plwcap_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, model::Swcomm3::mdisp});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCAP8");
    }

    if (c3.iwcap != 8) {
        // SWAN passes MSGSTR, a CHARACTER*80: the message padded with blanks.
        msgerr(m, io, 4,
               "Value for IWCAP should be 8"
               "                                                     ");
        return;
    }

    if (etot <= 0.F) {
        return;
    }
    if (wcap_totals.etot2 <= 0.F) {
        return;
    }
    if (wcap_totals.etot4 <= 0.F) {
        return;
    }
    if (wcap_totals.actot <= 0.F) {
        return;
    }
    if (wcap_totals.edrktot <= 0.F) {
        return;
    }

    fortran::Automatic<float, 1> wcap({msc});
    fortran::Automatic<float, 1> edens({msc});
    fortran::Automatic<float, 1> anar({msc});
    fortran::Automatic<float, 1> freq({msc});

    // E(f) in m2/Hz and f in Hz, each frequency summing over the directions
    // in SWAN's order.
    fortran::do_concurrent(1, msc, [&](int is) {
        edens(is) = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            edens(is) = edens(is) + spcsig(is) * ac2(id, is, c3.kcgrd(1));
        }
        edens(is) = edens(is) * c3.ddir * (2.0F * c3.pi);
        freq(is) = spcsig(is) / (2.0F * c3.pi);
    });

    // SWAN no longer computes the spreading ANAR, which CALC_SDS ignores.
    fortran::do_concurrent(1, msc, [&](int is) { anar(is) = 1.0F; });

    calc_sds(m, msc, fortran::ArrayView<const float, 1>(edens.data(), {msc}),
             fortran::ArrayView<const float, 1>(freq.data(), {msc}),
             fortran::ArrayView<float, 1>(wcap.data(), {msc}),
             fortran::ArrayView<const float, 1>(anar.data(), {msc}), c4.testfl, kwave, cgo);

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            imatda(id, is) = imatda(id, is) + wcap(is);
            if constexpr (model::kRecordAdddis) {
                dissc1(id, is, 1) = dissc1(id, is, 1) + wcap(is);
            }
            if (c4.testfl) {
                plwcap(id, is, c4.iptst) = -1.F * wcap(is);
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swcap8(model::Sweep& m, fortran::Io& io, const float* spcdir_,
                         const float* spcsig_, const float* kwave_, const float* ac2_,
                         const int* idcmin_, const int* idcmax_, int isstop, float etot,
                         float* imatda_, float* imatra_, float* plwcap_, const float* cgo_,
                         float ufric, const float* dep2_, float* dissc1_, float* dissc0_) {
    swcap8_body(m, io, spcdir_, spcsig_, kwave_, ac2_, idcmin_, idcmax_, isstop, etot, imatda_,
                imatra_, plwcap_, cgo_, ufric, dep2_, dissc1_, dissc0_);
}
#endif

void swcap8(model::Modules& m, fortran::Io& io, const float* spcdir_, const float* spcsig_,
            const float* kwave_, const float* ac2_, const int* idcmin_, const int* idcmax_,
            int isstop, float etot, float* imatda_, float* imatra_, float* plwcap_,
            const float* cgo_, float ufric, const float* dep2_, float* dissc1_, float* dissc0_) {
    swcap8_body(m, io, spcdir_, spcsig_, kwave_, ac2_, idcmin_, idcmax_, isstop, etot, imatda_,
                imatra_, plwcap_, cgo_, ufric, dep2_, dissc1_, dissc0_);
}

}  // namespace barracuda::swan
