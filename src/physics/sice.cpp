// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.f.

#include "physics/sice.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// MSGERR for the module type M, from DO CONCURRENT's body, which is code of
// the host and the device and so can't call MSGERR's host overload itself.
// nvcc makes no device code of the host's instance, whose call it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void msgerr_for(M& m, fortran::Io& io, int lev, const char* string) {
    msgerr(m, io, lev, string);
}

// SICE for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sice_body(M& m, fortran::Io& io, float* imatda_, const int* idcmin_,
                            const int* idcmax_, int isstop, float* dissc1_, float* plice_,
                            float aiceloc, float hiceloc, const float* spcsig_, const float* cg_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, model::Swcomm3::mdisp});
    const fortran::ArrayView<float, 3> plice(plice_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> cg(cg_, {msc, micmax});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SICE");
    }

    // SWAN leaves the coefficients of the other methods unset.
    float c0 = 0.F;
    float c1 = 0.F;
    float c2 = 0.F;
    float c3_ = 0.F;
    float c4_ = 0.F;
    float c5 = 0.F;
    float c6 = 0.F;
    float chf = 0.F;
    float npf = 0.F;
    float nph = 0.F;
    if (c3.iice == 3) {
        c0 = c3.psice(2);
        c1 = c3.psice(3);
        c2 = c3.psice(4);
        c3_ = c3.psice(5);
        c4_ = c3.psice(6);
        c5 = c3.psice(7);
        c6 = c3.psice(8);
    } else if (c3.iice == 4 || c3.iice == 5) {
        // SWAN sets CHF in separate but identical D15 and M18 branches.
        chf = c3.psice(1);
    } else if (c3.iice == 6) {
        chf = c3.psice(1);
        npf = c3.psice(2);
        nph = (0.5F * npf) - 1.0F;
    } else {
        msgerr(m, io, 3, "invalid IICE option");
    }

    fortran::Automatic<float, 1> ki({msc});

    if (aiceloc > 0.F) {
        // The frequencies at once: each its own KI, then its own bins.
        fortran::do_concurrent(1, isstop, [&](int is) {
            const float freq = spcsig(is) / c3.pi2;

            if (c3.iice == 3) {
                ki(is) = (((((c0 + (c1 * freq)) + (c2 * (freq * freq))) +
                            (c3_ * fortran::powi<3>(freq))) +
                           (c4_ * fortran::powi<4>(freq))) +
                          (c5 * fortran::powi<5>(freq))) +
                         (c6 * fortran::powi<6>(freq));
            } else if (c3.iice == 4) {
                ki(is) = (chf * hiceloc) * math::pow(freq, 2.13F);
            } else if (c3.iice == 5) {
                ki(is) = (chf * hiceloc) * fortran::powi<3>(freq);
            } else if (c3.iice == 6) {
                ki(is) = (chf * math::pow(hiceloc, nph)) * math::pow(freq, npf);
            } else {
                msgerr_for(m, io, 3, "invalid IICE option");
            }
        });

        fortran::do_concurrent(1, isstop, [&](int is) {
            const float sicewd = ((2.F * ki(is)) * cg(is, 1)) * aiceloc;

            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                imatda(id, is) = imatda(id, is) + sicewd;
                if (c4.testfl) {
                    plice(id, is, c4.iptst) = -1.F * sicewd;
                }
                if constexpr (model::kRecordAdddis) {
                    dissc1(id, is, 8) = dissc1(id, is, 8) + sicewd;
                }
            }
        });
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void sice(model::Sweep& m, fortran::Io& io, float* imatda_, const int* idcmin_,
                       const int* idcmax_, int isstop, float* dissc1_, float* plice_, float aiceloc,
                       float hiceloc, const float* spcsig_, const float* cg_) {
    sice_body(m, io, imatda_, idcmin_, idcmax_, isstop, dissc1_, plice_, aiceloc, hiceloc, spcsig_,
              cg_);
}
#endif

void sice(model::Modules& m, fortran::Io& io, float* imatda_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, float* plice_, float aiceloc,
          float hiceloc, const float* spcsig_, const float* cg_) {
    sice_body(m, io, imatda_, idcmin_, idcmax_, isstop, dissc1_, plice_, aiceloc, hiceloc, spcsig_,
              cg_);
}

}  // namespace barracuda::swan
