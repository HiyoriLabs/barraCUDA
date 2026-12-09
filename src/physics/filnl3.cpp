// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/filnl3.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// FILNL3 for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void filnl3_body(M& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                              float* imatra_, float* imatda_, const float* ac2_,
                              const float* memnl4_, float* plnl4s_, int isstop, float* redc0_,
                              float* redc1_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 3> plnl4s(plnl4s_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 3> memnl4(memnl4_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, model::Swcomm3::mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, model::Swcomm3::mreds});
    const int kcgrd1 = c3.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "FILNL3");
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (testfl) {
                plnl4s(id, is, m.swcomm4.iptst) = memnl4(id, is, kcgrd1);
            }
            if (memnl4(id, is, kcgrd1) > 0.F) {
                imatra(id, is) = imatra(id, is) + memnl4(id, is, kcgrd1);
                if constexpr (model::kRecordAdddis) {
                    redc0(id, is, 1) = redc0(id, is, 1) + memnl4(id, is, kcgrd1);
                }
            } else {
                // swancom4.f:2779, and 2781 with the same result: maxss, 1.E-18 the
                // source.
                imatda(id, is) = imatda(id, is) - memnl4(id, is, kcgrd1) /
                                                      fortran::maxss(ac2(id, is, kcgrd1), 1.E-18F);
                if constexpr (model::kRecordAdddis) {
                    redc1(id, is, 1) =
                        redc1(id, is, 1) +
                        memnl4(id, is, kcgrd1) / fortran::maxss(ac2(id, is, kcgrd1), 1.E-18F);
                }
            }
        }
    });

    if (testfl && itest >= 50) {
        io.write(printf_, "(' FILNL3: ID_MIN ID_MAX MSC ISTOP :',4I6)")
            << idcmin(1) << idcmax(1) << msc << isstop;
        if (itest >= 100) {
            for (int is = 1; is <= isstop; ++is) {
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    io.write(printf_, "(' FILNL3: IS ID MEMNL()          :',2I6,E12.4)")
                        << is << id << memnl4(id, is, kcgrd1);
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void filnl3(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* imatra_, float* imatda_, const float* ac2_, const float* memnl4_,
                         float* plnl4s_, int isstop, float* redc0_, float* redc1_) {
    filnl3_body(m, io, idcmin_, idcmax_, imatra_, imatda_, ac2_, memnl4_, plnl4s_, isstop, redc0_,
                redc1_);
}
#endif

void filnl3(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
            float* imatra_, float* imatda_, const float* ac2_, const float* memnl4_, float* plnl4s_,
            int isstop, float* redc0_, float* redc1_) {
    filnl3_body(m, io, idcmin_, idcmax_, imatra_, imatda_, ac2_, memnl4_, plnl4s_, isstop, redc0_,
                redc1_);
}

}  // namespace barracuda::swan
