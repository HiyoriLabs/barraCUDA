// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/filbrg.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// FILBRG for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void filbrg_body(M& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                              const int* idcmax_, int isstop, const float* membrg_, float* plbrag_,
                              float* redc0_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> membrg(membrg_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 3> plbrag(plbrag_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, model::Swcomm3::mreds});
    const int kcgrd1 = c3.kcgrd(1);
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "FILBRG");
    }

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

            imatra(id, is) = imatra(id, is) + membrg(id, is, kcgrd1);
            if (c4.testfl) {
                plbrag(id, is, c4.iptst) = membrg(id, is, kcgrd1);
            }
            if constexpr (model::kRecordAdddis) {
                redc0(id, is, 3) = redc0(id, is, 3) + membrg(id, is, kcgrd1);
            }
        }
    });

    if (c4.testfl && itest > 50) {
        io.write(prtest, "(' FILBRG: ID_MIN ID_MAX MSC ISTOP :',4i6)")
            << idcmin(1) << idcmax(1) << msc << isstop;
        if (itest > 100) {
            for (int is = 1; is <= isstop; ++is) {
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    io.write(prtest, "(' FILBRG: IS ID MEMBRG()          :',2i6,e12.4)")
                        << is << id << membrg(id, is, kcgrd1);
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void filbrg(model::Sweep& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                         const int* idcmax_, int isstop, const float* membrg_, float* plbrag_,
                         float* redc0_) {
    filbrg_body(m, io, imatra_, idcmin_, idcmax_, isstop, membrg_, plbrag_, redc0_);
}
#endif

void filbrg(model::Modules& m, fortran::Io& io, float* imatra_, const int* idcmin_,
            const int* idcmax_, int isstop, const float* membrg_, float* plbrag_, float* redc0_) {
    filbrg_body(m, io, imatra_, idcmin_, idcmax_, isstop, membrg_, plbrag_, redc0_);
}

}  // namespace barracuda::swan
