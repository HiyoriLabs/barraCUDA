// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.f.

#include "physics/smud.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// SMUD for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void smud_body(M& m, fortran::Io& io, const float* dep2_, float* imatda_,
                            const float* kmud_, const float* cgmud_, const float* dmw_,
                            const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                            float* plmud_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 2> cgmud(cgmud_, {msc, c3.icmax});
    const fortran::ArrayView<const float, 2> dmw(dmw_, {msc, c3.icmax});
    const fortran::ArrayView<const float, 2> kmud(kmud_, {msc, c3.icmax});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, model::Swcomm3::mdisp});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 3> plmud(plmud_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SMUD");
    }

    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        const float kd = kmud(is, 1) * dep2(c3.kcgrd(1));

        if (kd < 10.F) {
            const float smudwd = (2.F * dmw(is, 1)) * cgmud(is, 1);

            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                imatda(id, is) = imatda(id, is) + smudwd;
                if (c4.testfl) {
                    plmud(id, is, c4.iptst) = -1.F * smudwd;
                }
                if constexpr (model::kRecordAdddis) {
                    dissc1(id, is, 7) = dissc1(id, is, 7) + smudwd;
                }
            }
        }
    });
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void smud(model::Sweep& m, fortran::Io& io, const float* dep2_, float* imatda_,
                       const float* kmud_, const float* cgmud_, const float* dmw_,
                       const int* idcmin_, const int* idcmax_, int isstop, float* dissc1_,
                       float* plmud_) {
    smud_body(m, io, dep2_, imatda_, kmud_, cgmud_, dmw_, idcmin_, idcmax_, isstop, dissc1_,
              plmud_);
}
#endif

void smud(model::Modules& m, fortran::Io& io, const float* dep2_, float* imatda_,
          const float* kmud_, const float* cgmud_, const float* dmw_, const int* idcmin_,
          const int* idcmax_, int isstop, float* dissc1_, float* plmud_) {
    smud_body(m, io, dep2_, imatda_, kmud_, cgmud_, dmw_, idcmin_, idcmax_, isstop, dissc1_,
              plmud_);
}

}  // namespace barracuda::swan
