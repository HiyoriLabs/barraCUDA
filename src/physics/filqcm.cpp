// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/filqcm.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

namespace {

// FILQCM for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in the sweep.
template <typename M>
BARRACUDA_HD void filqcm_body(M& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                              const int* idcmax_, int isstop, const float* memqcm_,
                              const float* memqcb_, float* plqcs_, float* plwbrk_, float* redc0_,
                              float* dissc0_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto& o4 = m.ocpcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> memqcm(memqcm_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 3> memqcb(memqcb_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 3> plqcs(plqcs_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<float, 3> plwbrk(plwbrk_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, model::Swcomm3::mreds});
    const fortran::ArrayView<float, 3> dissc0(dissc0_, {mdc, msc, model::Swcomm3::mdisp});
    const int kc = c3.kcgrd(1);

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "FILQCM");
    }

    // QC scattering
    if (c3.iqcm > 0) {
        // The frequencies at once, each adding to its own bins.
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                // store the results in the array IMATRA
                // if TESTFL store results in array for isoline plot
                imatra(id, is) = imatra(id, is) + memqcm(id, is, kc);
                if (c4.testfl) {
                    plqcs(id, is, c4.iptst) = memqcm(id, is, kc);
                }
                if constexpr (model::kRecordAdddis) {
                    redc0(id, is, 4) = redc0(id, is, 4) + memqcm(id, is, kc);
                }
            }
        });

        if (c4.testfl && o4.itest > 50) {
            io.write(o4.prtest, "(' FILQCM: ID_MIN ID_MAX MSC ISTOP :',4i6)")
                << idcmin(1) << idcmax(1) << msc << isstop;
            if (o4.itest > 100) {
                for (int is = 1; is <= isstop; ++is) {
                    for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                        io.write(o4.prtest, "(' FILQCM: IS ID MEMQCM()          :',2i6,e12.4)")
                            << is << id << memqcm(id, is, kc);
                    }
                }
            }
        }
    }

    // QC surf breaking
    if (c3.isurf > 0 && c3.igen == 4) {
        // The frequencies at once, each adding to its own bins.
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                // store the results in the array IMATRA
                // if TESTFL store results in array for isoline plot
                imatra(id, is) = imatra(id, is) + memqcb(id, is, kc);
                if (c4.testfl) {
                    plwbrk(id, is, c4.iptst) = memqcb(id, is, kc);
                }
                if constexpr (model::kRecordAdddis) {
                    dissc0(id, is, 2) = dissc0(id, is, 2) + memqcb(id, is, kc);
                }
            }
        });

        if (c4.testfl && o4.itest > 50) {
            io.write(o4.prtest, "(' FILQCM: ID_MIN ID_MAX MSC ISTOP :',4i6)")
                << idcmin(1) << idcmax(1) << msc << isstop;
            if (o4.itest > 100) {
                for (int is = 1; is <= isstop; ++is) {
                    for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                        const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                        io.write(o4.prtest, "(' FILQCM: IS ID MEMQCB()          :',2i6,e12.4)")
                            << is << id << memqcb(id, is, kc);
                    }
                }
            }
        }
    }
}

}  // namespace

void filqcm(model::Modules& m, fortran::Io& io, float* imatra_, const int* idcmin_,
            const int* idcmax_, int isstop, const float* memqcm_, const float* memqcb_,
            float* plqcs_, float* plwbrk_, float* redc0_, float* dissc0_) {
    filqcm_body(m, io, imatra_, idcmin_, idcmax_, isstop, memqcm_, memqcb_, plqcs_, plwbrk_, redc0_,
                dissc0_);
}

#if defined(__CUDACC__)
BARRACUDA_HD void filqcm(model::Sweep& m, fortran::Io& io, float* imatra_, const int* idcmin_,
                         const int* idcmax_, int isstop, const float* memqcm_, const float* memqcb_,
                         float* plqcs_, float* plwbrk_, float* redc0_, float* dissc0_) {
    filqcm_body(m, io, imatra_, idcmin_, idcmax_, isstop, memqcm_, memqcb_, plqcs_, plwbrk_, redc0_,
                dissc0_);
}
#endif

}  // namespace barracuda::swan
