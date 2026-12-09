// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "physics/ssurf.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/swanintgratspc.hpp"

namespace barracuda::swan {

BARRACUDA_HD void ssurf(model::Sweep& m, fortran::Io& io, float etot, float hm, float qb,
                        float smebrk, float kteta, float /*kmespc*/, const float* spcsig_,
                        const float* ac2_, float* imatra_, float* imatda_, const int* idcmin_,
                        const int* idcmax_, float* plwbrk_, int isstop, float* dissc0_,
                        float* dissc1_, float& disbk, int iter) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    constexpr int mdisp = model::Swcomm3::mdisp;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<float, 3> plwbrk(plwbrk_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<float, 3> dissc0(dissc0_, {mdc, msc, mdisp});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, mdisp});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int iptst = m.swcomm4.iptst;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SSURF");
    }

    const double qbd = static_cast<double>(qb);
    const double bb =
        (8.0 * static_cast<double>(etot)) /
        (static_cast<double>(kteta) * (static_cast<double>(hm) * static_cast<double>(hm)));
    double surfa0 = 0.0;
    double surfa1 = 0.0;
    double ws = 0.0;

    if (c.isurf <= 3 || c.isurf == 6 || c.isurf == 7) {
        const float fmean = c.isurf != 6 ? smebrk : m.m_wcap.sigm_wam;
        if (static_cast<float>(bb) > 0.F && static_cast<float>(std::abs(bb - qbd)) > 0.F) {
            const double p1pi = static_cast<double>(c.psurf(1)) / static_cast<double>(c.pi);
            const bool partial = bb < 1.0;
            ws = partial ? ((p1pi * qbd) * static_cast<double>(fmean)) / bb
                         : p1pi * static_cast<double>(fmean);
            const double sbrd = partial ? (ws * (1.0 - qbd)) / (bb - qbd) : 0.0;
            surfa0 = sbrd;
            surfa1 = ws + sbrd;
        } else {
            surfa0 = 0.0;
            surfa1 = 0.0;
        }
    } else if (c.isurf == 4) {
        if (bb > 0.0) {
            const double coef = ((0.75 * static_cast<double>(c.psurf(4))) *
                                 fortran::powi<3>(static_cast<double>(c.psurf(1)))) *
                                static_cast<double>(smebrk);
            const double sqrtpi = static_cast<double>(math::sqrt(c.pi));
            if (bb < 1.0) {
                ws =
                    (coef * math::pow(bb, static_cast<double>(0.5F * (c.psurf(5) + 1.F)))) / sqrtpi;
            } else {
                ws = coef / sqrtpi;
            }
            const double sbrd = (0.5 * static_cast<double>(3.F + c.psurf(5))) * ws;
            surfa0 = sbrd - ws;
            surfa1 = sbrd;
        } else {
            surfa0 = 0.0;
            surfa1 = 0.0;
        }
    }

    if (etot > 0.F) {
        disbk = -static_cast<float>(ws);
    } else {
        disbk = 0.F;
    }

    fortran::Automatic<float, 1> frfac({msc}, 1.F);
    if (c.ifrsrf == 1) {
        const float pp = c.psurf(16);
        const float fmin = c.pi2 * c.psurf(17);
        const float fmax = c.pi2 * c.psurf(18);
        const fortran::Automatic<float, 1> ecs({mdc}, 1.F);
        const float etot0 = BARRACUDA_HOST_VIA_MODULES_VALUE(
            m, float,
            swanintgratspc(full, io, 0.F, fmin, fmax, spcsig_, ecs.data(), spcsig_, ecs.data(), 0.F,
                           0.F, &ac2(1, 1, k1), 1));
        const float eptot = BARRACUDA_HOST_VIA_MODULES_VALUE(
            m, float,
            swanintgratspc(full, io, pp, fmin, fmax, spcsig_, ecs.data(), spcsig_, ecs.data(), 0.F,
                           0.F, &ac2(1, 1, k1), 1));
        const float fac = etot0 / eptot;
        if (etot0 > 1.E-8F) {
            fortran::do_concurrent(1, isstop,
                                   [&](int is) { frfac(is) = fac * math::pow(spcsig(is), pp); });
        }
    }

    double temp1 = surfa0 * static_cast<double>(kteta);
    double temp2 = surfa1 * static_cast<double>(kteta);
    if (c.igen == 4 && iter > 1) {
        temp1 = 0.0;
        temp2 = 0.0;
    }
    // The frequencies in turn, as SURFA0 and SURFA1 keep the last for the
    // test output below; the directions of each at once.
    for (int is = 1; is <= isstop; ++is) {
        surfa0 = temp1 * static_cast<double>(frfac(is));
        surfa1 = temp2 * static_cast<double>(frfac(is));
        fortran::do_concurrent(idcmin(is), idcmax(is), [&](int iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            imatda(id, is) = imatda(id, is) + static_cast<float>(surfa1);
            const double dis0 = surfa0 * static_cast<double>(ac2(id, is, k1));
            imatra(id, is) = imatra(id, is) + static_cast<float>(dis0);
            if (testfl) {
                plwbrk(id, is, iptst) = static_cast<float>(surfa0 - surfa1);
            }
            if constexpr (model::kRecordAdddis) {
                dissc0(id, is, 2) = dissc0(id, is, 2) - static_cast<float>(dis0);
                dissc1(id, is, 2) = dissc1(id, is, 2) + static_cast<float>(surfa1);
            }
        });
    }

    if (testfl && m.ocpcomm4.itest >= 110) {
        io.write(m.ocpcomm4.printf, "(' SSURF : SURFA1 SURFA0     :',2D12.4)") << surfa1 << surfa0;
        io.write(m.ocpcomm4.printf, "('       : HM QB ETOT SMEBRK :',4E12.4)")
            << hm << qb << etot << smebrk;
    }
}

}  // namespace barracuda::swan
