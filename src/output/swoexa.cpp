// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout1.ftn.

#include "output/swoexa.hpp"

#include <algorithm>
#include <array>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "output/angdeg.hpp"
#include "output/swaninterpolateac.hpp"
#include "output/swoina.hpp"
#include "output/swpart.hpp"
#include "physics/swanintgratspc.hpp"
#include "service/degcnv.hpp"

namespace barracuda::swan {
namespace {

// IVOTP: the quantities this routine computes, which get exception values.
constexpr std::array<int, 94> kIvotp{
    10,  11,  12,  13,  14,  15,  16,  17,  18,  19,  28,  32,  33,  100, 101, 102, 103, 104, 105,
    106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124,
    125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162,
    163, 164, 165, 166, 167, 168, 169, 171, 42,  43,  44,  47,  48,  53,  58,  59,  71,  81};

}  // namespace

void swoexa(model::Modules& m, fortran::Io& io, const bool* oqproc_, int bkc, int mip,
            const float* xc_, const float* yc_, const int* voqr_, float* voq_, const float* ac2_,
            float* acloc_, const float* spcsig_, float* wk_, float* cg_, const float* spcdir_,
            float* ne_, float* ned_, const int* kgrpnt_, const float* depxy_, const bool* cross_) {
    static int ient = 0;
    strace(m, io, ient, "SWOEXA");
    const auto& c1 = m.swcomm1;
    auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const float ddir = c3.ddir;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const bool, 1> oqproc(oqproc_, {assumed});
    const fortran::ArrayView<const float, 1> xc(xc_, {mip});
    const fortran::ArrayView<const float, 1> yc(yc_, {mip});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<float, 2> voq(voq_, {mip, assumed});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> acloc(acloc_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 1> wk(wk_, {assumed});
    const fortran::ArrayView<float, 1> cg(cg_, {assumed});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const bool, 2> cross(cross_, {4, mip});
    const fortran::ArrayView<const float, 1> depxy(depxy_, {c3.mcgrd});
    fortran::Array<float, 1> ecs({mdc});

    // The tail factor 1/(PPTAIL*(1+PPTAIL*(FRINTH-1))) of power PPTAIL.
    const auto tail = [&c3](float pptail) {
        return 1.F / (pptail * (1.F + pptail * (c3.frinth - 1.F)));
    };

    // The integrals over [0,inf] of the mean periods (28, 11, 43, 42, 48 and
    // 47): of SIG2P*ACLOC into aptot and of SPCSIG*SIG2P*ACLOC into eptot,
    // SIG2P = sig2p_of(SPCSIG), with tails of powers ppa and ppe.
    const auto period_integrals = [&](const auto& sig2p_of, float ppa, float ppe, float& aptot,
                                      float& eptot) {
        aptot = 0.F;
        eptot = 0.F;
        float sig2p = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            for (int is = 1; is <= msc; ++is) {
                sig2p = sig2p_of(spcsig(is));
                aptot = aptot + sig2p * acloc(id, is);
                eptot = eptot + (spcsig(is) * sig2p) * acloc(id, is);
            }
        }
        aptot = aptot * c3.frintf;
        eptot = eptot * c3.frintf;
        if (msc > 3) {
            const float aptail = tail(ppa);
            const float eptail = tail(ppe);
            for (int id = 1; id <= mdc; ++id) {
                // contribution of tail to total energy density
                const float ahfr = sig2p * acloc(id, msc);
                aptot = aptot + aptail * ahfr;
                const float ehfr = spcsig(msc) * ahfr;
                eptot = eptot + eptail * ehfr;
            }
        }
    };

    // The integrals over [0,inf] of the energy and of its x and y parts (13
    // and 16), by the trapezoidal rule, with tails of factor eftail.
    const auto direction_integrals = [&](float eftail, float& etot, float& eex, float& eey) {
        etot = 0.F;
        eex = 0.F;
        eey = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            float ead = 0.F;
            for (int is = 2; is <= msc; ++is) {
                const float ds = spcsig(is) - spcsig(is - 1);
                const float edi =
                    (0.5F * (spcsig(is) * acloc(id, is) + spcsig(is - 1) * acloc(id, is - 1))) * ds;
                ead = ead + edi;
            }
            if (msc > 3) {
                // contribution of tail to total energy density
                const float ehfr = acloc(id, msc) * spcsig(msc);
                ead = ead + (ehfr * spcsig(msc)) * eftail;
            }
            ead = ead * ddir;
            etot = etot + ead;
            eex = eex + ead * spcdir(id, 2);
            eey = eey + ead * spcdir(id, 3);
        }
    };

    // The integrals over [0,inf] of the energy transport (15 and 19) from the
    // flux floc and, with currents, of the energy.
    const auto transport_integrals = [&](const fortran::Array<float, 2>& floc, float& cex,
                                         float& cey, float& etot) {
        cex = 0.F;
        cey = 0.F;
        etot = 0.F;
        for (int isigm = 1; isigm <= msc; ++isigm) {
            float dsig = 0.F;
            if (isigm == 1) {
                dsig = 0.5F * (spcsig(2) - spcsig(1));
            } else if (isigm == msc) {
                dsig = 0.5F * (spcsig(msc) - spcsig(msc - 1));
            } else {
                dsig = 0.5F * (spcsig(isigm + 1) - spcsig(isigm - 1));
            }
            const float sig2 = spcsig(isigm);
            for (int id = 1; id <= mdc; ++id) {
                const float cge = (dsig * sig2) * floc(id, isigm);
                cex = cex + cge * spcdir(id, 2);
                cey = cey + cge * spcdir(id, 3);
                if (c3.icur == 1) {
                    etot = etot + (dsig * sig2) * acloc(id, isigm);
                }
            }
        }
    };

    // The integrals over [0,inf] for the mean wave length (17 and 18): of
    // the energy and of the energy times k**OUTPAR(3). An impossible tail
    // (GOTO 480 or 481) is left out.
    const auto wave_number_integrals = [&](float& etot, float& ektot) {
        etot = 0.F;
        ektot = 0.F;
        float sig2 = 0.F;
        float skk = 0.F;
        // new integration method involving FRINTF
        for (int is = 1; is <= msc; ++is) {
            sig2 = spcsig(is) * spcsig(is);
            skk = sig2 * math::pow(wk(is), c1.outpar(3));
            for (int id = 1; id <= mdc; ++id) {
                etot = etot + sig2 * acloc(id, is);
                ektot = ektot + skk * acloc(id, is);
            }
        }
        etot = c3.frintf * etot;
        ektot = c3.frintf * ektot;
        if (msc > 3) {
            // contribution of tail to total energy density
            const float cetail = tail(c3.pwtail(1) - 1.F);
            const float pptail = (c3.pwtail(1) - 1.F) - 2.F * c1.outpar(3);
            if (pptail <= 0.F) {
                msgerr(m, io, 2, "error tail computation");
                return;
            }
            const float cktail = tail(pptail);
            for (int id = 1; id <= mdc; ++id) {
                etot = etot + (cetail * sig2) * acloc(id, msc);
                ektot = ektot + (cktail * skk) * acloc(id, msc);
            }
        }
    };

    const auto write222 = [&](int ip, int ivtype) {
        if (m.ocpcomm4.itest >= 100) {
            io.write(m.ocpcomm4.printf, "(' SWOEXA: POINT ', I5, 2X, A, 1X, E12.4)")
                << ip << c1.ovsnam(ivtype) << voq(ip, voqr(ivtype));
        }
    };

    // points on land: assign exception value (label 700)
    const auto exception_values = [&](int ip) {
        for (const int ivtype : kIvotp) {
            if (oqproc(ivtype)) {
                voq(ip, voqr(ivtype)) = c1.ovexcv(ivtype);
                if (c1.ovsvty(ivtype) == 3) {
                    voq(ip, voqr(ivtype) + 1) = c1.ovexcv(ivtype);
                }
            }
        }
    };

    // in case of transport of energy, compute the energy flux in all grid points
    // (energy flux will then be interpolated at output points!)
    fortran::Array<float, 3> flux;
    fortran::Array<float, 2> floc;
    if (oqproc(15) || oqproc(19)) {
        if (!flux.allocated()) {
            flux.allocate({mdc, msc, c3.mcgrd});
        }
        if (!floc.allocated()) {
            floc.allocate({mdc, msc});
        }
        for (int ip = 1; ip <= c3.mcgrd; ++ip) {
            const float deploc = depxy(ip);
            kscip1(m, io, msc, spcsig_, deploc, wk_, cg_, ne_, ned_);
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    flux(id, is, ip) = cg(is) * ac2(id, is, ip);
                }
            }
        }
    }

    // in case of surfbeat, allocate help array for interpolation of bound infragravity energy
    fortran::Array<float, 2> ebloc;
    if (oqproc(81) && !ebloc.allocated()) {
        ebloc.allocate({mdc, m.swaniem.ntf});
    }

    // XP, YP, UXLOC and UYLOC keep their values from one point to the next;
    // SWAN leaves them undefined until first set.
    float xp = 0.F;
    float yp = 0.F;
    float uxloc = 0.F;
    float uyloc = 0.F;

    // loop over all output points
    for (int ip = 1; ip <= mip; ++ip) {
        const float dep = voq(ip, voqr(4));

        // assign exception value if depth is negative or point is outside grid
        if (dep <= 0.F || eqreal(m, io, dep, c1.ovexcv(4))) {
            exception_values(ip);
            continue;
        }
        if (m.swcomm2.optg != 5) {
            bool outside = false;
            if (m.swcomm4.kreptx == 0) {
                // non-repeating grid
                outside = xc(ip) < -0.01F || xc(ip) > static_cast<float>(c3.mxc - 1) + 0.01F;
            }
            if (outside || yc(ip) < -0.01F || yc(ip) > static_cast<float>(c3.myc - 1) + 0.01F) {
                exception_values(ip);
                continue;
            }
        }

        // first the action density spectrum is interpolated
        bool excpt = false;
        if (m.swcomm2.optg != 5) {
            swoina(m, io, xc(ip), yc(ip), ac2_, acloc_, kgrpnt_, depxy_, cross.at(1, ip), excpt);
            if (oqproc(15) || oqproc(19)) {
                swoina(m, io, xc(ip), yc(ip), flux.data(), floc.data(), kgrpnt_, depxy_,
                       cross.at(1, ip), excpt);
            }
            if (c3.lsrfb && oqproc(81)) {
                const int itmp1 = c3.msc;
                c3.msc = m.swaniem.ntf;
                swoina(m, io, xc(ip), yc(ip), m.swaniem.ebig.data(), ebloc.data(), kgrpnt_, depxy_,
                       cross.at(1, ip), excpt);
                c3.msc = itmp1;
            }
        } else {
            if (!m.outp_data.lcompgrd) {
                if (!eqreal(m, io, voq(ip, 1), c1.ovexcv(1))) {
                    xp = voq(ip, 1) - m.swcomm2.xoffs;
                }
                if (!eqreal(m, io, voq(ip, 2), c1.ovexcv(2))) {
                    yp = voq(ip, 2) - m.swcomm2.yoffs;
                }
                swaninterpolateac(m, io, acloc_, xp, yp, ac2_, excpt);
                if (oqproc(15) || oqproc(19)) {
                    swaninterpolateac(m, io, floc.data(), xp, yp, flux.data(), excpt);
                }
            } else {
                for (int is = 1; is <= msc; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        acloc(id, is) = ac2(id, is, ip);
                    }
                }
                if (oqproc(15) || oqproc(19)) {
                    for (int is = 1; is <= msc; ++is) {
                        for (int id = 1; id <= mdc; ++id) {
                            floc(id, is) = flux(id, is, ip);
                        }
                    }
                }
                excpt = false;
            }
        }
        // check variance on negativity in case of QCM
        if (c3.iqcm != 0) {
            float etot = 0.F;
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    etot = etot + (spcsig(is) * spcsig(is)) * acloc(id, is);
                }
            }
            if (etot < 0.F) {
                excpt = true;
            }
        }
        if (excpt) {
            exception_values(ip);
            continue;
        }

        // coefficient for high frequency tail
        float eftail = 1.F / (c3.pwtail(1) - 1.F);

        // significant wave height
        if (oqproc(10)) {
            float etot = 0.F;
            if (c1.outpar(6) == 0.F) {
                // integration over [0,inf]
                // trapezoidal rule is applied
                for (int id = 1; id <= mdc; ++id) {
                    for (int is = 2; is <= msc; ++is) {
                        const float ds = spcsig(is) - spcsig(is - 1);
                        const float ead = ((0.5F * (spcsig(is) * acloc(id, is) +
                                                    spcsig(is - 1) * acloc(id, is - 1))) *
                                           ds) *
                                          ddir;
                        etot = etot + ead;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float ehfr = acloc(id, msc) * spcsig(msc);
                        etot = etot + ((ddir * ehfr) * spcsig(msc)) * eftail;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(21);
                const float fmax = c3.pi2 * c1.outpar(36);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (etot >= 0.F) {
                voq(ip, voqr(10)) = 4.F * math::sqrt(etot);
            } else {
                voq(ip, voqr(10)) = 0.F;
            }
            write222(ip, 10);
        }

        // swell wave height
        if (oqproc(44)) {
            float etot = 0.F;
            const float fswell = c3.pi2 * c1.outpar(5);
            // trapezoidal rule is applied
            for (int is = 2; is <= msc; ++is) {
                const float ds = spcsig(is) - spcsig(is - 1);
                float cia = 0.F;
                float cib = 0.F;
                if (spcsig(is) <= fswell) {
                    cia = ((0.5F * spcsig(is - 1)) * ds) * ddir;
                    cib = ((0.5F * spcsig(is)) * ds) * ddir;
                } else {
                    const float dssw = fswell - spcsig(is - 1);
                    cib = (((0.5F * fswell) * ddir) * (dssw * dssw)) / ds;
                    cia = ((0.5F * (spcsig(is - 1) + fswell)) * dssw) * ddir - cib;
                }
                for (int id = 1; id <= mdc; ++id) {
                    const float ead = cia * acloc(id, is - 1) + cib * acloc(id, is);
                    etot = etot + ead;
                }
                if (spcsig(is) > fswell) {
                    break;
                }
            }
            if (etot >= 0.F) {
                voq(ip, voqr(44)) = 4.F * math::sqrt(etot);
            } else {
                voq(ip, voqr(44)) = 0.F;
            }
            write222(ip, 44);
        }

        // average relative period
        if (oqproc(28)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(14) == 0.F) {
                // integration over [0,inf]
                period_integrals([](float sig) { return sig * sig; }, c3.pwtail(1) - 1.F,
                                 c3.pwtail(1) - 2.F, aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(29);
                const float fmax = c3.pi2 * c1.outpar(44);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, 1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(28)) = tper;
            } else {
                voq(ip, voqr(28)) = c1.ovexcv(28);
            }
        }

        if (c3.icur == 0 && oqproc(11)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(7) == 0.F) {
                // integration over [0,inf]
                period_integrals([](float sig) { return sig * sig; }, c3.pwtail(1) - 1.F,
                                 c3.pwtail(1) - 2.F, aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(22);
                const float fmax = c3.pi2 * c1.outpar(37);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, 1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(11)) = tper;
            } else {
                voq(ip, voqr(11)) = c1.ovexcv(11);
            }
        }

        // average relative period
        if (oqproc(43)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(18) == 0.F) {
                // integration over [0,inf]
                period_integrals([&c1](float sig) { return math::pow(sig, c1.outpar(2) + 1.F); },
                                 c3.pwtail(1) - c1.outpar(2), (c3.pwtail(1) - c1.outpar(2)) - 1.F,
                                 aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(33);
                const float fmax = c3.pi2 * c1.outpar(48);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, c1.outpar(2) - 1.F, fmin, fmax, spcsig_,
                                       spcdir.at(1, 1), wk_, ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, c1.outpar(2), fmin, fmax, spcsig_, spcdir.at(1, 1),
                                       wk_, ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(43)) = tper;
            } else {
                voq(ip, voqr(43)) = c1.ovexcv(43);
            }
        }

        if (c3.icur == 0 && oqproc(42)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(17) == 0.F) {
                // integration over [0,inf]
                period_integrals([&c1](float sig) { return math::pow(sig, c1.outpar(2) + 1.F); },
                                 c3.pwtail(1) - c1.outpar(2), (c3.pwtail(1) - c1.outpar(2)) - 1.F,
                                 aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(32);
                const float fmax = c3.pi2 * c1.outpar(47);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, c1.outpar(2) - 1.F, fmin, fmax, spcsig_,
                                       spcdir.at(1, 1), wk_, ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, c1.outpar(2), fmin, fmax, spcsig_, spcdir.at(1, 1),
                                       wk_, ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(42)) = tper;
            } else {
                voq(ip, voqr(42)) = c1.ovexcv(42);
            }
        }

        // peak period
        if (oqproc(12)) {
            float emax = 0.F;
            int isigm = -1;
            for (int is = 1; is <= msc; ++is) {
                float etd = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    etd = etd + (spcsig(is) * acloc(id, is)) * ddir;
                }
                if (etd > emax) {
                    emax = etd;
                    isigm = is;
                }
            }
            if (isigm > 0) {
                voq(ip, voqr(12)) = (2.F * c3.pi) / spcsig(isigm);
            } else {
                voq(ip, voqr(12)) = c1.ovexcv(12);
            }
        }

        // peak period based on parabolic fitting
        if (oqproc(53)) {
            float emax = 0.F;
            float etd = 0.F;
            int isigm = -1;
            float emaxd = 0.F;
            float emaxu = 0.F;
            for (int is = 1; is <= msc; ++is) {
                const float ed = etd;
                etd = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    etd = etd + (spcsig(is) * acloc(id, is)) * ddir;
                }
                if (etd > emax) {
                    emax = etd;
                    isigm = is;
                    emaxd = ed;
                    emaxu = 0.F;
                    if (is < msc) {
                        for (int id = 1; id <= mdc; ++id) {
                            emaxu = emaxu + (spcsig(is + 1) * acloc(id, is + 1)) * ddir;
                        }
                    } else {
                        emaxu = emax;
                    }
                }
            }
            if (isigm > 1 && isigm < msc) {
                const float sig1 = spcsig(isigm - 1);
                const float sig2 = spcsig(isigm + 1);
                const float sig3 = spcsig(isigm);
                const float e1 = emaxd;
                const float e2 = emaxu;
                const float e3 = emax;
                const float p = sig1 + sig2;
                const float q = (e1 - e2) / (sig1 - sig2);
                const float r = sig1 + sig3;
                const float t = (e1 - e3) / (sig1 - sig3);
                const float a = (t - q) / (r - p);
                float sigp = 0.F;
                if (a < 0.F) {
                    sigp = (-q + p * a) / (2.F * a);
                } else {
                    sigp = sig3;
                }
                voq(ip, voqr(53)) = (2.F * c3.pi) / sigp;
            } else if (isigm == 1) {
                voq(ip, voqr(53)) = (2.F * c3.pi) / spcsig(1);
            } else {
                voq(ip, voqr(53)) = c1.ovexcv(53);
            }
        }

        // peak direction
        if (oqproc(14)) {
            float emax = 0.F;
            int idirm = -1;
            for (int id = 1; id <= mdc; ++id) {
                float etf = 0.F;
                for (int is = 2; is <= msc; ++is) {
                    const float ds = spcsig(is) - spcsig(is - 1);
                    const float e1 = spcsig(is - 1) * acloc(id, is - 1);
                    const float e2 = spcsig(is) * acloc(id, is);
                    etf = etf + ds * (e1 + e2);
                }
                if (etf > emax) {
                    emax = etf;
                    idirm = id;
                }
            }
            if (idirm > 0) {
                // *** Convert (if necessary) from nautical degrees ***
                // *** to cartesian degrees                         ***
                if (c3.bnaut) {
                    voq(ip, voqr(14)) = angdeg(m, io, spcdir(idirm, 1));
                } else {
                    voq(ip, voqr(14)) = angdeg(m, io, c1.alcq + spcdir(idirm, 1));
                }
                voq(ip, voqr(14)) = degcnv(m, io, voq(ip, voqr(14)));
            } else {
                voq(ip, voqr(14)) = c1.ovexcv(14);
            }
        }

        // mean direction
        if (oqproc(13)) {
            float etot = 0.F;
            float eex = 0.F;
            float eey = 0.F;
            if (c1.outpar(8) == 0.F) {
                // integration over [0,inf]
                direction_integrals(eftail, etot, eex, eey);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(23);
                const float fmax = c3.pi2 * c1.outpar(38);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), 0.F, 0.F, acloc_, 1);
                eex = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                     spcdir.at(1, 2), 0.F, 0.F, acloc_, 1);
                eey = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                     spcdir.at(1, 3), 0.F, 0.F, acloc_, 1);
            }
            if (etot > 0.F) {
                float dirdeg = 0.F;
                if (c3.bnaut) {
                    dirdeg = (math::atan2(eey, eex) * 180.F) / c3.pi;
                } else {
                    dirdeg = ((c1.alcq + math::atan2(eey, eex)) * 180.F) / c3.pi;
                }
                if (dirdeg < 0.F) {
                    dirdeg = dirdeg + 360.F;
                }
                // *** Convert (if necessary) from nautical degrees ***
                // *** to cartesian degrees                         ***
                voq(ip, voqr(13)) = degcnv(m, io, dirdeg);
            } else {
                voq(ip, voqr(13)) = c1.ovexcv(13);
            }
        }

        // directional spread
        if (oqproc(16)) {
            float etot = 0.F;
            float eex = 0.F;
            float eey = 0.F;
            if (c1.outpar(10) == 0.F) {
                // integration over [0,inf]
                direction_integrals(eftail, etot, eex, eey);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(25);
                const float fmax = c3.pi2 * c1.outpar(40);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), 0.F, 0.F, acloc_, 1);
                eex = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                     spcdir.at(1, 2), 0.F, 0.F, acloc_, 1);
                eey = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                     spcdir.at(1, 3), 0.F, 0.F, acloc_, 1);
            }
            if (etot > 0.F) {
                // swanout1.f:3962: minss, 1. the source.
                const float ff = fortran::minss(math::sqrt(eex * eex + eey * eey) / etot, 1.F);
                voq(ip, voqr(16)) = (math::sqrt(2.F - 2.F * ff) * 180.F) / c3.pi;
            } else {
                voq(ip, voqr(16)) = c1.ovexcv(16);
            }
        }

        // average relative period (Tm-10)
        if (oqproc(48)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(20) == 0.F) {
                // integration over [0,inf]
                period_integrals([](float sig) { return sig; }, c3.pwtail(1), c3.pwtail(1) - 1.F,
                                 aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(35);
                const float fmax = c3.pi2 * c1.outpar(50);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, -1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(48)) = tper;
            } else {
                voq(ip, voqr(48)) = c1.ovexcv(48);
            }
        }

        if (c3.icur == 0 && oqproc(47)) {
            float aptot = 0.F;
            float eptot = 0.F;
            if (c1.outpar(19) == 0.F) {
                // integration over [0,inf]
                period_integrals([](float sig) { return sig; }, c3.pwtail(1), c3.pwtail(1) - 1.F,
                                 aptot, eptot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(34);
                const float fmax = c3.pi2 * c1.outpar(49);
                ecs.fill(1.F);
                aptot = swanintgratspc(m, io, -1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
                eptot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), 0.F, 0.F, acloc_, 1);
            }
            if (eptot > 0.F) {
                const float tper = ((2.F * c3.pi) * aptot) / eptot;
                voq(ip, voqr(47)) = tper;
            } else {
                voq(ip, voqr(47)) = c1.ovexcv(47);
            }
        }

        // peakedness (Qp)
        if (oqproc(58)) {
            float etot = 0.F;
            float estot = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    const float sig = spcsig(is);
                    const float eadd = (((sig * sig) * acloc(id, is)) * c3.frintf) * ddir;
                    etot = etot + eadd;
                }
            }
            for (int is = 1; is <= msc; ++is) {
                const float sig = spcsig(is);
                float eadd = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    eadd = eadd + (sig * acloc(id, is)) * ddir;
                }
                estot = estot + ((sig * sig) * (eadd * eadd)) * c3.frintf;
            }
            if (etot > 0.F) {
                voq(ip, voqr(58)) = (2.F * estot) / (etot * etot);
            } else {
                voq(ip, voqr(58)) = c1.ovexcv(58);
            }
        }

        // bound infragravity wave height
        if (oqproc(81)) {
            // integration over infragravity frequencies
            const int ntf = m.swaniem.ntf;
            float etot = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= ntf; ++is) {
                    etot = etot + ebloc(id, is);
                }
            }
            if (etot >= 0.F) {
                voq(ip, voqr(81)) = 4.F * math::sqrt(etot);
            } else {
                voq(ip, voqr(81)) = 0.F;
            }
            write222(ip, 81);
        }

        if (bkc == 1) {
            continue;
        }

        // compute k and Cg
        const float deploc = voq(ip, voqr(4));
        kscip1(m, io, msc, spcsig_, deploc, wk_, cg_, ne_, ned_);
        if (m.ocpcomm4.itest >= 100 || m.swcomm4.ioutes >= 20) {
            io.write(m.ocpcomm4.prtest, "*") << " Depth: " << deploc;
            for (int isc = 1; isc <= std::min(msc, 20); ++isc) {
                io.write(m.ocpcomm4.prtest, "(' i, SPCSIG, sigma, k, cg ', I2, 3(1X, E12.4))")
                    << isc << spcsig(isc) << wk(isc) << cg(isc);
            }
        }

        // transport direction
        if (oqproc(15)) {
            if (c3.icur == 0) {
                uxloc = 0.F;
                uyloc = 0.F;
            } else {
                uxloc = voq(ip, voqr(5));
                uyloc = voq(ip, voqr(5) + 1);
            }
            float cex = 0.F;
            float cey = 0.F;
            float etot = 0.F;
            if (c1.outpar(9) == 0.F) {
                // integration over [0,inf]
                transport_integrals(floc, cex, cey, etot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(24);
                const float fmax = c3.pi2 * c1.outpar(39);
                ecs.fill(1.F);
                if (c3.icur == 1) {
                    etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                          ecs.data(), 0.F, 0.F, acloc_, 1);
                }
                cex = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), cg_,
                                     spcdir.at(1, 2), 0.F, 0.F, floc.data(), 1);
                cey = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), cg_,
                                     spcdir.at(1, 3), 0.F, 0.F, floc.data(), 1);
            }

            if (c3.icur == 1) {
                cex = cex + etot * uxloc;
                cey = cey + etot * uyloc;
            }

            if (oqproc(15)) {
                if (cex == 0.F && cey == 0.F) {
                    voq(ip, voqr(15)) = c1.ovexcv(15);
                } else {
                    float dirdeg = 0.F;
                    if (c3.bnaut) {
                        dirdeg = (math::atan2(cey, cex) * 180.F) / c3.pi;
                    } else {
                        dirdeg = ((c1.alcq + math::atan2(cey, cex)) * 180.F) / c3.pi;
                    }
                    if (dirdeg < 0.F) {
                        dirdeg = dirdeg + 360.F;
                    }
                    // *** Convert (if necessary) from nautical degrees ***
                    // *** to cartesian degrees                         ***
                    voq(ip, voqr(15)) = degcnv(m, io, dirdeg);
                }
            }
        }

        // transport vector
        if (oqproc(19)) {
            if (c3.icur == 0) {
                uxloc = 0.F;
                uyloc = 0.F;
            } else {
                uxloc = voq(ip, voqr(5));
                uyloc = voq(ip, voqr(5) + 1);
            }
            float cex = 0.F;
            float cey = 0.F;
            float etot = 0.F;
            if (c1.outpar(13) == 0.F) {
                // integration over [0,inf]
                transport_integrals(floc, cex, cey, etot);
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(28);
                const float fmax = c3.pi2 * c1.outpar(43);
                ecs.fill(1.F);
                if (c3.icur == 1) {
                    etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                          ecs.data(), 0.F, 0.F, acloc_, 1);
                }
                cex = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), cg_,
                                     spcdir.at(1, 2), 0.F, 0.F, floc.data(), 1);
                cey = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), cg_,
                                     spcdir.at(1, 3), 0.F, 0.F, floc.data(), 1);
                cex = cex / ddir;
                cey = cey / ddir;
            }

            if (c3.icur == 1) {
                cex = cex + etot * uxloc;
                cey = cey + etot * uyloc;
            }

            float sx = cex * ddir;
            float sy = cey * ddir;
            if (c1.inrhog == 1) {
                sx = (sx * c3.rho) * c3.grav;
                sy = (sy * c3.rho) * c3.grav;
            }
            voq(ip, voqr(19)) = c1.coscq * sx - c1.sincq * sy;
            voq(ip, voqr(19) + 1) = c1.sincq * sx + c1.coscq * sy;
        }

        // average wave length
        if (oqproc(17)) {
            if (c1.outpar(11) == 0.F) {
                // integration over [0,inf]
                float etot = 0.F;
                float ektot = 0.F;
                wave_number_integrals(etot, ektot);
                if (ektot > 0.F) {
                    const float wlmean = c3.pi2 * math::pow(etot / ektot, 1.F / c1.outpar(3));
                    voq(ip, voqr(17)) = wlmean;
                } else {
                    voq(ip, voqr(17)) = c1.ovexcv(17);
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(26);
                const float fmax = c3.pi2 * c1.outpar(41);
                ecs.fill(1.F);
                const float etot =
                    swanintgratspc(m, io, c1.outpar(3) - 1.F, fmin, fmax, spcsig_, spcdir.at(1, 1),
                                   wk_, ecs.data(), 0.F, 0.F, acloc_, 3);
                const float ektot =
                    swanintgratspc(m, io, c1.outpar(3), fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                   ecs.data(), 0.F, 0.F, acloc_, 3);
                if (ektot > 0.F) {
                    const float wlmean = (c3.pi2 * etot) / ektot;
                    voq(ip, voqr(17)) = wlmean;
                } else {
                    voq(ip, voqr(17)) = c1.ovexcv(17);
                }
            }
        }

        // steepness
        if (oqproc(18)) {
            if (c1.outpar(12) == 0.F) {
                // integration over [0,inf]
                float etot = 0.F;
                float ektot = 0.F;
                wave_number_integrals(etot, ektot);
                if (ektot > 0.F) {
                    const float wlmean = c3.pi2 * math::pow(etot / ektot, 1.F / c1.outpar(3));
                    voq(ip, voqr(18)) = (4.F * math::sqrt(etot * ddir)) / wlmean;
                } else {
                    voq(ip, voqr(18)) = c1.ovexcv(18);
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(27);
                const float fmax = c3.pi2 * c1.outpar(42);
                ecs.fill(1.F);
                const float etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1),
                                                  wk_, ecs.data(), 0.F, 0.F, acloc_, 1);
                const float eptot =
                    swanintgratspc(m, io, c1.outpar(3) - 1.F, fmin, fmax, spcsig_, spcdir.at(1, 1),
                                   wk_, ecs.data(), 0.F, 0.F, acloc_, 3);
                const float ektot =
                    swanintgratspc(m, io, c1.outpar(3), fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                   ecs.data(), 0.F, 0.F, acloc_, 3);
                if (ektot > 0.F) {
                    const float wlmean = (c3.pi2 * eptot) / ektot;
                    voq(ip, voqr(18)) = (4.F * math::sqrt(etot)) / wlmean;
                } else {
                    voq(ip, voqr(18)) = c1.ovexcv(18);
                }
            }
        }

        // average absolute period Tm01
        if (c3.icur > 0 && oqproc(11)) {
            uxloc = voq(ip, voqr(5));
            uyloc = voq(ip, voqr(5) + 1);
            float etot = 0.F;
            float eftot = 0.F;
            if (c1.outpar(7) == 0.F) {
                // integration over [0,inf]
                const float etail = tail(c3.pwtail(1) - 1.F);
                eftail = tail(c3.pwtail(1) - 2.F);
                for (int id = 1; id <= mdc; ++id) {
                    const float theta = spcdir(id, 1) + c1.alcq;
                    const float uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    float omeg = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        omeg = spcsig(is) + wk(is) * uxd;
                        const float eadd = (c3.frintf * (spcsig(is) * spcsig(is))) * acloc(id, is);
                        etot = etot + eadd;
                        eftot = eftot + eadd * omeg;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float eadd = (spcsig(msc) * spcsig(msc)) * acloc(id, msc);
                        etot = etot + etail * eadd;
                        eftot = eftot + (eftail * omeg) * eadd;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(22);
                const float fmax = c3.pi2 * c1.outpar(37);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), uxloc, uyloc, acloc_, 2);
                eftot = swanintgratspc(m, io, 1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), uxloc, uyloc, acloc_, 2);
            }
            if (eftot > 0.F) {
                const float tper = ((2.F * c3.pi) * etot) / eftot;
                voq(ip, voqr(11)) = tper;
            } else {
                voq(ip, voqr(11)) = c1.ovexcv(11);
            }
        }

        // average absolute period (case with current)
        if (c3.icur > 0 && oqproc(42)) {
            uxloc = voq(ip, voqr(5));
            uyloc = voq(ip, voqr(5) + 1);
            float etot = 0.F;
            float eftot = 0.F;
            if (c1.outpar(17) == 0.F) {
                // integration over [0,inf]
                const float etail = tail(c3.pwtail(1) - c1.outpar(2));
                eftail = tail((c3.pwtail(1) - c1.outpar(2)) - 1.F);
                for (int id = 1; id <= mdc; ++id) {
                    const float theta = spcdir(id, 1) + c1.alcq;
                    const float uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    float omeg = 0.F;
                    float omeg1p = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        omeg = spcsig(is) + wk(is) * uxd;
                        omeg1p = math::pow(omeg, c1.outpar(2) - 1.F);
                        const float eadd =
                            ((omeg1p * c3.frintf) * (spcsig(is) * spcsig(is))) * acloc(id, is);
                        etot = etot + eadd;
                        eftot = eftot + eadd * omeg;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float eadd = (omeg1p * (spcsig(msc) * spcsig(msc))) * acloc(id, msc);
                        etot = etot + etail * eadd;
                        eftot = eftot + (eftail * omeg) * eadd;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(32);
                const float fmax = c3.pi2 * c1.outpar(47);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, c1.outpar(2) - 1.F, fmin, fmax, spcsig_,
                                      spcdir.at(1, 1), wk_, ecs.data(), uxloc, uyloc, acloc_, 2);
                eftot = swanintgratspc(m, io, c1.outpar(2), fmin, fmax, spcsig_, spcdir.at(1, 1),
                                       wk_, ecs.data(), uxloc, uyloc, acloc_, 2);
            }
            if (eftot > 0.F) {
                const float tper = ((2.F * c3.pi) * etot) / eftot;
                voq(ip, voqr(42)) = tper;
            } else {
                voq(ip, voqr(42)) = c1.ovexcv(42);
            }
        }

        // zero-crossing period Tm02
        if (oqproc(32)) {
            if (c3.icur > 0) {
                uxloc = voq(ip, voqr(5));
                uyloc = voq(ip, voqr(5) + 1);
            }
            float etot = 0.F;
            float eftot = 0.F;
            if (c1.outpar(15) == 0.F) {
                // integration over [0,inf]
                const float etail = tail(c3.pwtail(1) - 1.F);
                eftail = tail(c3.pwtail(1) - 3.F);
                for (int id = 1; id <= mdc; ++id) {
                    float uxd = 0.F;
                    if (c3.icur > 0) {
                        const float theta = spcdir(id, 1) + c1.alcq;
                        uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    }
                    float omeg2 = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        const float eadd = ((spcsig(is) * spcsig(is)) * acloc(id, is)) * c3.frintf;
                        if (c3.icur > 0) {
                            const float omeg = spcsig(is) + wk(is) * uxd;
                            omeg2 = omeg * omeg;
                        } else {
                            omeg2 = spcsig(is) * spcsig(is);
                        }
                        etot = etot + eadd;
                        eftot = eftot + eadd * omeg2;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float eadd = (spcsig(msc) * spcsig(msc)) * acloc(id, msc);
                        etot = etot + etail * eadd;
                        eftot = eftot + (eftail * omeg2) * eadd;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(30);
                const float fmax = c3.pi2 * c1.outpar(45);
                ecs.fill(1.F);
                int itp = 0;
                if (c3.icur > 0) {
                    itp = 2;
                } else {
                    itp = 1;
                }
                etot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), uxloc, uyloc, acloc_, itp);
                eftot = swanintgratspc(m, io, 2.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), uxloc, uyloc, acloc_, itp);
            }
            if (eftot > 0.F) {
                voq(ip, voqr(32)) = (2.F * c3.pi) * math::sqrt(etot / eftot);
            } else {
                voq(ip, voqr(32)) = c1.ovexcv(32);
            }
        }

        // frequency spectral width (kappa)
        if (oqproc(33)) {
            const float tm02 = voq(ip, voqr(32));
            if (c3.icur > 0) {
                uxloc = voq(ip, voqr(5));
                uyloc = voq(ip, voqr(5) + 1);
            }
            float etot = 0.F;
            float ectot = 0.F;
            float estot = 0.F;
            if (c1.outpar(16) == 0.F) {
                // integration over [0,inf]
                const float ectail = tail(c3.pwtail(1) - 1.F);
                for (int id = 1; id <= mdc; ++id) {
                    float uxd = 0.F;
                    if (c3.icur > 0) {
                        const float theta = spcdir(id, 1) + c1.alcq;
                        uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    }
                    float sig = 0.F;
                    float cosfnd = 0.F;
                    float sinfnd = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        sig = spcsig(is);
                        float omeg = 0.F;
                        if (c3.icur > 0) {
                            omeg = sig + wk(is) * uxd;
                        } else {
                            omeg = sig;
                        }
                        const float fnd = omeg * tm02;
                        cosfnd = math::cos(fnd);
                        sinfnd = math::sin(fnd);
                        const float eadd = ((sig * sig) * acloc(id, is)) * c3.frintf;
                        etot = etot + eadd;
                        ectot = ectot + cosfnd * eadd;
                        estot = estot + sinfnd * eadd;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float eadd = (ectail * (sig * sig)) * acloc(id, msc);
                        etot = etot + eadd;
                        ectot = ectot + cosfnd * eadd;
                        estot = estot + sinfnd * eadd;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(31);
                const float fmax = c3.pi2 * c1.outpar(46);
                for (int id = 1; id <= mdc; ++id) {
                    float uxd = 0.F;
                    if (c3.icur > 0) {
                        const float theta = spcdir(id, 1) + c1.alcq;
                        uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    }
                    for (int is = 2; is <= msc; ++is) {
                        const float sig1 = spcsig(is - 1);
                        const float sig2 = spcsig(is);
                        float omeg1 = 0.F;
                        float omeg2 = 0.F;
                        if (c3.icur > 0) {
                            omeg1 = sig1 + wk(is - 1) * uxd;
                            omeg2 = sig2 + wk(is) * uxd;
                        } else {
                            omeg1 = sig1;
                            omeg2 = sig2;
                        }
                        float cosfn1 = math::cos(omeg1 * tm02);
                        float sinfn1 = math::sin(omeg1 * tm02);
                        float cosfn2 = math::cos(omeg2 * tm02);
                        float sinfn2 = math::sin(omeg2 * tm02);
                        const float ds = sig2 - sig1;
                        float cia = 0.F;
                        float cib = 0.F;
                        float ciac = 0.F;
                        float cibc = 0.F;
                        float cias = 0.F;
                        float cibs = 0.F;
                        if (sig1 >= fmin && sig2 <= fmax) {
                            cia = (0.5F * sig1) * ds;
                            cib = (0.5F * sig2) * ds;
                            ciac = ((0.5F * cosfn1) * sig1) * ds;
                            cibc = ((0.5F * cosfn2) * sig2) * ds;
                            cias = ((0.5F * sinfn1) * sig1) * ds;
                            cibs = ((0.5F * sinfn2) * sig2) * ds;
                        } else if (sig2 > fmax) {
                            const float dssw = fmax - sig1;
                            if (c3.icur > 0) {
                                omeg2 =
                                    fmax + ((wk(is) * dssw + wk(is - 1) * (ds - dssw)) * uxd) / ds;
                            } else {
                                omeg2 = fmax;
                            }
                            cosfn2 = math::cos(omeg2 * tm02);
                            sinfn2 = math::sin(omeg2 * tm02);
                            cibc = (((0.5F * cosfn2) * fmax) * (dssw * dssw)) / ds;
                            ciac = (0.5F * (cosfn1 * sig1 + cosfn2 * fmax)) * dssw - cibc;
                            cibs = (((0.5F * sinfn2) * fmax) * (dssw * dssw)) / ds;
                            cias = (0.5F * (sinfn1 * sig1 + sinfn2 * fmax)) * dssw - cibs;
                            cib = ((0.5F * fmax) * (dssw * dssw)) / ds;
                            cia = (0.5F * (sig1 + fmax)) * dssw - cib;
                        } else if (sig2 > fmin) {
                            const float dssw = sig2 - fmin;
                            if (c3.icur > 0) {
                                omeg1 =
                                    fmin + ((wk(is - 1) * dssw + wk(is) * (ds - dssw)) * uxd) / ds;
                            } else {
                                omeg1 = fmin;
                            }
                            cosfn1 = math::cos(omeg1 * tm02);
                            sinfn1 = math::sin(omeg1 * tm02);
                            ciac = (((0.5F * cosfn1) * fmin) * (dssw * dssw)) / ds;
                            cibc = (0.5F * (cosfn2 * sig2 + cosfn1 * fmin)) * dssw - ciac;
                            cias = (((0.5F * sinfn1) * fmin) * (dssw * dssw)) / ds;
                            cibs = (0.5F * (sinfn2 * sig2 + sinfn1 * fmin)) * dssw - cias;
                            cia = ((0.5F * fmin) * (dssw * dssw)) / ds;
                            cib = (0.5F * (sig2 + fmin)) * dssw - cia;
                        } else {
                            cia = 0.F;
                            cib = 0.F;
                            ciac = 0.F;
                            cibc = 0.F;
                            cias = 0.F;
                            cibs = 0.F;
                        }
                        etot = (etot + cia * acloc(id, is - 1)) + cib * acloc(id, is);
                        ectot = (ectot + ciac * acloc(id, is - 1)) + cibc * acloc(id, is);
                        estot = (estot + cias * acloc(id, is - 1)) + cibs * acloc(id, is);
                        if (sig2 > fmax) {
                            break;
                        }
                    }
                }
                // --- add tail contribution, if appropriate
                if (fmax > spcsig(msc)) {
                    if (msc > 3) {
                        const float ectail = 1.F / (c3.pwtail(1) - 1.F);
                        float ctail = 0.F;
                        if (fmax > 100.F) {
                            ctail = 0.F;
                        } else {
                            ctail = fmax * math::pow(spcsig(msc) / fmax, c3.pwtail(1));
                        }
                        for (int id = 1; id <= mdc; ++id) {
                            float omeg2 = 0.F;
                            if (c3.icur > 0) {
                                const float theta = spcdir(id, 1) + c1.alcq;
                                const float uxd =
                                    uxloc * math::cos(theta) + uyloc * math::sin(theta);
                                omeg2 = spcsig(msc) + wk(msc) * uxd;
                            } else {
                                omeg2 = spcsig(msc);
                            }
                            const float cosfn2 = math::cos(omeg2 * tm02);
                            const float sinfn2 = math::sin(omeg2 * tm02);
                            const float ehfr = acloc(id, msc) * spcsig(msc);
                            etot = etot + (ehfr * (spcsig(msc) - ctail)) * ectail;
                            ectot =
                                ectot +
                                (ehfr * (cosfn2 * spcsig(msc) - math::cos(fmax * tm02) * ctail)) *
                                    ectail;
                            estot =
                                estot +
                                (ehfr * (sinfn2 * spcsig(msc) - math::sin(fmax * tm02) * ctail)) *
                                    ectail;
                        }
                    }
                }
            }
            if (etot > 0.F) {
                voq(ip, voqr(33)) = math::sqrt(ectot * ectot + estot * estot) / etot;
            } else {
                voq(ip, voqr(33)) = c1.ovexcv(33);
            }
        }

        // average absolute period Tm-10 (case with current)
        if (c3.icur > 0 && oqproc(47)) {
            uxloc = voq(ip, voqr(5));
            uyloc = voq(ip, voqr(5) + 1);
            float etot = 0.F;
            float eftot = 0.F;
            if (c1.outpar(19) == 0.F) {
                // integration over [0,inf]
                const float etail = tail(c3.pwtail(1));
                eftail = tail(c3.pwtail(1) - 1.F);
                for (int id = 1; id <= mdc; ++id) {
                    const float theta = spcdir(id, 1) + c1.alcq;
                    const float uxd = uxloc * math::cos(theta) + uyloc * math::sin(theta);
                    float omeg = 0.F;
                    float omeg1p = 0.F;
                    for (int is = 1; is <= msc; ++is) {
                        omeg = spcsig(is) + wk(is) * uxd;
                        omeg1p = 1.F / omeg;
                        const float eadd =
                            ((omeg1p * c3.frintf) * (spcsig(is) * spcsig(is))) * acloc(id, is);
                        etot = etot + eadd;
                        eftot = eftot + eadd * omeg;
                    }
                    if (msc > 3) {
                        // contribution of tail to total energy density
                        const float eadd = (omeg1p * (spcsig(msc) * spcsig(msc))) * acloc(id, msc);
                        etot = etot + etail * eadd;
                        eftot = eftot + (eftail * omeg) * eadd;
                    }
                }
            } else {
                // integration over [fmin,fmax]
                const float fmin = c3.pi2 * c1.outpar(34);
                const float fmax = c3.pi2 * c1.outpar(49);
                ecs.fill(1.F);
                etot = swanintgratspc(m, io, -1.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                      ecs.data(), uxloc, uyloc, acloc_, 2);
                eftot = swanintgratspc(m, io, 0.F, fmin, fmax, spcsig_, spcdir.at(1, 1), wk_,
                                       ecs.data(), uxloc, uyloc, acloc_, 2);
            }
            if (eftot > 0.F) {
                const float tper = ((2.F * c3.pi) * etot) / eftot;
                voq(ip, voqr(47)) = tper;
            } else {
                voq(ip, voqr(47)) = c1.ovexcv(47);
            }
        }

        // Benjamin-Feir Index (BFI)
        if (oqproc(59)) {
            const float stpns = voq(ip, voqr(18));
            const float qp = voq(ip, voqr(58));
            if (stpns != c1.ovexcv(18) && qp != c1.ovexcv(58)) {
                voq(ip, voqr(59)) = (math::sqrt(c3.pi2) * stpns) * qp;
            } else {
                voq(ip, voqr(59)) = c1.ovexcv(59);
            }
        }

        // peak wave length
        if (oqproc(71)) {
            float emax = 0.F;
            int isigm = -1;
            for (int is = 1; is <= msc; ++is) {
                float etd = 0.F;
                for (int id = 1; id <= mdc; ++id) {
                    etd = etd + (wk(is) * acloc(id, is)) * ddir;
                }
                if (etd > emax) {
                    emax = etd;
                    isigm = is;
                }
            }
            if (isigm > 0) {
                voq(ip, voqr(71)) = (2.F * c3.pi) / wk(isigm);
            } else {
                voq(ip, voqr(71)) = c1.ovexcv(71);
            }
        }

        // partitioning output according to Hanson and Phillips (2001)
        if (oqproc(100) || oqproc(110) || oqproc(120) || oqproc(130) || oqproc(140) ||
            oqproc(150) || oqproc(160)) {
            // to achieve minimum storage but guaranteed storage of all
            // partitions DIMXPT = ((MSC+1)/2) * ((MDC-1)/2)
            const int dimxpt = ((msc + 1) / 2) * ((mdc - 1) / 2);
            fortran::Array<float, 2> xpt({7, fortran::Bounds(0, dimxpt)});
            xpt.fill(0.F);
            // compute wind parameters, for partitioning routine
            const float wx = voq(ip, voqr(26));
            const float wy = voq(ip, voqr(26) + 1);
            const float uabs = math::sqrt(wx * wx + wy * wy);
            const float udir = (math::atan2(wy, wx) * 180.F) / c3.pi;

            // compute partitioning and integral parameters per partition
            fortran::Array<float, 2> spec({msc, mdc});
            for (int id = 1; id <= mdc; ++id) {
                for (int is = 1; is <= msc; ++is) {
                    spec(is, id) = acloc(id, is);
                }
            }
            int np = 0;
            swpart(m, io, spec.data(), uabs, udir, voq(ip, voqr(4)), wk_, spcsig_, spcdir_, np,
                   xpt.data(), dimxpt);

            // requested number of swells
            const int noswll = static_cast<int>(c1.outpar(51));
            for (int ivtype = 100; ivtype <= 160; ivtype += 10) {
                if (oqproc(ivtype)) {
                    for (int jv = ivtype; jv <= ivtype + noswll; ++jv) {
                        voq(ip, voqr(jv)) = 0.F;
                    }
                }
            }

            // limit number of partitions in output to 10
            np = std::min(np, 10);
            if (np > 0) {
                if (oqproc(171)) {
                    voq(ip, voqr(171)) = static_cast<float>(fortran::nint(static_cast<float>(np)));
                }
                if (oqproc(100)) {
                    // XPT(:,0) are values for the total wave field, not required
                    // wind sea partition
                    if (xpt(6, 1) >= kWscut && xpt(1, 1) >= 0.F) {
                        voq(ip, voqr(100)) = xpt(1, 1);
                    } else {
                        voq(ip, voqr(100)) = 0.F;
                    }
                    // swell partitions
                    for (int ipt = 1; ipt <= noswll; ++ipt) {
                        int iptsw = ipt;
                        // swell index starts at 2 if there is wind sea
                        if (xpt(6, 1) >= kWscut) {
                            iptsw = ipt + 1;
                        }
                        if (xpt(1, iptsw) >= 0.F) {
                            voq(ip, voqr(100 + ipt)) = xpt(1, iptsw);
                        } else {
                            voq(ip, voqr(100 + ipt)) = 0.F;
                        }
                    }
                }
                // 110 to 160 from rows 2 to 7 of XPT
                for (int row = 2; row <= 7; ++row) {
                    const int ivtype = 90 + 10 * row;
                    if (oqproc(ivtype)) {
                        if (xpt(6, 1) >= kWscut) {
                            voq(ip, voqr(ivtype)) = xpt(row, 1);
                        }
                        for (int ipt = 1; ipt <= noswll; ++ipt) {
                            int iptsw = ipt;
                            if (xpt(6, 1) >= kWscut) {
                                iptsw = ipt + 1;
                            }
                            voq(ip, voqr(ivtype + ipt)) = xpt(row, iptsw);
                        }
                    }
                }
            }
            xpt.deallocate();
        }
    }

    if (flux.allocated()) {
        flux.deallocate();
    }
    if (floc.allocated()) {
        floc.deallocate();
    }

    if (ebloc.allocated()) {
        ebloc.deallocate();
    }
}

}  // namespace barracuda::swan
