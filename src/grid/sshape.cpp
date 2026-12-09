// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/sshape.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "service/degcnv.hpp"
#include "service/gammaf.hpp"

namespace barracuda::swan {

void sshape(model::Modules& m, fortran::Io& io, float* acloc_, const float* spcsig_,
            const float* spcdir_, int fshapl, int dshapl) {
    static int ient = 0;
    strace(m, io, ient, "SSHAPE");
    const model::Swcomm3& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<float, 2> acloc(acloc_, {mdc, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    if (itest >= 80) {
        fortran::Transfer write = io.write(prtest, "(' entry SSHAPE ', 2I3, 4E12.4)");
        write << fshapl << dshapl;
        for (int jj = 1; jj <= 4; ++jj) {
            write << c3.spparm(jj);
        }
    }

    int lshape = 0;
    bool logpm = false;
    if (fshapl < 0) {
        lshape = -fshapl;
        logpm = false;
    } else {
        lshape = fshapl;
        logpm = true;
    }

    if (c3.spparm(1) <= 0.F) {
        msgerr(m, io, 1, "sign. wave height at boundary is not positive");
    }

    float pkper = c3.spparm(2);
    int itper = 0;
    int isp = 0;
    if (lshape == 3) {
        // select bin closest to given period
        float difper = 1.E10F;
        for (int is = 1; is <= msc; ++is) {
            if (std::abs(pkper - (c3.pi2 / spcsig(is))) < difper) {
                isp = is;
                difper = std::abs(pkper - (c3.pi2 / spcsig(is)));
            }
        }
    }

    // compute spectral shape using peak period PKPER
    float fac = 1.F;
    float ctott = 0.F;
    float mper = 0.F;
    for (;;) {
        const float fpk = 1.F / pkper;
        const float fpk4 = fortran::powi<4>(fpk);
        float salpha = 0.F;
        float aux1 = 0.F;
        float aux3 = 0.F;
        if (lshape == 1) {
            salpha = (((c3.spparm(1) * c3.spparm(1)) * fpk4) * 5.F) / 16.F;
        } else if (lshape == 2 || lshape == 5) {
            // *** SALPHA = alpha*(grav**2)/(2.*pi)**4)
            salpha = ((c3.spparm(1) * c3.spparm(1)) * fpk4) /
                     (((0.06533F * math::pow(c3.pshape(1), 0.8015F)) + 0.13467F) * 16.F);
        } else if (lshape == 4) {
            aux1 = (c3.spparm(1) * c3.spparm(1)) / ((16.F * math::sqrt(c3.pi2)) * c3.pshape(2));
            aux3 = 2.F * (c3.pshape(2) * c3.pshape(2));
        }
        ctott = 0.F;
        for (int is = 1; is <= msc; ++is) {
            if (lshape == 1) {
                // *** LSHAPE = 1 : Pierson and Moskowitz ***
                const float sf = spcsig(is) / c3.pi2;
                const float sf4 = fortran::powi<4>(sf);
                const float sf5 = fortran::powi<5>(sf);
                const float ra = ((salpha / sf5) * math::exp(-((5.F * fpk4) / (4.F * sf4)))) /
                                 (c3.pi2 * spcsig(is));
                acloc(mdc, is) = ra;
            } else if (lshape == 2 || lshape == 5) {
                // *** LSHAPE = 2 : JONSWAP ***
                // *** LSHAPE = 5 : TMA     ***
                const float sf = spcsig(is) / c3.pi2;
                const float sf4 = fortran::powi<4>(sf);
                const float sf5 = fortran::powi<5>(sf);
                const float cpshap = (1.25F * fpk4) / sf4;
                float ra = 0.F;
                if (cpshap > 10.F) {
                    ra = 0.F;
                } else {
                    ra = (salpha / sf5) * math::exp(-cpshap);
                }
                if (lshape == 5) {
                    const float dp = c3.pshape(3);
                    float k = 0.F;
                    float cg = 0.F;
                    float n = 0.F;
                    float nd = 0.F;
                    kscip1(m, io, 1, &spcsig(is), dp, &k, &cg, &n, &nd);
                    const float tanh_kd = math::tanh(k * dp);
                    ra = (ra * (tanh_kd * tanh_kd)) / (2.F * n);
                }
                float coeff = 0.F;
                if (sf < fpk) {
                    coeff = 0.07F;
                } else {
                    coeff = 0.09F;
                }
                const float width = (sf - fpk) / (coeff * fpk);
                const float apshap = 0.5F * (width * width);
                float syf = 0.F;
                if (apshap > 10.F) {
                    syf = 1.F;
                } else {
                    const float ppshap = math::exp(-apshap);
                    syf = math::pow(c3.pshape(1), ppshap);
                }
                ra = (syf * ra) / (spcsig(is) * c3.pi2);
                acloc(mdc, is) = ra;
                if (itest >= 120) {
                    io.write(prtest, "(' SSHAPE freq. ', 8E12.4)")
                        << sf << salpha << cpshap << apshap << syf << ra;
                }
            } else if (lshape == 3) {
                // *** all energy concentrated in one BIN ***
                if (is == isp) {
                    acloc(mdc, is) = (c3.spparm(1) * c3.spparm(1)) /
                                     ((16.F * (spcsig(is) * spcsig(is))) * c3.frintf);
                } else {
                    acloc(mdc, is) = 0.F;
                }
            } else if (lshape == 4) {
                // *** energy Gaussian distributed (wave-current tests) ***
                const float offset = spcsig(is) - (c3.pi2 / pkper);
                const float aux2 = offset * offset;
                const float ra = (aux1 * math::exp(-((1.F * aux2) / aux3))) / spcsig(is);
                acloc(mdc, is) = ra;
            } else {
                if (is == 1) {
                    msgerr(m, io, 2, "Wrong type for frequency shape");
                    io.write(printf, "*") << " -> " << fshapl << lshape;
                }
            }
            if (itest >= 10) {
                ctott = ctott + ((c3.frintf * acloc(mdc, is)) * (spcsig(is) * spcsig(is)));
            }
        }
        if (itest >= 10) {
            if (c3.spparm(1) > 0.01F) {
                const float hstmp = 4.F * math::sqrt(ctott);
                if (std::abs(hstmp - c3.spparm(1)) > 0.1F * c3.spparm(1)) {
                    io.write(
                        printf,
                        "(' SSHAPE, deviation in Hs, should be ', F8.3, ', calculated ', F8.3)")
                        << c3.spparm(1) << hstmp;
                }
            }
        }

        // if mean frequency was given recalculate PKPER and restart
        if (!logpm && itper < 10) {
            itper = itper + 1;
            // calculate average frequency
            float am0 = 0.F;
            float am1 = 0.F;
            float as2 = 0.F;
            float as3 = 0.F;
            for (int is = 1; is <= msc; ++is) {
                as2 = acloc(mdc, is) * (spcsig(is) * spcsig(is));
                as3 = as2 * spcsig(is);
                am0 = am0 + as2;
                am1 = am1 + as3;
            }
            // contribution of tail to total energy density
            float pptail = c3.pwtail(1) - 1.F;
            const float aptail = 1.F / (pptail * (1.F + (pptail * (c3.frinth - 1.F))));
            am0 = (am0 * c3.frintf) + (aptail * as2);
            pptail = c3.pwtail(1) - 2.F;
            const float eptail = 1.F / (pptail * (1.F + (pptail * (c3.frinth - 1.F))));
            am1 = (am1 * c3.frintf) + (eptail * as3);
            // Mean period:
            if (am1 != 0.F) {
                mper = (c3.pi2 * am0) / am1;
            } else {
                msgerr(m, io, 3, " first moment is zero in calculating the");
                msgerr(m, io, 3, " spectrum at boundary using param. bc.");
            }
            if (itest >= 80) {
                io.write(prtest, "(' SSHAPE iter=', I2, '  period values:', 3F7.2)")
                    << itper << c3.spparm(2) << mper << pkper;
            }
            if (std::abs(mper - c3.spparm(2)) > 0.01F * c3.spparm(2)) {
                // modification suggested by Mauro Sclavo
                pkper = (c3.spparm(2) / mper) * pkper;
                continue;
            }
        }
        break;
    }

    if (itper >= 10) {
        msgerr(m, io, 3, "No convergence calculating the spectrum");
        msgerr(m, io, 3, "at the boundary using parametric bound. cond.");
    }

    // now introduce distribution over directions
    const float adir = (c3.pi * degcnv(m, io, c3.spparm(3))) / 180.F;
    float ms = 0.F;
    if (dshapl == 1) {
        const float dd = c3.spparm(4);
        if (dd > 23.F) {
            fac = 1.2F;
        } else if (dd > 17.F) {
            fac = 1.096F;
        } else {
            fac = 1.01F;
        }
        const float dspr = (c3.pi * c3.spparm(4)) / 180.F;
        // swanser.f:4194: maxss, 1. the source.
        ms = fortran::maxss((fac * fortran::powi<-2>(dspr)) - 2.F, 1.F);
    } else {
        ms = c3.spparm(4);
    }
    float ctot = 0.F;
    if (ms < 12.F) {
        const float gamma1 = gammaf(m, io, (0.5F * ms) + 1.F);
        const float gamma2 = gammaf(m, io, (0.5F * ms) + 0.5F);
        ctot = gamma1 / (math::sqrt(c3.pi) * gamma2);
    } else {
        ctot = math::sqrt((0.5F * ms) / c3.pi) / (1.F - (0.25F / ms));
    }
    if (itest >= 100) {
        float esom = 0.F;
        for (int is = 1; is <= msc; ++is) {
            esom = esom + ((c3.frintf * (spcsig(is) * spcsig(is))) * acloc(mdc, is));
        }
        const float gam1 = gammaf(m, io, (0.5F * ms) + 1.F);
        const float gam2 = gammaf(m, io, (0.5F * ms) + 0.5F);
        io.write(prtest, "*") << " SSHAPE dir " << (4.F * math::sqrt(std::abs(esom)))
                              << c3.spparm(1) << ctot << ms << gam1 << gam2 << ctot;
    }
    bool dverif = false;
    ctott = 0.F;
    for (int id = 1; id <= mdc; ++id) {
        const float acos = math::cos(spcdir(id, 1) - adir);
        float cdir = 0.F;
        if (acos > 0.F) {
            // swanser.f:4218: maxss, 1.E-10 the source.
            cdir = ctot * fortran::maxss(math::pow(acos, ms), 1.E-10F);
            if (!c3.fulcir) {
                if (acos >= math::cos(c3.ddir)) {
                    dverif = true;
                }
            }
        } else {
            cdir = 0.F;
        }
        if (itest >= 10) {
            ctott = ctott + (cdir * c3.ddir);
        }
        if (itest >= 100) {
            io.write(prtest, "(' ID Spcdir Cdir: ',I3,3(1X,E10.4))") << id << spcdir(id, 1) << cdir;
        }
        for (int is = 1; is <= msc; ++is) {
            acloc(id, is) = cdir * acloc(mdc, is);
        }
    }
    if (itest >= 10) {
        if (std::abs(ctott - 1.F) > 0.1F) {
            io.write(printf, "(' SSHAPE, integral of Cdir is not 1, but:', F6.3)") << ctott;
        }
    }
    if (!c3.fulcir && !dverif) {
        msgerr(m, io, 1, "incident direction is outside sector");
    }
}

}  // namespace barracuda::swan
