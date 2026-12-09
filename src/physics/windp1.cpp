// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/windp1.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/surf_rough_ecmwf.hpp"
#include "physics/surf_rough_fan.hpp"

namespace barracuda::swan {
namespace {

// The drag coefficient of IDRAG 3 before the cap CDCAP: it depends on the
// wind speed w and, through the coefficients A to E, on the directional
// spread dspr in degrees.
BARRACUDA_HD float spread_drag(float w, float dspr) {
    constexpr float uref1 = 27.5F;
    constexpr float na = 1.05F;
    constexpr float nb = 1.25F;
    constexpr float nc = 1.4F;
    constexpr float ca = 0.7F;
    constexpr float cb = 1.1F;
    constexpr float cc = 6.F;
    constexpr float nsl1 = 30.F;
    constexpr float nsh1 = 80.F;
    constexpr float cs = 50.F;
    constexpr float uref2 = 54.F;
    constexpr float nd = 2.3F;
    constexpr float ne = 10.F;
    constexpr float cd = 8.2F;
    constexpr float ce = 2.5F;
    constexpr float nsl2 = 45.F;
    constexpr float nsh2 = 55.F;

    const float utl1 = w / uref1;
    const float utl2 = w / uref2;
    float a = ca;
    float b = cb;
    float c = cc;
    float d = cd;
    float e = ce;
    if (dspr != cs) {
        a = na;
        b = nb;
        c = nc;
        d = nd;
        e = ne;
        if (dspr > nsl1 && dspr < cs) {
            float fac = (dspr - nsl1) / (cs - nsl1);
            a = a + fac * (ca - na);
            b = b + fac * (cb - nb);
            c = c + fac * (cc - nc);
            if (dspr > nsl2) {
                fac = (dspr - nsl2) / (cs - nsl2);
                d = d + fac * (cd - nd);
                e = e + fac * (ce - ne);
            }
        } else if (dspr > cs && dspr < nsh1) {
            float fac = (dspr - nsh1) / (cs - nsh1);
            a = a + fac * (ca - na);
            b = b + fac * (cb - nb);
            c = c + fac * (cc - nc);
            if (dspr < nsh2) {
                fac = (dspr - nsh2) / (cs - nsh2);
                d = d + fac * (cd - nd);
                e = e + fac * (ce - ne);
            }
        }
    }
    // swancom3.f:984 and 1077: minss, D*(1-UTL2**E) the source; 985 and 1078:
    // maxss, 0.7 the source.
    float cdrag = fortran::minss(a + b * math::pow(utl1, c), d * (1.F - math::pow(utl2, e)));
    cdrag = fortran::maxss(cdrag, 0.7F);
    return cdrag * 0.001F;
}

// The drag coefficient of IDRAG 2 before the cap CDCAP.
BARRACUDA_HD float quadratic_drag(float w) {
    constexpr float uref = 31.5F;
    constexpr float pp = 0.55F;
    constexpr float qq = 2.97F;
    constexpr float rr = -1.49F;
    const float utl = w / uref;
    return ((pp + qq * utl) + (rr * utl) * utl) * 0.001F;
}

}  // namespace

BARRACUDA_HD void windp1(model::Sweep& m, fortran::Io& io, float& wind10, float& thetaw,
                         int& idwmin, int& idwmax, float& fpm, float& ufric, const float* wx2_,
                         const float* wy2_, bool* anywnd_, const float* spcdir_, const float* ux2_,
                         const float* uy2_, const float* spcsig_, const float* ac2_,
                         const float* genc0_, const float* kwave_) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 1> wx2(wx2_, {mcgrd});
    const fortran::ArrayView<const float, 1> wy2(wy2_, {mcgrd});
    const fortran::ArrayView<bool, 1> anywnd(anywnd_, {mdc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {mcgrd});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "WINDP1");
    }

    float awx = 0.F;
    float awy = 0.F;
    if (m.swcomm2.varwi) {
        awx = wx2(k1);
        awy = wy2(k1);
    } else {
        awx = c.u10 * math::cos(c.wdic);
        awy = c.u10 * math::sin(c.wdic);
    }
    float rwx = awx;
    float rwy = awy;
    if (c.icur != 0) {
        rwx = awx - ux2(k1);
        rwy = awy - uy2(k1);
    }
    wind10 = math::sqrt(fortran::powi<2>(rwx) + fortran::powi<2>(rwy));
    if (wind10 > 0.F) {
        thetaw = math::atan2(rwy, rwx);
        thetaw = fortran::mod(thetaw + c.pi2, c.pi2);
    } else {
        thetaw = 0.F;
    }
    const float sdmean = 0.5F * (spcdir(1, 1) + spcdir(mdc, 1));
    if (thetaw < sdmean - c.pi) {
        thetaw = thetaw + 2.F * c.pi;
    }
    if (thetaw > sdmean + c.pi) {
        thetaw = thetaw - 2.F * c.pi;
    }

    if ((thetaw - 0.5F * c.pi) <= spcdir(1, 1)) {
        if ((thetaw + 1.5F * c.pi) >= spcdir(mdc, 1)) {
            idwmin = 1;
        } else {
            idwmin = fortran::nint(((thetaw + 1.5F * c.pi) - spcdir(1, 1)) / c.ddir) + 1;
        }
    } else {
        idwmin = fortran::nint(((thetaw - 0.5F * c.pi) - spcdir(1, 1)) / c.ddir) + 1;
    }
    if ((thetaw + 0.5F * c.pi) >= spcdir(mdc, 1)) {
        if ((thetaw - 1.5F * c.pi) <= spcdir(1, 1)) {
            idwmax = mdc;
        } else {
            idwmax = fortran::nint(((thetaw - 1.5F * c.pi) - spcdir(1, 1)) / c.ddir) + 1;
        }
    } else {
        idwmax = fortran::nint(((thetaw + 0.5F * c.pi) - spcdir(1, 1)) / c.ddir) + 1;
    }
    if (idwmin > idwmax) {
        idwmax = mdc + idwmax;
    }

    fortran::do_concurrent(1, mdc, [&](int id) { anywnd(id) = false; });
    if (testfl && itest >= 30) {
        io.write(m.ocpcomm4.printf, "(' WINDP1: IDWMIN IDWMAX :',2I15)") << idwmin << idwmax;
    }
    for (int iddum = idwmin; iddum <= idwmax; ++iddum) {
        const int id = ((iddum - 1 + mdc) % mdc) + 1;
        anywnd(id) = true;
        if (testfl && itest >= 40) {
            io.write(m.ocpcomm4.printf, "(' WINDP1: IDDUM ID ANYWND :',2I5,L4)")
                << iddum << id << anywnd(id);
        }
    }

    // The directional spread in degrees; SWAN sets it only for IDRAG 3, the
    // only drag formula that uses it.
    float dspr = 0.F;
    if (c.idrag == 3) {
        float eex = 0.F;
        float eey = 0.F;
        float etots = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            float ead = 0.F;
            for (int is = 1; is <= msc; ++is) {
                const float sigma1 = spcsig(is);
                const float detot = fortran::powi<2>(sigma1) * ac2(id, is, k1);
                ead = ead + detot;
            }
            etots = etots + ead;
            eex = eex + ead * spcdir(id, 2);
            eey = eey + ead * spcdir(id, 3);
        }
        if (etots > 0.F) {
            const float cosdir = eex / etots;
            const float sindir = eey / etots;
            // swancom3.f:901: minss, SQRT(...) the source.
            const float fac = fortran::minss(
                1.F, math::sqrt(fortran::powi<2>(cosdir) + fortran::powi<2>(sindir)));
            dspr = math::sqrt(2.F - 2.F * fac);
        } else {
            dspr = 0.F;
        }
        dspr = (dspr * 180.F) / c.pi;
    }

    // SWAN leaves CDRAG undefined for IWIND 1 and 2 with IDRAG outside 1 to 3;
    // with IWIND 3 and above it is not used then.
    float cdrag = 0.F;
    if (c.iwind == 1 || c.iwind == 2) {
        if (wind10 < c.pwind(12)) {
            wind10 = c.pwind(12);
        }
        fpm = (((2.F * c.pi) * c.pwind(13)) * c.grav) / wind10;
        if (c.idrag == 1) {
            if (wind10 > 7.5F) {
                cdrag = (0.8F + 0.065F * wind10) * 0.001F;
                // swancom3.f:933: minss, CDRAG the source.
                cdrag = fortran::minss(c.cdcap, cdrag);
            } else {
                cdrag = 0.0012875F;
            }
        } else if (c.idrag == 2) {
            cdrag = quadratic_drag(wind10);
            // swancom3.f:941: minss, CDCAP the source.
            cdrag = fortran::minss(cdrag, c.cdcap);
        } else if (c.idrag == 3) {
            cdrag = spread_drag(wind10, dspr);
            // swancom3.f:987: minss, CDCAP the source.
            cdrag = fortran::minss(cdrag, c.cdcap);
        }
        ufric = math::sqrt(cdrag) * wind10;
        wind10 = wind10 * math::sqrt(((0.8F + 0.065F * wind10) * 0.001F) /
                                     ((0.8F + 0.065F * 15.F) * 0.001F));
    } else if (c.iwind >= 3) {
        if (c.idrag == 1) {
            if (wind10 > 7.5F) {
                cdrag = (0.8F + 0.065F * wind10) * 0.001F;
                // swancom3.f:1018: minss, CDCAP the source.
                cdrag = fortran::minss(cdrag, c.cdcap);
            } else {
                cdrag = 0.0012875F;
            }
            ufric = math::sqrt(cdrag) * wind10;
        } else if (c.idrag == 2) {
            cdrag = quadratic_drag(wind10);
            // swancom3.f:1029: minss, CDCAP the source.
            cdrag = fortran::minss(cdrag, c.cdcap);
            if (wind10 > 50.7F) {
                ufric = 1.9441F;
            } else {
                ufric = math::sqrt(cdrag) * wind10;
            }
        } else if (c.idrag == 3) {
            cdrag = spread_drag(wind10, dspr);
            // swancom3.f:1080: minss, CDCAP the source.
            cdrag = fortran::minss(cdrag, c.cdcap);
            ufric = math::sqrt(cdrag) * wind10;
        } else if (c.idrag == 4) {
            cdrag = ((-(0.016F * fortran::powi<2>(wind10)) + 0.967F * wind10) + 8.058F) * 0.0001F;
            ufric = math::sqrt(cdrag) * wind10;
            if (wind10 > 50.33F) {
                ufric = 2.02558F;
            }
            // swancom3.f:1097: minss, USCAP the source.
            ufric = fortran::minss(ufric, c.uscap) * math::sqrt(c.cdfac);
        } else if (c.idrag == 5) {
            surf_rough_fan(c.fpi, wind10, ufric, cdrag);
            fpm = c.grav / (28.F * ufric);
        } else if (c.idrag == 6) {
            BARRACUDA_HOST_VIA_MODULES(
                m, surf_rough_ecmwf(full, wind10, ufric, genc0_, spcsig_, kwave_, cdrag));
        }
        if (c.idrag < 5) {
            // swancom3.f:1112: maxss, 1.E-15 the source.
            ufric = fortran::maxss(ufric, 1.E-15F);
            fpm = c.grav / (28.F * ufric);
        }
    }

    if (testfl && itest >= 50) {
        io.write(m.ocpcomm4.printf, "(' WINDP1:INDEX MDC MCGRD IWND:',4I5)")
            << c.kcgrd(1) << mdc << mcgrd << c.iwind;
        io.write(m.ocpcomm4.printf, "('       : THAW WIND10 WDIC U10 :',4E12.4)")
            << thetaw << wind10 << c.wdic << c.u10;
        io.write(m.ocpcomm4.printf, "('       : GRAV PI DDIR VARWI     :',3E12.4,L6)")
            << c.grav << c.pi << c.ddir << m.swcomm2.varwi;
        io.write(m.ocpcomm4.printf, "('       : IDWMIN IDWMAX FPM UFR:',2I4,2E12.4)")
            << idwmin << idwmax << fpm << ufric;
        io.write(m.ocpcomm4.printf, "*");
    }
}

}  // namespace barracuda::swan
