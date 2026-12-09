// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "physics/brkpar.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// The total of sig**2 * AC2 at point kcgrd, and its components along x and y.
struct Totals {
    float etots = 0.F;
    float eex = 0.F;
    float eey = 0.F;
};

BARRACUDA_HD Totals energy_totals(const fortran::ArrayView<const float, 3>& ac2,
                                  const fortran::ArrayView<const float, 1>& spcsig,
                                  const fortran::ArrayView<const float, 1>& ecos,
                                  const fortran::ArrayView<const float, 1>& esin, int mdc, int msc,
                                  int kcgrd) {
    Totals t;
    for (int id = 1; id <= mdc; ++id) {
        float ead = 0.F;
        for (int is = 1; is <= msc; ++is) {
            const float sigma1 = spcsig(is);
            const float detot = (sigma1 * sigma1) * ac2(id, is, kcgrd);
            ead = ead + detot;
        }
        t.etots = t.etots + ead;
        t.eex = t.eex + ead * ecos(id);
        t.eey = t.eey + ead * esin(id);
    }
    return t;
}

}  // namespace

BARRACUDA_HD void brkpar(model::Sweep& m, fortran::Io& io, float& brcoef, const float* ecos_,
                         const float* esin_, const float* ac2_, const float* spcsig_,
                         const float* dep2_, const float* botlv_, const float* rdx_,
                         const float* rdy_, const float* kwave_, int /*iddlow*/, int /*iddtop*/,
                         float /*fdir*/, float& kteta) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> botlv(botlv_, {mcgrd});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {model::Swcomm3::micmax});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const int k1 = c.kcgrd(1);
    const int k2 = c.kcgrd(2);
    const int k3 = c.kcgrd(3);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "BRKPAR");
    }

    // SWAN leaves these undefined on some paths, where only the debug write
    // reads them.
    float cosdir = 0.F;
    float sindir = 0.F;
    float ddds = 0.F;

    if (c.isurf == 1) {
        brcoef = c.psurf(2);
    } else if (c.isurf == 4) {
        brcoef = c.psurf(4);
    } else if (c.isurf == 2) {
        // Bottom slope in the mean wave direction.
        const Totals t = energy_totals(ac2, spcsig, ecos, esin, mdc, msc, k1);
        if (t.etots > 0.F) {
            cosdir = t.eex / t.etots;
            sindir = t.eey / t.etots;
        } else {
            cosdir = 1.F;
            sindir = 0.F;
        }
        const float dddx = rdx(1) * (botlv(k1) - botlv(k2)) + rdx(2) * (botlv(k1) - botlv(k3));
        const float dddy = rdy(1) * (botlv(k1) - botlv(k2)) + rdy(2) * (botlv(k1) - botlv(k3));
        ddds = -1.F * (dddx * cosdir + dddy * sindir);
        if (ddds >= 0.F) {
            // swancom2.f:3167: maxss, 1.E-6 the source.
            ddds = fortran::maxss(ddds, 1.E-6F);
            brcoef = c.psurf(4) + c.psurf(7) * math::exp(-(c.psurf(8) / ddds));
        } else {
            brcoef = c.psurf(6);
        }
    } else if (c.isurf == 3) {
        // kd at the peak of the frequency spectrum.
        float emax = 0.F;
        int isigm = -1;
        for (int is = 1; is <= msc; ++is) {
            float etd = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                etd = etd + (spcsig(is) * ac2(id, is, k1)) * c.ddir;
            }
            if (etd > emax) {
                emax = etd;
                isigm = is;
            }
        }
        const float kp = isigm > 0 ? kwave(isigm, 1) : 0.F;
        const float kpd = kp * dep2(k1);
        if (kpd < 0.F) {
            brcoef = 0.73F;
        } else {
            brcoef = c.psurf(4) * kpd + c.psurf(5);
            // swancom2.f:3201 and 3202: minss, 1.2 the source, then maxss, 0.3 the
            // source.
            brcoef = fortran::minss(brcoef, 1.2F);
            brcoef = fortran::maxss(brcoef, 0.3F);
        }
    } else if (c.isurf == 6) {
        const float dddx = rdx(1) * (botlv(k1) - botlv(k2)) + rdx(2) * (botlv(k1) - botlv(k3));
        const float dddy = rdy(1) * (botlv(k1) - botlv(k2)) + rdy(2) * (botlv(k1) - botlv(k3));
        ddds = -1.F * (dddx + dddy);
        if (ddds > -1.E-5F) {
            ddds = std::abs(ddds);
        }
        if ((1.F / std::abs(ddds)) < 10.F) {
            ddds = 0.1F;
        }
        const float kpd = m.m_wcap.km_wam * dep2(k1);
        const float fac1 = c.psurf(4) + c.psurf(5) * std::abs(ddds);
        const float fac2 = c.psurf(6) + c.psurf(7) * kpd;
        if (fac1 > 0.F) {
            if (fac2 > 0.F) {
                if (fac1 > 5.F * fac2) {
                    brcoef = fac1;
                } else {
                    brcoef = fac1 / math::tanh(fac1 / fac2);
                }
            } else {
                brcoef = fac1;
            }
        } else {
            brcoef = 0.F;
        }
    } else if (c.isurf == 7) {
        // Breaking only when the spectrum carries energy an octave above its
        // peak.
        fortran::Automatic<float, 1> ed({msc});
        fortran::do_concurrent(1, msc, [&](int is) {
            float sum = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                sum = sum + ac2(id, is, k1);
            }
            ed(is) = (sum * spcsig(is)) * c.ddir;
        });
        float emax = 0.F;
        int isigm = -1;
        for (int is = 1; is <= msc; ++is) {
            if (ed(is) > emax) {
                emax = ed(is);
                isigm = is;
            }
        }
        // SWAN leaves e1 and e2 undefined for a spectrum without energy (isigm
        // = -1), yet compares them below: its test for that case is isigm = 0,
        // which never holds. The port takes them as 0, so brcoef is -1.
        float e1 = 0.F;
        float e2 = 0.F;
        if (isigm > 0) {
            e1 = ed(isigm);
            const int is2 = static_cast<int>(math::log(2.F) / c.frintf);
            const float w2 = (2.F - fortran::powi(math::exp(c.frintf), is2)) /
                             (fortran::powi(math::exp(c.frintf), is2 + 1) -
                              fortran::powi(math::exp(c.frintf), is2));
            const float w1 = 1.F - w2;
            if (isigm + is2 < msc) {
                e2 = w1 * ed(isigm + is2) + w2 * ed(isigm + is2 + 1);
            } else {
                e2 = 0.F;
            }
        }
        if (isigm == 0) {
            brcoef = 0.F;
        } else if (e2 > 0.35F * e1) {
            brcoef = c.psurf(4);
        } else {
            brcoef = -1.F;
        }
    }

    if (c.idisrf == 1) {
        // Directional spread, in units of PSURF(15) degrees.
        const Totals t = energy_totals(ac2, spcsig, ecos, esin, mdc, msc, k1);
        float dspr = 0.F;
        if (t.etots > 0.F) {
            cosdir = t.eex / t.etots;
            sindir = t.eey / t.etots;
            // swancom2.f:3320: minss, 1. the source.
            const float fac1 = fortran::minss(math::sqrt(cosdir * cosdir + sindir * sindir), 1.F);
            dspr = math::sqrt(2.F - 2.F * fac1);
        }
        // swancom2.f:3326: maxss, 1. the source.
        kteta = fortran::maxss(dspr / ((c.psurf(15) / 180.F) * c.pi), 1.F);
    } else {
        kteta = 1.F;
    }

    if (m.swcomm4.testfl && m.ocpcomm4.itest >= 40) {
        io.write(m.ocpcomm4.printf,
                 "(' BRKPAR: point nr, dir, depth, slope, br.coeff:',I4,4(1X,E12.4))")
            << c.kcgrd(1) << (math::atan2(sindir, cosdir) * 180.F) / c.pi << dep2(k1) << ddds
            << brcoef;
    }
}

}  // namespace barracuda::swan
