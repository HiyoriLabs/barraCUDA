// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "physics/sbot.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// Madsen et al.'s friction factor FW, from xdum = MF + LOG10(ABRBOT/AKN):
// iterates on ADUM = 1/(4 SQRT(FW)) to solve ADUM + LOG10(ADUM) = xdum.
BARRACUDA_HD float madsen_factor(fortran::Io& io, float xdum) {
    float adum = 0.3F;
    for (int j = 1; j <= 50; ++j) {
        const float cdum = adum;
        const float ddum = ((adum + math::log10(adum)) - xdum) / (1.F + (1.F / adum));
        adum = adum - ddum;
        if (std::abs(cdum - adum) < 1.E-4F) {
            return 1.F / (16.F * (adum * adum));
        }
    }
    io.write(6, "*") << " error in iteration fw: Madsen formulation";
    return 1.F / (16.F * (adum * adum));
}

// Smith et al.'s friction factor for roughness akn under orbits of amplitude
// abrbot.
BARRACUDA_HD float friction_factor(float akn, float abrbot) {
    if ((akn / abrbot) < 0.63F) {
        return math::exp((5.213F * math::pow(akn / abrbot, 0.194F)) - 5.977F);
    }
    return 0.3F;
}

}  // namespace

BARRACUDA_HD void sbot(model::Sweep& m, fortran::Io& io, float abrbot, const float* dep2_,
                       const float* ecos_, const float* esin_, const float* ac2_, float* imatda_,
                       const float* kwave_, const float* spcsig_, const float* ubot_,
                       const float* ux2_, const float* uy2_, const int* idcmin_, const int* idcmax_,
                       int it, int iter, int swpdir, float* plbtfr_, int isstop, float* dissc1_,
                       bool varfr, float* frcoef_) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mdisp = model::Swcomm3::mdisp;
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ubot(ubot_, {mcgrd});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {mcgrd});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<float, 3> plbtfr(plbtfr_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, mdisp});
    const fortran::ArrayView<float, 1> frcoef(frcoef_, {mcgrd});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int iptst = m.swcomm4.iptst;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SBOT");
    }

    if (!(c.ibot >= 1 && dep2(k1) > 0.F)) {
        return;
    }

    // SWAN leaves CFBOT undefined for IBOT above 5.
    fortran::Automatic<float, 1> cfbot({msc}, 0.F);
    const auto fill = [&](float value) {
        fortran::do_concurrent(1, msc, [&](int is) { cfbot(is) = value; });
    };
    if (c.ibot == 1) {
        // JONSWAP.
        fill(c.pbot(3) / (c.grav * c.grav));
    } else if (c.ibot == 2) {
        // Collins (1972).
        const float cfw = varfr ? frcoef(k1) : c.pbot(2);
        fill((cfw * ubot(k1)) / c.grav);
    } else if (c.ibot == 3) {
        // Madsen et al. (1988).
        float akn = varfr ? frcoef(k1) : c.pbot(5);
        if (!(akn != 0.F)) {
            akn = 0.001F;
        }
        const float fw = (abrbot / akn) > 1.57F
                             ? madsen_factor(io, c.pbot(4) + math::log10(abrbot / akn))
                             : 0.3F;
        fill((ubot(k1) * fw) / (math::sqrt(2.F) * c.grav));
    } else if (c.ibot == 4) {
        // JONSWAP's coefficient, interpolated in the directional spreading
        // between PBOT(8) and PBOT(9) degrees.
        fortran::do_concurrent(1, msc, [&](int is) {
            float etot = 0.F;
            float eex = 0.F;
            float eey = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                const float ead = spcsig(is) * ac2(id, is, k1);
                etot = etot + ead;
                eex = eex + ead * ecos(id);
                eey = eey + ead * esin(id);
            }
            float dsp = 0.F;
            if (etot > 0.F) {
                // swancom2.f:403: minss, 1. the source.
                const float xdum =
                    1.F - fortran::minss(math::sqrt((eex * eex) + (eey * eey)) / etot, 1.F);
                dsp = (math::sqrt(2.F * xdum) * 180.F) / c.pi;
            }
            if (dsp < c.pbot(8)) {
                cfbot(is) = c.pbot(6);
            } else if (dsp > c.pbot(9)) {
                cfbot(is) = c.pbot(7);
            } else {
                cfbot(is) = c.pbot(6) + (((c.pbot(7) - c.pbot(6)) * (dsp - c.pbot(8))) /
                                         (c.pbot(9) - c.pbot(8)));
            }
            cfbot(is) = cfbot(is) / (c.grav * c.grav);
        });
    } else if (c.ibot == 5) {
        // Smith et al. (2011): the roughness of ripples, of sheet flow or of
        // the grains, from the Shields parameter.
        const float s = c.pbot(6);
        const float d = c.pbot(7);
        float fw = 0.F;
        if ((c.nstatc == 1 && it == 1) || (c.nstatc == 0 && iter == 1)) {
            // The grains' roughness, to start with.
            fw = friction_factor(2.5F * d, abrbot);
        } else {
            // The previous iteration's.
            fw = frcoef(k1);
        }
        const float phi = (ubot(k1) * ubot(k1)) / (((s - 1.F) * c.grav) * d);
        const float theta = (0.5F * fw) * phi;
        const float dast = math::pow((c.grav * (s - 1.F)) / (1.36E-6F * 1.36E-6F), 1.F / 3.F) * d;
        const float thetac =
            (0.3F / (1.F + (1.2F * dast))) + (0.055F * (1.F - math::pow(2.718F, -(0.02F * dast))));
        float akn = 0.F;
        if (theta <= 1.F && theta >= thetac) {
            const float riph = phi > 10.F ? abrbot * (21.F * math::pow(phi, -1.85F))
                                          : abrbot * (0.275F - (0.022F * math::pow(phi, 0.5F)));
            const float ripw = riph / (0.342F - (0.34F * math::pow(theta, 0.25F)));
            akn = ((8.F * (riph * riph)) / ripw) + ((170.F * d) * math::pow(theta - 0.05F, 0.5F));
        } else if (theta > 1.F) {
            akn = (170.F * d) * math::pow(theta - 0.05F, 0.5F);
        } else {
            akn = 2.5F * d;
        }
        fw = friction_factor(akn, abrbot);
        fill((ubot(k1) * fw) / (math::sqrt(2.F) * c.grav));
        if (swpdir == 1 || (swpdir == 2 && c.ixcgrd(1) == 1) || (swpdir == 3 && c.iycgrd(1) == 1) ||
            (swpdir == 4 && (c.ixcgrd(1) == c.mxc && c.iycgrd(1) == 1))) {
            frcoef(k1) = fw;
        }
    }

    if (testfl && m.ocpcomm4.itest >= 60) {
        io.write(m.ocpcomm4.prtest, "(' SBOT :IBOT INDX DEP CFBOT:', 2I5, 2E12.4)")
            << c.ibot << k1 << dep2(k1) << cfbot(1);
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        const float kd = kwave(is, 1) * dep2(k1);
        if (kd < 10.F) {
            const float ratio = spcsig(is) / math::sinh(kd);
            const float facb = cfbot(is) * (ratio * ratio);
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                float sboteo = facb;
                if (c.ibot == 2 && c.icur == 1 && c.pbot(1) > 0.F) {
                    // Collins' term for waves on a current.
                    const float curr = (ux2(k1) * ecos(id)) + (uy2(k1) * esin(id));
                    const float uc = std::abs(curr);
                    sboteo = facb + ((c.pbot(1) * uc) * (ratio * ratio));
                }
                imatda(id, is) = imatda(id, is) + sboteo;
                if (testfl) {
                    plbtfr(id, is, iptst) = -1.F * sboteo;
                }
                if constexpr (model::kRecordAdddis) {
                    dissc1(id, is, 3) = dissc1(id, is, 3) + sboteo;
                }
            }
        }
    });
}

}  // namespace barracuda::swan
