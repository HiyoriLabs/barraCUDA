// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "physics/sintgrl.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/brkpar.hpp"
#include "physics/frabre.hpp"
#include "physics/perexc.hpp"
#include "physics/swbidw.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sintgrl(model::Sweep& m, fortran::Io& io, const float* spcdir_,
                          const float* kwave_, float* ac2_, const float* dep2_, float& qb_loc,
                          float* ursell_, float* biphas_, const float* rdx_, const float* rdy_,
                          float& ac2tot, float& etot, float& abrbot, float* ubot_, float& hs,
                          float* qb_, float& hm, float& kmespc, float& smebrk, float& kteta,
                          float* tmbot_, const float* botlv_, float* gambr_, int swpdir,
                          float& urmstop, int iddlow, int iddtop) {
    const auto& c = m.swcomm3;
    auto& w = m.m_wcap;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<float, 1> ursell(ursell_, {mcgrd});
    const fortran::ArrayView<float, 1> biphas(biphas_, {mcgrd});
    const fortran::ArrayView<float, 1> ubot(ubot_, {mcgrd});
    const fortran::ArrayView<float, 1> qb(qb_, {mcgrd});
    const fortran::ArrayView<float, 1> tmbot(tmbot_, {mcgrd});
    const fortran::ArrayView<float, 1> gambr(gambr_, {mcgrd});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SINTGRL");
    }

    w.km_wam = 10.F;
    w.km01 = 10.F;
    w.sigm01 = 10.F;
    w.sigm_10 = 10.F;
    hs = 0.F;
    hm = 0.1F;
    qb(k1) = 0.F;
    abrbot = 0.001F;
    ubot(k1) = 0.F;
    urmstop = 0.F;
    tmbot(k1) = 0.F;

    // The action density of frequency is, summed over directions.
    const auto action = [&](int is) {
        float sum = 0.F;
        for (int id = 1; id <= mdc; ++id) {
            sum = sum + ac2(id, is, k1);
        }
        return sum;
    };

    // Total energy, with the high-frequency tail.
    const float frintf_x_ddir = c.frintf * c.ddir;
    fortran::Automatic<float, 1> etot_dsig({msc}, 0.F);
    fortran::do_concurrent(
        1, msc, [&](int is) { etot_dsig(is) = (action(is) * w.sigpow(is, 2)) * frintf_x_ddir; });
    etot = 0.F;
    for (int is = 1; is <= msc; ++is) {
        etot = etot + etot_dsig(is);
    }
    etot = etot + (etot_dsig(msc) * c.pwtail(6)) / c.frintf;

    // The energy of the highest wave the depth allows.
    const float hmax = c.psurf(2) * dep2(k1);
    const float emax = 0.25F * (hmax * hmax);
    if (c.acupda && etot > emax && c.isurf >= 1 && c.iqcm == 0) {
        const float ratio = emax / etot;
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
            // swancom1.f:5819: maxss, 0. the source.
            ac2(id, is, k1) = fortran::maxss(ratio * ac2(id, is, k1), 0.F);
        });
        if (testfl && m.ocpcomm4.itest >= 80) {
            io.write(m.ocpcomm4.prtest, "(' energy is reduced in SINTGRL', 4(1x, e12.4))")
                << dep2(k1) << emax << etot;
        }
        etot = emax;
    }

    if (etot > 0.F) {
        // The moments, from the action densities as reduced but, as in SWAN,
        // the energies as they were. SWAN also sums the -1st moment of the
        // energy, which nothing uses.
        const float dep = dep2(k1);
        float actot = 0.F;
        float etot1 = 0.F;
        float etot2 = 0.F;
        float etot4 = 0.F;
        float edrktot = 0.F;
        float ektot = 0.F;
        float ub2 = 0.F;
        float ut2 = 0.F;
        float ab2 = 0.F;
        // Each frequency's terms, frequency by frequency; the sums after them
        // add them in SWAN's order.
        fortran::Automatic<float, 1> actot_dsig({msc});
        fortran::Automatic<float, 1> sinh_k_x_dep_2({msc});
        fortran::Automatic<float, 1> tanh_k_x_dep_2({msc});
        fortran::do_concurrent(1, msc, [&](int is) {
            // swancom1.f:5837 and 5840: minss, 30. the source.
            const float kd = fortran::minss(kwave(is, 1) * dep, 30.F);
            const float sinh_kd = math::sinh(kd);
            const float tanh_kd = math::tanh(kd);
            sinh_k_x_dep_2(is) = sinh_kd * sinh_kd;
            tanh_k_x_dep_2(is) = tanh_kd * tanh_kd;
            actot_dsig(is) = (action(is) * w.sigpow(is, 1)) * frintf_x_ddir;
        });
        for (int is = 1; is <= msc; ++is) {
            const float etot_sig2_dsig = actot_dsig(is) * w.sigpow(is, 3);
            actot = actot + actot_dsig(is);
            etot1 = etot1 + actot_dsig(is) * w.sigpow(is, 2);
            etot2 = etot2 + etot_sig2_dsig;
            etot4 = etot4 + actot_dsig(is) * w.sigpow(is, 5);
            edrktot = edrktot + etot_dsig(is) / math::sqrt(kwave(is, 1));
            ektot = ektot + etot_dsig(is) * kwave(is, 1);
            ub2 = ub2 + etot_sig2_dsig / sinh_k_x_dep_2(is);
            ut2 = ut2 + etot_sig2_dsig / tanh_k_x_dep_2(is);
            ab2 = ab2 + etot_dsig(is) / sinh_k_x_dep_2(is);
        }
        const float actot_dsig_msc = actot_dsig(msc);

        // The high-frequency tails.
        w.actot = actot + (c.pwtail(5) * actot_dsig_msc) / c.frintf;
        w.etot1 = etot1 + ((c.pwtail(7) * etot_dsig(msc)) * w.sigpow(msc, 1)) / c.frintf;
        w.etot2 = etot2;
        w.etot4 = etot4;
        w.edrktot =
            edrktot + (c.pwtail(5) * etot_dsig(msc)) / (math::sqrt(kwave(msc, 1)) * c.frintf);
        w.ektot = ektot + ((c.pwtail(8) * etot_dsig(msc)) * kwave(msc, 1)) / c.frintf;

        // The mean frequencies and wave numbers, and the wave height.
        if (w.etot1 > 0.F) {
            w.sigm01 = w.etot1 / etot;
        }
        if (w.ektot > 0.F) {
            w.km01 = w.ektot / etot;
        }
        if (w.actot > 0.F) {
            w.sigm_10 = etot / w.actot;
        }
        if (w.edrktot > 0.F) {
            const float ratio = etot / w.edrktot;
            w.km_wam = ratio * ratio;
            w.sigm_wam = math::sqrt((c.grav * w.km_wam) * math::tanh(w.km_wam * dep));
        }
        if (etot > 1.E-20F) {
            hs = 4.F * math::sqrt(etot);
        }

        // Orbital velocity, excursion and period near the bottom.
        if (ub2 > 0.F) {
            ubot(k1) = math::sqrt(ub2);
        }
        if (ab2 > 0.F) {
            abrbot = math::sqrt(2.F * ab2);
        }
        if (ub2 > 0.F && ab2 > 0.F) {
            tmbot(k1) = c.pi2 * math::sqrt(ab2 / ub2);
        }
        if (ut2 > 0.F) {
            urmstop = math::sqrt(2.F * ut2);
        }
    }

    // Whether this is the point's first encounter in the sweep.
    const bool first = swpdir == 1 || (swpdir == 2 && c.ixcgrd(1) == 1) ||
                       (swpdir == 3 && c.iycgrd(1) == 1) ||
                       (swpdir == 4 && (c.ixcgrd(1) == c.mxc && c.iycgrd(1) == 1));
    const float half_pi = 0.5F * c.pi;

    // The Ursell number and biphase.
    if (c.itriad > 0 || c.isurf == 7) {
        if (first) {
            const float dep = dep2(k1);
            ursell(k1) =
                (c.grav * hs) / (((2.F * math::sqrt(2.F)) * (w.sigm01 * w.sigm01)) * (dep * dep));
            if (c.ibiph == 1) {
                // Eldeberky (1996).
                biphas(k1) = half_pi * (math::tanh(c.ptriad(4) / ursell(k1)) - 1.F);
            } else if (c.ibiph == 2) {
                // Saprykina et al. (2017).
                float dell = 0.F;
                BARRACUDA_HOST_VIA_MODULES(
                    m, perexc(full, io, dell, dep2_, ac2_, &w.sigpow(1, 1), rdx_, rdy_, botlv_));
                // swancom1.f:5924: minss, 1. the source.
                biphas(k1) = half_pi * (fortran::minss(dell / c.ptriad(9), 1.F) - 1.F);
            } else if (c.ibiph == 3) {
                // De Wit (2022), scaled and limited to +-90 degrees, for SWCOMP to
                // average over space.
                float biph = 0.F;
                BARRACUDA_HOST_VIA_MODULES(m, swbidw(full, io, biph, ac2_, &w.sigpow(1, 1), rdx_,
                                                     rdy_, botlv_, &spcdir(1, 2), &spcdir(1, 3)));
                biph = math::sqrt(math::tanh(ursell(k1))) * biph;
                // swancom1.f:5932: maxss, -0.5*PI the source, then minss, 0.5*PI the
                // source.
                m.m_snl3.bphtmp(k1) = fortran::minss(fortran::maxss(biph, -half_pi), half_pi);
            }
        }
    } else {
        ursell(k1) = 0.F;
        biphas(k1) = 0.F;
    }

    // The maximum wave height of the breaker formulation.
    if (c.isurf > 0) {
        // Undefined in SWAN for ISURF 5 and above 7, which BRKPAR does not set.
        float brcoef = 0.F;
        brkpar(m, io, brcoef, &spcdir(1, 2), &spcdir(1, 3), ac2_, &w.sigpow(1, 1), dep2_, botlv_,
               rdx_, rdy_, kwave_, iddlow, iddtop, spcdir(1, 1), kteta);
        if (c.isurf == 6) {
            // The breaker index of BKD.
            if (c.modgam && first) {
                gambr(k1) = brcoef;
            }
            hm = gambr(k1) * dep2(k1);
        } else if (c.isurf == 7) {
            // The breaker index from the asymmetry of breaking waves
            // (Saprykina et al., 2017).
            if (first) {
                if (brcoef < 0.F) {
                    const float biph = biphas(k1);
                    if (biph < 0.F) {
                        brcoef = c.psurf(4) - (0.3F * c.psurf(5)) * biph;
                    } else {
                        // No surf breaking on a negative bed slope.
                        brcoef = 0.F;
                    }
                }
                gambr(k1) = brcoef;
            }
            hm = gambr(k1) * dep2(k1);
        } else {
            hm = brcoef * dep2(k1);
        }
    } else {
        // Breaking off.
        hm = 100.F;
    }

    // The fraction of breakers: Battjes and Janssen (1978), or Thornton and
    // Guza (1983) for ISURF 4.
    if (etot > 0.F) {
        if (c.isurf != 4) {
            frabre(m, io, hm, etot, qb(k1), kteta);
        } else {
            float wh = math::pow((2.F * math::sqrt(2.F * etot)) / hm, c.psurf(5));
            // swancom1.f:6007: minss, 1. the source.
            wh = fortran::minss(wh, 1.F);
            qb(k1) = wh;
        }
    }
    qb_loc = qb(k1);

    if (testfl && m.ocpcomm4.itest >= 60) {
        io.write(m.ocpcomm4.prtest, "(' SINTGRL: ETOT Hs Sigma K Aorb', 5(1X, E11.4))")
            << etot << hs << w.sigm_10 << w.km_wam << abrbot;
    }

    ac2tot = w.actot;
    kmespc = w.km_wam;
    smebrk = w.sigm01;
}

}  // namespace barracuda::swan
