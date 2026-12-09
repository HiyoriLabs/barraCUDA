// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.f.

#include "solver/source.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/math.hpp"
#include "physics/fac4ww.hpp"
#include "physics/filbrg.hpp"
#include "physics/filnl3.hpp"
#include "physics/filsin.hpp"
#include "physics/range4.hpp"
#include "physics/sbot.hpp"
#include "physics/sice.hpp"
#include "physics/smud.hpp"
#include "physics/ssurf.hpp"
#include "physics/sswell_ardhuin.hpp"
#include "physics/sswell_rogers.hpp"
#include "physics/sswell_zieger.hpp"
#include "physics/sturbv.hpp"
#include "physics/sveg.hpp"
#include "physics/swbragg1.hpp"
#include "physics/swbragg2.hpp"
#include "physics/swbragg3.hpp"
#include "physics/swcap.hpp"
#include "physics/swcap8.hpp"
#include "physics/swdcta.hpp"
#include "physics/swdncta.hpp"
#include "physics/swfb.hpp"
#include "physics/swftim.hpp"
#include "physics/swind0.hpp"
#include "physics/swind0_nrl.hpp"
#include "physics/swind3.hpp"
#include "physics/swind4.hpp"
#include "physics/swind5.hpp"
#include "physics/swind_dbyb.hpp"
#include "physics/swintfxnl.hpp"
#include "physics/swlta.hpp"
#include "physics/swsnl1.hpp"
#include "physics/swsnl2.hpp"
#include "physics/swsnl3.hpp"
#include "physics/swsnl4.hpp"
#include "physics/swsnl8.hpp"
#include "physics/wndpar.hpp"

namespace barracuda::swan {

namespace {

// SWAN's test for the sweeps and points at which SOURCE computes a source
// term for the full circle, which it then reads back in every sweep.
BARRACUDA_HD bool full_circle_point(const auto& c3, int swpdir, int ix, int iy) {
    return swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
           (swpdir == 4 && (ix == c3.mxc && iy == 1));
}

// The bit of slot k in a SourceSlots mask.
BARRACUDA_HD constexpr unsigned slot(int k) {
    return 1U << (k - 1);
}

}  // namespace

BARRACUDA_HD SourceSlots source_slots(const model::Swcomm3& c3, const model::Swcomm2& c2) {
    SourceSlots s;
    // Dissipation: whitecapping, surf breaking, bottom friction, swell,
    // vegetation, turbulence, mud and sea ice.
    if (c3.iwcap >= 1 && c3.iwcap <= 7) {
        s.dissc0 |= slot(1);
        s.dissc1 |= slot(1);
    }
    if (c3.iwcap == 8) {
        s.dissc1 |= slot(1) | slot(4);
    }
    if (c3.isurf >= 1) {
        s.dissc0 |= slot(2);
        s.dissc1 |= slot(2);
    }
    if (c3.ibot >= 1) {
        s.dissc1 |= slot(3);
    }
    if (c3.iveg >= 1) {
        s.dissc1 |= slot(5);
    }
    if (c3.iturbv >= 1) {
        s.dissc1 |= slot(6);
    }
    if (c3.imud >= 1) {
        s.dissc1 |= slot(7);
    }
    if (c3.iice > 2) {
        s.dissc1 |= slot(8);
    }
    // Generation: wind input, and with GEN1 and GEN2 its implicit part.
    if (c3.iwind >= 1) {
        s.genc0 |= slot(1);
    }
    if (c3.iwind == 1 || c3.iwind == 2 || gen2_first_guess(c3, c2)) {
        s.genc1 |= slot(1);
    }
    // Redistribution: quadruplets, triads, Bragg scattering and the QC
    // model's scattering, which FILQCM adds after SOURCE.
    if (c3.iquad >= 1) {
        s.redc0 |= slot(1);
        s.redc1 |= slot(1);
    }
    if (c3.itriad > 0) {
        s.redc0 |= slot(2);
        s.redc1 |= slot(2);
    }
    if (c3.ibrag >= 1 && c3.ibrag <= 3) {
        s.redc0 |= slot(3);
    }
    if (c3.iqcm > 0) {
        s.redc0 |= slot(4);
    }
    return s;
}

BARRACUDA_HD void source(
    model::Sweep& m, fortran::Io& io, int iter, int ix, int iy, int swpdir, const float* kwave_,
    const float* spcsig_, const float* ecos_, const float* esin_, const float* ac2_,
    const float* dep2_, float* imatda_, float* imatra_, float abrbot, float kmespc,
    float /*smespc*/, const float* ubot_, float& ufric, const float* ux2_, const float* uy2_,
    const int* idcmin_, const int* idcmax_, int iddlow, int iddtop, int idwmin, int idwmax,
    int isstop, float* plwnds_, float* plwndd_, float* plwcap_, float* plbtfr_, float* plswel_,
    float* plwbrk_, float* plnl4s_, float* plnl4d_, float* plvegt_, float* plturb_, float* plmud_,
    float* plice_, float* plbrag_, float* pltri_, float /*hs*/, float etot, float qbloc,
    float thetaw, float hm, float& fpm, float wind10, float& etotw, bool* groww_, float* alimw_,
    float smebrk, float kteta, float& snlc1, float& dal1, float& dal2, float& dal3, float* ue_,
    float* sa1_, float* sa2_, float* da1c_, float* da1p_, float* da1m_, float* da2c_, float* da2p_,
    float* da2m_, float* sfnl_, float* dsnl_, float* memnl4_, int* wwint_, float* wwawg_,
    float* wwswg_, const float* cgo_, float* ustar_, float* zelen_, const float* spcdir_,
    const bool* anywnd_, const float* dmw_, float* fbd_, float* membrg_, const float* cas_,
    const float* qtl1_, const float* qtl2_, float* memsina_, float* memsinb_, float* dissc0_,
    float* dissc1_, float* genc0_, float* genc1_, float* redc0_, float* redc1_, float& xis,
    float* frcoef_, int it, const float* npla2_, const float* turbv2_, const float* /*mudl2_*/,
    const float* aice2_, const float* hice2_, const float* ursell_, const bool* anybin_,
    const float* reflso_, float* tauwv_, const float* biphas_, float urmstop) {
    auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& c4 = m.swcomm4;
    const auto& o4 = m.ocpcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mdisp = model::Swcomm3::mdisp;
    constexpr int mgenr = model::Swcomm3::mgenr;
    constexpr int mreds = model::Swcomm3::mreds;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> plswel(plswel_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<const float, 3> memnl4(memnl4_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 3> dissc0(dissc0_, {mdc, msc, mdisp});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, mdisp});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, mgenr});
    const fortran::ArrayView<float, 3> genc1(genc1_, {mdc, msc, mgenr});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 1> aice2(aice2_, {mcgrd});
    const fortran::ArrayView<const float, 1> hice2(hice2_, {mcgrd});
    const fortran::ArrayView<const float, 1> ursell(ursell_, {mcgrd});
    const fortran::ArrayView<const bool, 2> anybin(anybin_, {mdc, msc});
    const fortran::ArrayView<const float, 2> reflso(reflso_, {mdc, msc});

    static int ient = 0;
    if (o4.ltrace) {
        strace(m, io, ient, "SOURCE");
    }

    // SWAN's whole-array assignments IMATRA = 0. and the like.
    const auto zero = [](float* a, fortran::Index n) {
        fortran::do_concurrent(0, static_cast<int>(n) - 1, [&](int k) { a[k] = 0.F; });
    };

    if (c2.optg != 5) {
        zero(imatra_, imatra.size());
        zero(imatda_, imatda.size());
    }

    // SWAN zeroes every slot of the coefficients; only those of
    // source_slots can hold anything else.
    const SourceSlots slots = source_slots(c3, c2);
    const fortran::Index bins = fortran::Index{mdc} * msc;
    const auto zero_slots = [&](const fortran::ArrayView<float, 3>& a, unsigned mask) {
        for (int k = 1; k <= static_cast<int>(a.ubound(2)); ++k) {
            if ((mask & slot(k)) != 0U) {
                zero(&a(1, 1, k), bins);
            }
        }
    };
    if constexpr (model::kRecordAdddis) {
        zero_slots(dissc0, slots.dissc0);
        zero_slots(dissc1, slots.dissc1);

        zero_slots(genc0, slots.genc0);
        zero_slots(genc1, slots.genc1);

        zero_slots(redc0, slots.redc0);
        zero_slots(redc1, slots.redc1);
    }

    // The ice concentration and thickness at this point, from the input
    // fields or else from the constants PICE(1) and PICE(2). SWAN's branch
    // for IICE above 6 follows the one for 3 and up, and is left out.
    float aiceloc = 0.F;
    if (c2.varaice) {
        aiceloc = aice2(c3.kcgrd(1));
    } else if (c3.iice >= 3) {
        aiceloc = c3.pice(1);
    }

    const float hiceloc = c2.varhice ? hice2(c3.kcgrd(1)) : c3.pice(2);

    if (c3.ibot >= 1) {
        sbot(m, io, abrbot, dep2_, ecos_, esin_, ac2_, imatda_, kwave_, spcsig_, ubot_, ux2_, uy2_,
             idcmin_, idcmax_, it, iter, swpdir, plbtfr_, isstop, dissc1_, c2.varfr, frcoef_);
    }

    if (c3.imud >= 1) {
        BARRACUDA_HOST_VIA_MODULES(m, smud(full, io, dep2_, imatda_, kwave_, cgo_, dmw_, idcmin_,
                                           idcmax_, isstop, dissc1_, plmud_));
    }

    if (c3.iveg >= 1) {
        BARRACUDA_HOST_VIA_MODULES(m, sveg(full, io, dep2_, imatda_, etot, smebrk, kwave_, kmespc,
                                           plvegt_, idcmin_, idcmax_, isstop, dissc1_, npla2_));
    }

    if (c3.iturbv >= 1) {
        BARRACUDA_HOST_VIA_MODULES(m, sturbv(full, io, turbv2_, dep2_, imatda_, idcmin_, idcmax_,
                                             isstop, kwave_, dissc1_, plturb_));
    }

    if (c3.iice > 2) {
        BARRACUDA_HOST_VIA_MODULES(m, sice(full, io, imatda_, idcmin_, idcmax_, isstop, dissc1_,
                                           plice_, aiceloc, hiceloc, spcsig_, cgo_));
    }

    if (c3.isurf >= 1) {
        float disbk = 0.F;
        ssurf(m, io, etot, hm, qbloc, smebrk, kteta, kmespc, spcsig_, ac2_, imatra_, imatda_,
              idcmin_, idcmax_, plwbrk_, isstop, dissc0_, dissc1_, disbk, iter);
    }

    if (c3.iwind >= 3) {
        // Linear wind input after Cavaleri and Malanotte-Rizzoli (1981).
        if (c3.pwind(31) > 1.E-20F) {
            if (c3.iwind != 8) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, swind0(full, io, idcmin_, idcmax_, isstop, spcsig_, thetaw, anywnd_, ufric,
                              fpm, plwnds_, imatra_, spcdir_, genc0_, kwave_, aiceloc));
            } else {
                if (full_circle_point(c3, swpdir, ix, iy)) {
                    BARRACUDA_HOST_VIA_MODULES(
                        m, swind0_nrl(full, io, spcsig_, thetaw, anywnd_, ufric, fpm, memsina_,
                                      spcdir_, kwave_));
                }
                BARRACUDA_HOST_VIA_MODULES(m, filsin(full, io, memsina_, idcmin_, idcmax_, imatra_,
                                                     anywnd_, plwnds_, isstop, genc0_, aiceloc));
            }
        }
    }

    if (c3.iwind == 1 || c3.iwind == 2) {
        wndpar(m, io, isstop, idwmin, idwmax, idcmin_, idcmax_, dep2_, wind10, genc0_, genc1_,
               thetaw, ac2_, kwave_, imatra_, imatda_, spcsig_, cgo_, alimw_, groww_, etotw,
               plwnds_, plwndd_, spcdir_, iter, aiceloc);
    } else if (c3.iwind == 3) {
        BARRACUDA_HOST_VIA_MODULES(
            m, swind3(full, io, spcsig_, thetaw, kwave_, imatra_, genc0_, idcmin_, idcmax_, ac2_,
                      ufric, fpm, plwnds_, isstop, spcdir_, anywnd_, aiceloc));
    } else if (c3.iwind == 4) {
        BARRACUDA_HOST_VIA_MODULES(
            m, swind4(full, io, idwmin, idwmax, spcsig_, wind10, thetaw, xis, c3.ddir, kwave_,
                      imatra_, genc0_, idcmin_, idcmax_, ac2_, ufric, plwnds_, isstop, iter, ustar_,
                      zelen_, spcdir_, anywnd_, it, tauwv_, aiceloc));
    } else if (c3.iwind == 5) {
        swind5(m, io, spcsig_, thetaw, isstop, ufric, kwave_, imatra_, idcmin_, idcmax_, ac2_,
               anywnd_, plwnds_, spcdir_, genc0_, aiceloc);
    } else if (c3.iwind == 8) {
        if (full_circle_point(c3, swpdir, ix, iy)) {
            BARRACUDA_HOST_VIA_MODULES(
                m, swind_dbyb(full, io, spcsig_, thetaw, kwave_, memsina_, memsinb_, ac2_, ufric,
                              wind10, spcdir_, anywnd_, cgo_, zelen_));
        }
        BARRACUDA_HOST_VIA_MODULES(m, filsin(full, io, memsinb_, idcmin_, idcmax_, imatra_, anywnd_,
                                             plwnds_, isstop, genc0_, aiceloc));
    }

    if (c3.iwcap >= 1) {
        if (c3.iwcap <= 7) {
            swcap(m, io, spcdir_, spcsig_, kwave_, ac2_, idcmin_, idcmax_, isstop, etot, imatda_,
                  imatra_, plwcap_, cgo_, ufric, cas_, dep2_, dissc1_, dissc0_);
        }
        if (c3.iwcap == 8) {
            BARRACUDA_HOST_VIA_MODULES(
                m, swcap8(full, io, spcdir_, spcsig_, kwave_, ac2_, idcmin_, idcmax_, isstop, etot,
                          imatda_, imatra_, plwcap_, cgo_, ufric, dep2_, dissc1_, dissc0_));
        }
    }

    // Swell dissipation, only with the physics of Babanin.
    if (c3.iwcap == 8) {
        if (c3.zieger) {
            BARRACUDA_HOST_VIA_MODULES(
                m, sswell_zieger(full, spcsig, kwave, ac2, cgo, isstop, idcmin, idcmax, mdc, dissc1,
                                 imatda, c4.testfl, c4.iptst, plswel));
        } else if (c3.rogers) {
            BARRACUDA_HOST_VIA_MODULES(
                m, sswell_rogers(full, spcsig, kwave, idcmin, idcmax, isstop, dissc1, etot, imatda,
                                 urmstop, c3.grav, c3.pwind(9), mdc, c4.testfl, c4.iptst, plswel,
                                 cgo, c3.cdsv, c3.feswell));
        } else if (c3.ardhuin) {
            BARRACUDA_HOST_VIA_MODULES(
                m, sswell_ardhuin(full, spcsig, thetaw, kwave, idcmin, idcmax, isstop, dissc1, etot,
                                  imatda, spcdir, ufric, urmstop, c3.grav, c3.pwind(9), c4.testfl,
                                  c4.iptst, plswel, mdc, cgo, c3.cdsv));
        } else {
            msgerr(m, io, 4, " Sswell must be defined! ");
        }
    }

    // Triads, once the spectrum is continuous: without currents at once,
    // with currents from the second iteration.
    if (c3.itriad > 0) {
        if (c3.icur == 0 || iter > 1) {
            if (c3.itriad == 1 || c3.itriad == 11) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, swlta(full, io, ac2_, dep2_, cgo_, spcsig_, imatra_, imatda_, redc0_, redc1_,
                             iddlow, iddtop, isstop, idcmin_, idcmax_, smebrk, pltri_, ursell_,
                             biphas_, qtl2_));
            } else if (c3.itriad == 2 || c3.itriad == 3) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, swftim(full, io, ac2_, spcsig_, imatra_, imatda_, redc0_, redc1_, iddlow,
                              iddtop, isstop, idcmin_, idcmax_, pltri_, ursell_, biphas_, qtl1_,
                              qtl2_));
            } else if (c3.itriad == 5) {
                if (m.m_snl3.tcoll) {
                    swdcta(m, io, ac2_, dep2_, cgo_, spcsig_, imatra_, imatda_, redc0_, redc1_,
                           iddlow, iddtop, isstop, idcmin_, idcmax_, smebrk, pltri_, ursell_,
                           biphas_, qtl1_, qtl2_);
                } else {
                    BARRACUDA_HOST_VIA_MODULES(
                        m, swdncta(full, io, ac2_, dep2_, cgo_, spcsig_, spcdir_, kwave_, imatra_,
                                   imatda_, redc0_, redc1_, iddlow, iddtop, isstop, idcmin_,
                                   idcmax_, etot, smebrk, pltri_, ursell_, biphas_, qtl1_, qtl2_));
                }
            }
        }
    }

    // Quadruplets, while the Ursell number stays below PTRIAD(3).
    if (ursell(c3.kcgrd(1)) < c3.ptriad(3)) {
        float fachfr = 0.F;
        if (c3.iquad >= 1) {
            range4(m, io, wwint_, iddlow, iddtop);
            fachfr = 1.F / math::pow(xis, c3.pwtail(1));
        }

        if (c3.iquad == 1) {
            // Semi-implicit, for the bins of the sweep.
            BARRACUDA_HOST_VIA_MODULES(
                m, swsnl1(full, io, wwint_, wwawg_, wwswg_, idcmin_, idcmax_, ue_, sa1_, sa2_,
                          da1c_, da1p_, da1m_, da2c_, da2p_, da2m_, spcsig_, snlc1, kmespc, fachfr,
                          isstop, dal1, dal2, dal3, sfnl_, dsnl_, dep2_, ac2_, imatda_, imatra_,
                          plnl4s_, plnl4d_, iddlow, iddtop, redc0_, redc1_));
        } else if (c3.iquad == 2) {
            // Fully explicit, for the bins of the sweep.
            swsnl2(m, io, iddlow, iddtop, wwint_, wwawg_, ue_, sa1_, isstop, sa2_, spcsig_, snlc1,
                   dal1, dal2, dal3, sfnl_, dep2_, ac2_, kmespc, redc0_, redc1_, imatda_, imatra_,
                   fachfr, plnl4s_, idcmin_, idcmax_);
        } else if (c3.iquad == 3) {
            // Fully explicit for the full circle: in every sweep of the
            // first iteration, for stability, and once per iteration after.
            // SWAN calls SWSNL3 from two branches of one IF; one condition
            // here does the same.
            if (iter == 1 || (iter > 1 && full_circle_point(c3, swpdir, ix, iy))) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, swsnl3(full, io, wwint_, wwawg_, ue_, sa1_, sa2_, spcsig_, snlc1, dal1, dal2,
                              dal3, sfnl_, dep2_, ac2_, kmespc, memnl4_, fachfr));
            }
            BARRACUDA_HOST_VIA_MODULES(m, filnl3(full, io, idcmin_, idcmax_, imatra_, imatda_, ac2_,
                                                 memnl4_, plnl4s_, isstop, redc0_, redc1_));
        } else if (c3.iquad == 4) {
            // Multiple DIA after Hashimoto (1999).
            if (iter == 1 || (iter > 1 && full_circle_point(c3, swpdir, ix, iy))) {
                for (int idia = 1; idia <= m.m_snl4.mdia; ++idia) {
#ifdef __CUDA_ARCH__
                    // A device shortcut, in every device image, as no device
                    // can run FAC4WW, which allocates the module array AF11
                    // again: PQUAD(1) this lambda, and FAC4WW's results for
                    // it, which the CUDA backend computes on the host once
                    // per SWCOMP. So a device writes none of FAC4WW's lines
                    // of TRACE and TEST, which the CUDA backend refuses with
                    // MDIA.
                    load_dia_set(m, idia, xis, snlc1, dal1, dal2, dal3, wwint_, wwawg_, wwswg_);
#else
                    c3.pquad(1) = m.m_snl4.lambda(idia);
                    BARRACUDA_HOST_ONLY(m, fac4ww(full, io, xis, snlc1, dal1, dal2, dal3, spcsig_,
                                                  wwint_, wwawg_, wwswg_));
#endif
                    fachfr = 1.F / math::pow(xis, c3.pwtail(1));
                    range4(m, io, wwint_, iddlow, iddtop);
                    BARRACUDA_HOST_VIA_MODULES(
                        m, swsnl4(full, io, wwint_, wwawg_, spcsig_, snlc1, dal1, dal2, dal3, dep2_,
                                  ac2_, kmespc, memnl4_, fachfr, idia, iter));
                }
            }
            // The matrix is filled in every sweep, although the
            // quadruplets are computed only once per iteration.
            BARRACUDA_HOST_VIA_MODULES(m, filnl3(full, io, idcmin_, idcmax_, imatra_, imatda_, ac2_,
                                                 memnl4_, plnl4s_, isstop, redc0_, redc1_));
        } else if (c3.iquad == 8) {
            // As IQUAD=3, with the interactions in neighbouring bins
            // interpolated piecewise constant.
            if (iter == 1 || (iter > 1 && full_circle_point(c3, swpdir, ix, iy))) {
                BARRACUDA_HOST_VIA_MODULES(
                    m, swsnl8(full, io, wwint_, ue_, sa1_, sa2_, spcsig_, snlc1, dal1, dal2, dal3,
                              sfnl_, dep2_, ac2_, kmespc, memnl4_, fachfr));
            }
            BARRACUDA_HOST_VIA_MODULES(m, filnl3(full, io, idcmin_, idcmax_, imatra_, imatda_, ac2_,
                                                 memnl4_, plnl4s_, isstop, redc0_, redc1_));
        } else if (c3.iquad == 51 || c3.iquad == 52 || c3.iquad == 53) {
            // The XNL interface of G. van Vledder, once per iteration.
            // SWINTFXNL sets IQERR. SWAN leaves it undefined otherwise; the
            // port starts it at zero.
            int iqerr = 0;
            if (iter >= 1 &&
                (swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1 && !c3.oned) ||
                 (swpdir == 4 && ix == c3.mxc && iy == 1 && !c3.oned))) {
                if (o4.itest >= 30) {
                    io.write(o4.printf, "(A,4I6,F12.2)")
                        << "SOURCE XNL: iter, swpdir, kcgrd(1), iquad, depth:" << iter << swpdir
                        << c3.kcgrd(1) << c3.iquad << dep2(c3.kcgrd(1));
                }
                BARRACUDA_HOST_VIA_MODULES(
                    m, swintfxnl(full, io, ac2_, spcsig_, spcdir_, mdc, msc, mcgrd, dep2_, c3.iquad,
                                 memnl4_, c3.kcgrd.data(), c3.icmax, iqerr));
            }

            if (o4.itest >= 30) {
                io.write(o4.prtest, "*") << "+SOURCE: IX, IY, SWPDIR: " << ix << iy << swpdir;
            }
            if (c4.testfl && o4.itest >= 100) {
                for (int is = 1; is <= msc; ++is) {
                    for (int id = 1; id <= mdc; ++id) {
                        io.write(o4.printf, "(' SOURCE: IS ID MEMNL(): ',2I6,E12.4)")
                            << is << id << memnl4(id, is, c3.kcgrd(1));
                    }
                }
            }

            BARRACUDA_HOST_VIA_MODULES(m, filnl3(full, io, idcmin_, idcmax_, imatra_, imatda_, ac2_,
                                                 memnl4_, plnl4s_, isstop, redc0_, redc1_));

            if (o4.itest >= 30) {
                io.write(o4.prtest, "*") << "+SOURCE: ITER, IQUAD, SWPDIR, IQERR: " << iter
                                         << c3.iquad << swpdir << iqerr;
            }
        }
    }

    // Bragg scattering. IBRAG=4, the implicit integration of Ardhuin and
    // Herbers (2002), adds nothing yet.
    if (c3.ibrag == 1) {
        BARRACUDA_HOST_VIA_MODULES(
            m, swbragg1(full, io, imatra_, ac2_, dep2_, kwave_, cgo_, spcsig_, idcmin_, idcmax_,
                        isstop, ecos_, esin_, plbrag_, redc0_));
    } else if (c3.ibrag == 2) {
        BARRACUDA_HOST_VIA_MODULES(m, swfb(full, io, fbd_, dep2_, kwave_, ecos_, esin_));
        BARRACUDA_HOST_VIA_MODULES(
            m, swbragg2(full, io, imatra_, ac2_, dep2_, kwave_, cgo_, fbd_, spcsig_, idcmin_,
                        idcmax_, isstop, ecos_, esin_, plbrag_, redc0_));
    } else if (c3.ibrag == 3) {
        if (full_circle_point(c3, swpdir, ix, iy)) {
            BARRACUDA_HOST_VIA_MODULES(m, swfb(full, io, fbd_, dep2_, kwave_, ecos_, esin_));
            BARRACUDA_HOST_VIA_MODULES(m, swbragg3(full, io, membrg_, ac2_, dep2_, kwave_, cgo_,
                                                   fbd_, spcsig_, ecos_, esin_));
        }
        BARRACUDA_HOST_VIA_MODULES(
            m, filbrg(full, io, imatra_, idcmin_, idcmax_, isstop, membrg_, plbrag_, redc0_));
    }

    // The reflection source of obstacles.
    if (c3.numobs != 0) {
        fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
            if (anybin(id, is)) {
                imatra(id, is) = imatra(id, is) + reflso(id, is);
            }
        });
    }
}

}  // namespace barracuda::swan
