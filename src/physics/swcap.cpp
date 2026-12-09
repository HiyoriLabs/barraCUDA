// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.ftn.

#include "physics/swcap.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/frabre.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swcap(model::Sweep& m, fortran::Io& io, const float* /*spcdir_*/,
                        const float* spcsig_, const float* kwave_, const float* ac2_,
                        const int* idcmin_, const int* idcmax_, int isstop, float etot,
                        float* imatda_, float* imatra_, float* plwcap_, const float* cgo_,
                        float ufric, const float* cas_, const float* /*dep2_*/, float* dissc1_,
                        float* dissc0_) {
    const auto& c = m.swcomm3;
    const auto& w = m.m_wcap;
    const int mdc = c.mdc;
    const int msc = c.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mdisp = model::Swcomm3::mdisp;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c.mcgrd});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> plwcap(plwcap_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 3> cas(cas_, {mdc, msc, micmax});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, mdisp});
    const fortran::ArrayView<float, 3> dissc0(dissc0_, {mdc, msc, mdisp});
    const int iwcap = c.iwcap;
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int iptst = m.swcomm4.iptst;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCAP");
    }

    if (etot <= 0.F) {
        return;
    }
    if (w.etot2 <= 0.F) {
        return;
    }
    if (w.etot4 <= 0.F) {
        return;
    }
    if (w.actot <= 0.F) {
        return;
    }
    if (w.edrktot <= 0.F) {
        return;
    }

    fortran::Automatic<float, 1> wcimpl({msc}, 0.F);
    fortran::Automatic<float, 2> wccur({mdc, msc}, 0.F);
    // SWAN leaves the rest undefined where it does not set them; only WCAP is
    // then read, for the IWCAP values SWCAP does not define.
    fortran::Automatic<float, 1> c_k({msc});
    fortran::Automatic<float, 1> c_lh({msc});
    fortran::Automatic<float, 1> wcap({msc});
    fortran::Automatic<float, 1> ef({msc});
    float hrms = 0.F;
    float hm = 0.F;
    float qb_wc = 0.F;
    float c_bj = 0.F;

    if (iwcap == 1 || iwcap == 2 || iwcap == 5) {
        const float stp_ov = w.km_wam * math::sqrt(etot);
        const float stp_pm = math::sqrt(c.pwcap(2));
        const float n1 = c.pwcap(11);
        const float n2 = 2.F * c.pwcap(9);
        fortran::do_concurrent(1, msc, [&](int is) {
            c_k(is) = (c.pwcap(1) * ((1.F - c.pwcap(10)) +
                                     c.pwcap(10) * math::pow(kwave(is, 1) / w.km_wam, n1))) *
                      math::pow(stp_ov / stp_pm, n2);
        });
    }

    if (iwcap == 4 || iwcap == 5) {
        hrms = math::sqrt(8.F * etot);
        hm = c.pwcap(6) / w.km01;
        frabre(m, io, hm, etot, qb_wc, 1.F);
        if (hrms >= hm) {
            c_bj = c.pwcap(7) / c.pi;
        } else if (hrms > 0.F) {
            c_bj = ((c.pwcap(7) * (hm * hm)) * qb_wc) / (c.pi * (hrms * hrms));
        } else {
            c_bj = 0.F;
        }
    }

    if (iwcap == 3) {
        // SWAN also computes SIG0 = SQRT(ETOT2/ETOT), unused since the
        // expressions were rewritten to prevent underflow.
        const float a = -(((1.F / 8.F) * (c.grav * c.grav)) / w.etot4);
        fortran::do_concurrent(1, isstop, [&](int is) {
            const float sigma = spcsig(is);
            c_lh(is) =
                (((c.pwcap(5) * math::exp(a)) * math::sqrt(w.etot2)) * (sigma * sigma)) / c.grav;
        });
    }

    if (iwcap == 7) {
        // Alves and Banner (2003), falling back to Komen et al. (1984) with
        // their parameters except a slightly larger Cds.
        constexpr float pwcap1 = 3.00E-5F;
        constexpr float pwcap2 = 3.02E-3F;
        constexpr float pwcap9 = 2.F;
        constexpr float pwcap10 = 0.F;
        constexpr float pwcap11 = 1.F;
        const float stp_ov = w.km_wam * math::sqrt(etot);
        const float stp_pm = math::sqrt(pwcap2);
        const float n1 = pwcap11;
        const float n2 = 2.F * pwcap9;
        fortran::do_concurrent(1, msc, [&](int is) {
            c_k(is) =
                (pwcap1 * ((1.F - pwcap10) + pwcap10 * math::pow(kwave(is, 1) / w.km_wam, n1))) *
                math::pow(stp_ov / stp_pm, n2);
        });

        // The frequencies at once, each summing EF(IS) over the directions in
        // order.
        const float brkd = c.pwcap(12);
        fortran::do_concurrent(1, isstop, [&](int is) {
            const float sigma = spcsig(is);
            const float k = kwave(is, 1);
            ef(is) = 0.F;
            for (int id = 1; id <= mdc; ++id) {
                ef(is) = ef(is) + ((ac2(id, is, k1) * sigma) * c.pi2) * c.ddir;
            }
            // The saturation spectrum, the weight of breaking, and the
            // exponent of the relative saturation.
            const float b = (((1.F / c.pi2) * cgo(is, 1)) * fortran::powi<3>(k)) * ef(is);
            const float fbr = 0.5F * (1.F + math::tanh(10.F * (math::sqrt(b / brkd) - 1.F)));
            const float p = 3.F + math::tanh(25.76F * (((ufric * k) / sigma) - 0.1F));
            const float fac1 = math::pow(b / brkd, p / 2.F);
            const float fac2 = math::sqrt(c.grav * k);
            wcap(is) =
                ((((fbr * c.pwcap(1)) * fac1) * math::pow(fac2 / sigma, (p / 2.F) - 1.F)) * fac2) +
                ((((1.F - fbr) * c_k(is)) * w.sigm_10) * (k / w.km_wam));

            if (c.icur == 1 && c.iwccur == 1) {
                for (int id = 1; id <= mdc; ++id) {
                    // swancom2.f:2598: maxss, 0. the source.
                    wccur(id, is) = fortran::maxss(cas(id, is, 1) / sigma, 0.F);
                }
                for (int id = 1; id <= mdc; ++id) {
                    wccur(id, is) = (c.pwcap(14) * fac1) * wccur(id, is);
                }
            }
        });
    }

    if (iwcap < 7) {
        for (int is = 1; is <= isstop; ++is) {
            if (iwcap == 1 || iwcap == 2 || (iwcap == 5 && c_bj <= c_k(is))) {
                wcap(is) = (c_k(is) * w.sigm_10) * (kwave(is, 1) / w.km_wam);
            } else if (iwcap == 3) {
                wcap(is) = c_lh(is);
            } else if (iwcap == 4 || (iwcap == 5 && c_bj >= c_k(is))) {
                if (iwcap == 4) {
                    wcap(is) = (c_bj * w.sigm01) * (kwave(is, 1) / w.km01);
                }
                if (iwcap == 5) {
                    wcap(is) = (c_bj * w.sigm_10) * (kwave(is, 1) / w.km_wam);
                }
                // Added to both sides of the equation, against the strong
                // nonlinearity of the fraction of breaking waves.
                if (hrms < hm) {
                    wcimpl(is) = wcap(is) * ((1.F - qb_wc) / (((hrms * hrms) / (hm * hm)) - qb_wc));
                    wcap(is) = wcap(is) + wcimpl(is);
                }
            } else {
                msgerr(m, io, 2, "Whitecapping is inactive");
                io.write(m.ocpcomm4.printf, "*") << "Occurs in gridpoint: " << c.kcgrd(1);
            }
        }
    }

    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            imatda(id, is) = imatda(id, is) + wcap(is);
            if constexpr (model::kRecordAdddis) {
                dissc1(id, is, 1) = dissc1(id, is, 1) + wcap(is);
            }
            if (testfl) {
                plwcap(id, is, iptst) = -1.F * (wcap(is) - wcimpl(is));
            }
        }
    });

    if (iwcap == 4 || iwcap == 5) {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                imatra(id, is) = imatra(id, is) + wcimpl(is) * ac2(id, is, k1);
                if constexpr (model::kRecordAdddis) {
                    dissc0(id, is, 1) = dissc0(id, is, 1) + wcimpl(is) * ac2(id, is, k1);
                }
            }
        });
    }

    // Extra dissipation on an opposing current.
    if (iwcap == 7 && c.iwccur == 1) {
        fortran::do_concurrent(1, isstop, [&](int is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                imatda(id, is) = imatda(id, is) + wccur(id, is);
                if constexpr (model::kRecordAdddis) {
                    dissc1(id, is, 1) = dissc1(id, is, 1) + wccur(id, is);
                }
                if (testfl) {
                    plwcap(id, is, iptst) = plwcap(id, is, iptst) - wccur(id, is);
                }
            }
        });
    }
}

}  // namespace barracuda::swan
