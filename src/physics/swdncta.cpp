// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swdncta.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// kh tanh(kh) for a = kh, as SANDN writes it out twice: kh itself above 6
// (the integer literal converts to REAL), else the continued fraction of
// tanh in a = kh**2.
BARRACUDA_HD float kh_of(float a) {
    if (a > 6.F) {
        return a;
    }
    a = a * a;
    return a / (1.F + (a / (3.F + (a / (5.F + (a / (7.F + (a / (9.F + (a / 11.F))))))))));
}

// SANDN, a function internal to SWDNCTA: the ratio of the noncollinear to the
// collinear coupling coefficient for the direction cosine cosnm. It reads
// SIG1, SIG2, K2, K3, DEP and GRAV from its host. SWDNCTA also contains a
// function SAND that nothing calls; it is not ported.
BARRACUDA_HD float sandn(float sig1, float sig2, float k2, float k3, float dep, float grav,
                         float cosnm) {
    const float rootdg = math::sqrt(dep / grav);
    const float sm = sig2 - sig1;
    const float sn = sig2;
    const float km = k3 * fortran::sign(1.F, sm);
    const float kn = k2;
    const float kdm = km * dep;
    const float kdn = kn * dep;
    const float dm = rootdg * sm;
    const float dn = rootdg * sn;
    const float dm2 = dm * dm;
    const float dn2 = dn * dn;
    const float dd = dn - dm;
    const float fac1 = kdn * kdm;
    const float facc = fac1 * cosnm;
    const float faca = (kn * kn) + (km * km);
    const float facb = (2.F * kn) * km;
    const float knm1 = math::sqrt(faca - facb);
    const float knmc = math::sqrt(faca - (facb * cosnm));
    const float kh1 = kh_of(knm1 * dep);
    const float khc = kh_of(knmc * dep);
    const float a = dd * dd;
    if (a != kh1 && a != khc) {
        const float b = dm2 * dn2;
        const float c = ((dm * dn) * (dm2 + dn2)) - b;
        const float d = 2.F * a;
        const float e =
            (dd * ((dm * ((kdn * kdn) - (dn2 * dn2))) - (dn * ((kdm * kdm) - (dm2 * dm2))))) +
            (b * d);
        const float gh1 = (e + (d * fac1)) / (a - kh1);
        const float ghc = (e + (d * facc)) / (a - khc);
        return ((ghc - facc) + c) / ((gh1 - fac1) + c);
    }
    return 0.F;
}

// SWDNCTA for the module type M: model::Sweep in the sweep on both backends,
// and model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swdncta_body(M& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                               const float* cgo_, const float* spcsig_, const float* spcdir_,
                               const float* kwave_, float* imatra_, float* imatda_, float* redc0_,
                               float* redc1_, int iddlow, int iddtop, int isstop,
                               const int* idcmin_, const int* idcmax_, float etot, float sigm,
                               float* pltri_, const float* ursell_, const float* biphas_,
                               const float* qtl1_, const float* qtl2_) {
    const auto& c3 = m.swcomm3;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mreds = model::Swcomm3::mreds;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int msc4d = m.m_snl3.msc4d;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 1> biphas(biphas_, {mcgrd});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 3> pltri(pltri_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> qtl1(qtl1_, {msc4d, 2});
    const fortran::ArrayView<const float, 2> qtl2(qtl2_, {msc4d, 2});
    const fortran::ArrayView<float, 3> redc0(redc0_, {mdc, msc, mreds});
    const fortran::ArrayView<float, 3> redc1(redc1_, {mdc, msc, mreds});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ursell(ursell_, {mcgrd});
    const int kcgrd1 = c3.kcgrd(1);
    const float ddir = c3.ddir;
    const float frintf = c3.frintf;
    const float grav = c3.grav;
    const float pi2 = c3.pi2;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWDNCTA");
    }

    const float dep = dep2(kcgrd1);
    const float biph = biphas(kcgrd1);
    const float p = c3.ptriad(2);
    const float etrsh = 1.E-4F * etot;

    fortran::Automatic<float, 2> san({mdc, msc});
    fortran::Automatic<float, 2> sap({mdc, msc});

    fortran::Automatic<float, 2> e({mdc, msc});
    fortran::do_concurrent(1, msc, 1, mdc,
                           [&](int is, int id) { e(id, is) = ac2(id, is, kcgrd1) * spcsig(is); });

    if (!(ursell(kcgrd1) < c3.ptriad(5))) {
        const float sinbph = math::sin(-biph);
        const float km = sigm / math::sqrt(grav * dep);
        // SWAN's FT and FT2 serve BETA here and SANDN's ratio below.
        const float beta = [&] {
            const float ft = dep * sigm;
            const float ft2 = ft * ft;
            return ((c3.ptriad(1) / ft2) * sinbph) * math::pow(km, 2.F - p);
        }();

        // IDDLOW to IDDTOP span at most MDC directions, so each pair of a
        // direction ID1 and a frequency IS1 adds to SAN(ID1,IS1) and
        // SAP(ID1,IS1) alone, in SWAN's order. SWAN's J counts the pairs of
        // IS1 and IS2 from 1 at each direction.
        fortran::do_concurrent(1, msc, iddlow, iddtop, [&](int is1, int iddum) {
            const int id1 = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            int j = (is1 - 1) * msc;
            const float sig1 = spcsig(is1);
            const float k1 = kwave(is1, 1);
            const float e1 = e(id1, is1);
            const float th1 = spcdir(id1, 1);
            const float ecos1 = spcdir(id1, 2);
            const float esin1 = spcdir(id1, 3);
            for (int is2 = 1; is2 <= msc; ++is2) {
                j = j + 1;
                for (int id2 = 1; id2 <= mdc; ++id2) {
                    const float sig2 = spcsig(is2);
                    const float k2 = kwave(is2, 1);
                    const float e2 = e(id2, is2);
                    const float th2 = spcdir(id2, 1);
                    const float ecos2 = spcdir(id2, 2);
                    const float esin2 = spcdir(id2, 3);
                    const float sig3 = std::abs(sig2 - sig1);
                    if (!(sig3 > spcsig(1))) {
                        continue;
                    }
                    const float sin12 = (esin1 * ecos2) - (ecos1 * esin2);
                    const float cos12 = (ecos1 * ecos2) + (esin1 * esin2);
                    const float k12 =
                        math::sqrt(((k1 * k1) + (k2 * k2)) - (((2.F * k1) * k2) * cos12));
                    float th3 = 0.F;
                    if (sig2 > sig1) {
                        th3 = th2 - math::asin((k1 / k12) * sin12);
                    } else {
                        th3 = th1 - math::asin(-((k2 / k12) * sin12));
                    }
                    const float wis = qtl1(j, 1);
                    const int is3 = static_cast<int>(qtl1(j, 2));
                    bool outsid = false;
                    // SWAN leaves ID3 and WID unset when OUTSID; neither is read then.
                    int id3 = 0;
                    int id3p = 0;
                    float wid = 0.F;
                    if (c3.fulcir) {
                        const float idp = (th3 - spcdir(1, 1)) / ddir;
                        const int i3 = static_cast<int>(std::floor(idp));
                        wid = idp - static_cast<float>(i3);
                        id3 = fortran::mod(i3 + mdc, mdc) + 1;
                        id3p = fortran::mod(i3 + 1 + mdc, mdc) + 1;
                    } else {
                        th3 = fortran::mod(th3 + pi2, pi2);
                        if (spcdir(1, 1) < 0.F && th3 > spcdir(mdc, 1)) {
                            th3 = th3 - pi2;
                        }
                        const float idp = (th3 - spcdir(1, 1)) / ddir;
                        if (idp < 0.F || idp > static_cast<float>(mdc - 1)) {
                            outsid = true;
                        } else if (!(idp != static_cast<float>(mdc - 1))) {
                            id3 = mdc - 1;
                            wid = 1.F;
                        } else {
                            id3 = static_cast<int>(idp);
                            wid = idp - static_cast<float>(id3);
                            id3 = id3 + 1;
                        }
                        id3p = id3 + 1;
                    }
                    const float k3 = ((1.F - wis) * kwave(is3, 1)) + (wis * kwave(is3 + 1, 1));
                    float e3 = 0.F;
                    if (outsid) {
                        e3 = -1.F;
                    } else {
                        e3 = (((((1.F - wis) * (1.F - wid)) * e(id3, is3)) +
                               (((1.F - wis) * wid) * e(id3p, is3))) +
                              ((wis * (1.F - wid)) * e(id3, is3 + 1))) +
                             ((wis * wid) * e(id3p, is3 + 1));
                    }
                    if ((((e3 * frintf) * sig3) * ddir) > etrsh) {
                        float cos23 = (k2 - (k1 * cos12)) / k12;
                        if (!(sig2 > sig1)) {
                            cos23 = -cos23;
                        }
                        float ft = 0.F;
                        if (cos23 != 1.F) {
                            ft = sandn(sig1, sig2, k2, k3, dep, grav, cos23);
                        } else {
                            ft = 1.F;
                        }
                        const float ft2 = ft * ft;
                        const float stri1 = ((qtl2(j, 1) * ft2) * e3) * e1;
                        const float stri2 = ((qtl2(j, 2) * ft2) * e3) * e2;
                        const float ds2dd = (frintf * sig2) * ddir;
                        san(id1, is1) = san(id1, is1) + (stri1 * ds2dd);
                        sap(id1, is1) = sap(id1, is1) + (stri2 * ds2dd);
                    }
                }
            }
        });

        fortran::do_concurrent(1, isstop, [&](int is) {
            const float cg = cgo(is, 1);
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                float stri = (beta * cg) * (sap(id, is) - san(id, is));
                if (m.swcomm4.testfl) {
                    pltri(id, is, m.swcomm4.iptst) = stri;
                }
                stri = (beta * cg) * sap(id, is);
                imatra(id, is) = imatra(id, is) + stri;
                if constexpr (model::kRecordAdddis) {
                    redc0(id, is, 2) = redc0(id, is, 2) + stri;
                }
                // swancom4.f:4799: maxss, 1.E-18 the source.
                stri = ((beta * cg) * san(id, is)) / fortran::maxss(ac2(id, is, kcgrd1), 1.E-18F);
                imatda(id, is) = imatda(id, is) + stri;
                if constexpr (model::kRecordAdddis) {
                    redc1(id, is, 2) = redc1(id, is, 2) - stri;
                }
            }
        });
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swdncta(model::Sweep& m, fortran::Io& io, const float* ac2_, const float* dep2_,
                          const float* cgo_, const float* spcsig_, const float* spcdir_,
                          const float* kwave_, float* imatra_, float* imatda_, float* redc0_,
                          float* redc1_, int iddlow, int iddtop, int isstop, const int* idcmin_,
                          const int* idcmax_, float etot, float sigm, float* pltri_,
                          const float* ursell_, const float* biphas_, const float* qtl1_,
                          const float* qtl2_) {
    swdncta_body(m, io, ac2_, dep2_, cgo_, spcsig_, spcdir_, kwave_, imatra_, imatda_, redc0_,
                 redc1_, iddlow, iddtop, isstop, idcmin_, idcmax_, etot, sigm, pltri_, ursell_,
                 biphas_, qtl1_, qtl2_);
}
#endif

void swdncta(model::Modules& m, fortran::Io& io, const float* ac2_, const float* dep2_,
             const float* cgo_, const float* spcsig_, const float* spcdir_, const float* kwave_,
             float* imatra_, float* imatda_, float* redc0_, float* redc1_, int iddlow, int iddtop,
             int isstop, const int* idcmin_, const int* idcmax_, float etot, float sigm,
             float* pltri_, const float* ursell_, const float* biphas_, const float* qtl1_,
             const float* qtl2_) {
    swdncta_body(m, io, ac2_, dep2_, cgo_, spcsig_, spcdir_, kwave_, imatra_, imatda_, redc0_,
                 redc1_, iddlow, iddtop, isstop, idcmin_, idcmax_, etot, sigm, pltri_, ursell_,
                 biphas_, qtl1_, qtl2_);
}

}  // namespace barracuda::swan
