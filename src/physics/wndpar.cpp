// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/wndpar.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "physics/windp2.hpp"

namespace barracuda::swan {

BARRACUDA_HD void wndpar(model::Sweep& m, fortran::Io& io, int isstop, int idwmin, int idwmax,
                         const int* idcmin_, const int* idcmax_, const float* dep2_, float wind10,
                         float* genc0_, float* genc1_, float thetaw, const float* ac2_,
                         const float* kwave_, float* imatra_, float* imatda_, const float* spcsig_,
                         const float* cgo_, float* alimw_, bool* groww_, float& etotw,
                         float* plwnds_, float* plwndd_, const float* spcdir_, int iter,
                         float aiceloc) {
    const auto& c = m.swcomm3;
    const int mdc = c.mdc;
    const int msc = c.msc;
    const int mcgrd = c.mcgrd;
    const int nptst = m.swcomm4.nptst;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mgenr = model::Swcomm3::mgenr;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, mgenr});
    const fortran::ArrayView<float, 3> genc1(genc1_, {mdc, msc, mgenr});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<float, 2> alimw(alimw_, {mdc, msc});
    const fortran::ArrayView<bool, 2> groww(groww_, {mdc, msc});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, nptst});
    const fortran::ArrayView<float, 3> plwndd(plwndd_, {mdc, msc, nptst});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const int k1 = c.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "WNDPAR");
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        groww(id, is) = false;
        alimw(id, is) = 0.F;
    });

    const float twopi = 2.F * c.pi;
    // swancom3.f:369: minss, 50. the source.
    const float dnd = fortran::minss((c.grav * dep2(k1)) / fortran::powi<2>(wind10), 50.F);
    const float sigpk = ((twopi * 0.13F) * c.grav) / wind10;
    const float sigpkd = sigpk / math::tanh(0.833F * math::pow(dnd, 0.375F));
    const float fpm = sigpkd;
    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    const float factor_on_sin = 1.F - aiceloc * (1.F - c.icewind);

    // SWAN leaves ALPM (and EDML) undefined for IWIND other than 1 and 2.
    float alpm = 0.F;
    float edml = 0.F;
    if (c.iwind == 1) {
        alpm = 0.0081F;
    } else if (c.iwind == 2) {
        windp2(m, io, idwmin, idwmax, sigpkd, fpm, etotw, ac2_, spcsig_, wind10);
        // swancom3.f:396 and 397: minss, PWIND(10) the source, then maxss, 1.E-25
        // the source.
        edml = fortran::minss((fortran::powi<2>(c.grav) * etotw) / fortran::powi<4>(wind10),
                              c.pwind(10));
        edml = fortran::maxss(edml, 1.E-25F);
        const float arg1 = std::abs(c.pwind(6));
        // swancom3.f:400: maxss, 0.0081 the source.
        alpm = fortran::maxss(c.pwind(5) * math::pow(1.F / edml, arg1), 0.0081F);
    }
    const float alpmd = 0.0081F + (0.013F - 0.0081F) * math::exp(-dnd);
    // swancom3.f:408: maxss, ALPM the source, then minss, 0.155 the source.
    alpm = fortran::minss(fortran::maxss(alpmd, alpm), 0.155F);

    fortran::do_concurrent(1, isstop, [&](int is) {
        const float temp1 = alpm / ((2.F * fortran::powi<3>(kwave(is, 1))) * cgo(is, 1));
        // swancom3.f:417: minss, 2. the source.
        const float arg2 = fortran::minss(sigpkd / spcsig(is), 2.F);
        const float temp2 = math::exp((-5.F / 4.F) * fortran::powi<4>(arg2));
        const float alim1d = (temp1 * temp2) / spcsig(is);
        for (int iddum = idwmin; iddum <= idwmax; ++iddum) {
            const int id = ((iddum - 1 + mdc) % mdc) + 1;
            const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
            float dirdis = 0.F;
            if (iter == 1 && c.igen == 3) {
                // swancom3.f:430: maxss, COSDIF the source.
                dirdis = 0.434917F * math::pow(fortran::maxss(0.F, cosdif), 0.6F);
            } else {
                dirdis = (2.F / c.pi) * fortran::powi<2>(cosdif);
            }
            alimw(id, is) = alim1d * dirdis;
            const float ac2cen = ac2(id, is, k1);
            groww(id, is) = ac2cen <= alimw(id, is);
        }
        if (testfl && itest >= 10) {
            io.write(m.ocpcomm4.printf, "(' WNDPAR: IS SPCSIG KWAVE CGO :',I3,3E12.4)")
                << is << spcsig(is) << kwave(is, 1) << cgo(is, 1);
            io.write(m.ocpcomm4.printf, "(' WNDPAR: TEMP1 TEMP2 ARG2    :',3X,3E12.4)")
                << temp1 << temp2 << arg2;
        }
    });

    const float facta =
        (((c.pwind(1) * c.pi) * fortran::powi<2>(c.pwind(9))) * fortran::powi<2>(c.pwind(11))) /
        fortran::powi<2>(c.grav);
    // ADUM and BDUM only feed the debug output; SWAN leaves them undefined
    // until a bin sets them.
    float adum = 0.F;
    float bdum = 0.F;
    for (int is = 1; is <= isstop; ++is) {
        const float sigma = spcsig(is);
        const float sigtpi = sigma * twopi;
        const float cinv = kwave(is, 1) / sigma;
        const float factb = ((c.pwind(2) * c.pwind(9)) * sigma) / twopi;
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = ((iddum - 1 + mdc) % mdc) + 1;
            const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
            const float ac2cen = ac2(id, is, k1);
            float swind_exp = 0.F;
            float swind_imp = 0.F;
            if (groww(id, is)) {
                if (sigma >= (0.7F * sigpkd)) {
                    adum = facta * fortran::powi<4>(wind10 * cosdif);
                    // swancom3.f:477: maxss, 0. the source.
                    adum = fortran::maxss(adum / sigtpi, 0.F);
                } else {
                    adum = 0.F;
                }
                // swancom3.f:484: maxss, 0. the source.
                bdum = fortran::maxss(((wind10 * cinv) * cosdif - c.pwind(3)), 0.F);
                bdum = (factb * bdum) * 5.F;
                swind_exp = adum + bdum * ac2cen;
            } else if (!groww(id, is) && ac2cen > 0.F) {
                float tauinv = 0.F;
                if (cosdif < 0.F) {
                    tauinv = 0.F;
                } else {
                    tauinv = ((fortran::powi<2>(sigma) * wind10) * std::abs(cosdif)) /
                             ((c.pwind(4) * c.grav) * fortran::powi<2>(twopi));
                }
                swind_exp = tauinv * alimw(id, is);
                swind_imp = tauinv;
                adum = alimw(id, is);
                bdum = tauinv;
            }
            if (aiceloc > 0.F) {
                swind_exp = swind_exp * factor_on_sin;
                swind_imp = swind_imp * factor_on_sin;
            }
            imatra(id, is) = imatra(id, is) + swind_exp;
            imatda(id, is) = imatda(id, is) + swind_imp;
            if (testfl) {
                plwnds(id, is, m.swcomm4.iptst) = swind_exp;
            }
            if (testfl) {
                plwndd(id, is, m.swcomm4.iptst) = -swind_imp;
            }
            if constexpr (model::kRecordAdddis) {
                genc0(id, is, 1) = genc0(id, is, 1) + swind_exp;
                genc1(id, is, 1) = genc1(id, is, 1) - swind_imp;
            }
            if (testfl && itest >= 110) {
                io.write(m.ocpcomm4.printf,
                         "(' WNDPAR: IS ID GROWW ADUM BDUM     :',2I3,2X,L1,2X,2E12.4)")
                    << is << id << groww(id, is) << adum << bdum;
            }
        }
    }

    if (testfl && itest >= 60) {
        io.write(m.ocpcomm4.printf, "*");
        io.write(m.ocpcomm4.printf, "(' WNDPAR : IDWMIN IDWMAX     :',2I5)") << idwmin << idwmax;
        io.write(m.ocpcomm4.printf, "(' WNDPAR : Tw U10 Spk Spk,d   :',4E12.4)")
            << thetaw << wind10 << sigpk << sigpkd;
        io.write(m.ocpcomm4.printf, "(' WNDPAR: ETOW EDML ALPM ALPMD:',4E12.4)")
            << etotw << edml << alpm << alpmd;
    }
}

}  // namespace barracuda::swan
