// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/swind4.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWIND4 for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swind4_body(M& m, fortran::Io& io, int idwmin, int idwmax, const float* spcsig_,
                              float wind10, float thetaw, float xis, float dd, const float* kwave_,
                              float* imatra_, float* genc0_, const int* idcmin_, const int* idcmax_,
                              const float* ac2_, float& ufric, float* plwnds_, int isstop, int iter,
                              float* ustar_, float* zelen_, const float* spcdir_,
                              const bool* anywnd_, int it, float* tauwv_, float aiceloc) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, model::Swcomm3::mgenr});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<float, 1> ustar(ustar_, {c3.mcgrd});
    const fortran::ArrayView<float, 1> zelen(zelen_, {c3.mcgrd});
    const fortran::ArrayView<float, 1> tauwv(tauwv_, {c3.mcgrd});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND4");
    }

    const float grav = c3.grav;
    const float pi = c3.pi;
    const int kcgrd = c3.kcgrd(1);
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    const float alpha = c3.pwind(14);
    const float xkappa = c3.pwind(15);
    const float rhoa = c3.pwind(16);
    const float rhow = c3.pwind(17);
    const float rhoaw = rhoa / rhow;
    const float zten = 10.F;
    float ratio = 0.75F;
    const float betamx = 1.2F;
    const float f1 = betamx / (xkappa * xkappa);
    const float zalp = 0.011F;
    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    const float factor_on_sin = 1.F - aiceloc * (1.F - c3.icewind);

    float ze = 0.F;
    // Kept across the loops, as the test output prints them where SWAN may
    // not have set them. The last loop shares its frequencies across a
    // warp's lanes, each lane with its own copies of ZARG and ZLOG; only the
    // test output, which a device never writes, reads them across bins.
    float zlog1 = 0.F;
    float zlog2 = 0.F;
    float beta1 = 0.F;
    float beta2 = 0.F;
    float zarg = 0.F;
    float zlog = 0.F;

    // SWAN also sets THETA = SPCDIR(ID,1) in each direction loop below, but
    // never uses it.
    const int icond = m.swcomm2.icond;
    if ((c3.nstatc == 1 && it == 1) || (c3.nstatc == 0 && icond == 4 && iter == 1) ||
        (c3.nstatc == 0 && icond != 4 && iter == 2)) {
        // The start of the computation (three cases in SWAN, with the same
        // body): the Charnock roughness.
        const float zo = ((alpha * ufric) * ufric) / grav;
        ze = zo / math::sqrt(1.F - ratio);
        ustar(kcgrd) = ufric;
        zelen(kcgrd) = ze;
    } else {
        ufric = ustar(kcgrd);
        ze = zelen(kcgrd);

        float tauwx = 0.F;
        float tauwy = 0.F;
        float txhfr = 0.F;
        float tyhfr = 0.F;

        // The wave stress of the prognostic part of the spectrum.
        const float ufric2 = ufric * ufric;
        for (int is = 1; is <= msc - 1; ++is) {
            const float sigma1 = spcsig(is);
            const float sigma2 = spcsig(is + 1);
            const float waven1 = kwave(is, 1);
            const float waven2 = kwave(is + 1, 1);
            const float ds = sigma2 - sigma1;
            const float cw1 = sigma1 / waven1;
            const float cw2 = sigma2 / waven2;
            const float zcn1 = math::log((grav * ze) / (cw1 * cw1));
            const float zcn2 = math::log((grav * ze) / (cw2 * cw2));
            const float x1 = (ufric / cw1 + zalp) * (ufric / cw1 + zalp);
            const float x2 = (ufric / cw2 + zalp) * (ufric / cw2 + zalp);
            for (int iddum = idwmin; iddum <= idwmax; ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                const float sinwav = spcdir(id, 3);
                const float coswav = spcdir(id, 2);
                // swancom3.f:2421: maxss, 0. the source.
                const float cos1 = fortran::maxss(cosdif, 0.F);
                const float cos2 = cos1 * cos1;
                beta1 = 0.F;
                beta2 = 0.F;
                if (cos1 > 0.01F) {
                    const float zarg1 = xkappa / ((ufric / cw1 + zalp) * cos1);
                    const float zarg2 = xkappa / ((ufric / cw2 + zalp) * cos1);
                    zlog1 = zcn1 + zarg1;
                    zlog2 = zcn2 + zarg2;
                    if (zlog1 < 0.F) {
                        beta1 = ((f1 * x1) * math::exp(zlog1)) * fortran::powi<4>(zlog1);
                    }
                    if (zlog2 < 0.F) {
                        beta2 = ((f1 * x2) * math::exp(zlog2)) * fortran::powi<4>(zlog2);
                    }
                }
                const float se1 = (beta1 * fortran::powi<3>(sigma1)) * ac2(id, is, kcgrd);
                const float se2 = (beta2 * fortran::powi<3>(sigma2)) * ac2(id, is + 1, kcgrd);
                tauwx = tauwx + (((0.5F * (se1 + se2)) * ds) * coswav) * cos2;
                tauwy = tauwy + (((0.5F * (se1 + se2)) * ds) * sinwav) * cos2;

                if (itest >= 40 && testfl) {
                    io.write(printf_, "(' SW4: IS ID UFRIC ZE     :',2I4,2E12.4)")
                        << is << id << ufric << ze;
                    io.write(printf_, "(' SW4: ZOLG1-2 BETA1 BETA2:',4E12.4)")
                        << zlog1 << zlog2 << beta1 << beta2;
                    float taudir = 0.F;
                    if (std::abs(tauwx) > 0.F || std::abs(tauwy) > 0.F) {
                        taudir = math::atan2(tauwx, tauwy);
                    }
                    taudir = fortran::mod(taudir + 2.F * pi, 2.F * pi);
                    io.write(printf_, "(' SW4: TAUWX TAUWY TAUDIR :',3E12.4)")
                        << tauwx << tauwy << (taudir * 180.F) / pi;
                }
            }
        }

        // The wave stress of a tail of up to 50 frequencies beyond the last.
        // SWAN also sets GAMHF = XKAPPA*GRAV/UFRIC here and COS3 = COS2*COS1
        // in the direction loop, but never uses them. It resets SIGHF1 after
        // ZCNHF1 has used it; that is kept.
        const float sigmax = spcsig(msc);
        float sighf1 = sigmax;
        [&] {
            for (int j = 1; j <= 50; ++j) {
                const float sighf2 = xis * sighf1;
                const float ds = sighf2 - sighf1;
                const float zcnhf1 = math::log((ze * (sighf1 * sighf1)) / grav);
                const float zcnhf2 = math::log((ze * (sighf2 * sighf2)) / grav);
                float aux = 0.0F;
                sighf1 = sigmax;
                const float cw1 = grav / sighf1;
                const float cw2 = grav / sighf2;
                for (int iddum = idwmin; iddum <= idwmax; ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                    const float sinwav = spcdir(id, 3);
                    const float coswav = spcdir(id, 2);
                    // swancom3.f:2487: maxss, 0. the source.
                    const float cos1 = fortran::maxss(cosdif, 0.F);
                    const float cos2 = cos1 * cos1;
                    beta1 = 0.0F;
                    beta2 = 0.0F;
                    if (cos1 > 0.01F) {
                        const float zahf1 = xkappa / (ufric / cw1 + zalp);
                        const float zahf2 = xkappa / (ufric / cw2 + zalp);
                        zlog1 = zcnhf1 + zahf1;
                        zlog2 = zcnhf2 + zahf2;
                        if (zlog1 < 0.F) {
                            beta1 = (f1 * math::exp(zlog1)) * fortran::powi<4>(zlog1);
                        }
                        if (zlog2 < 0.F) {
                            beta2 = (f1 * math::exp(zlog2)) * fortran::powi<4>(zlog2);
                        }
                        aux = (aux + beta1) + beta2;
                    }
                    const float fachfr =
                        ((fortran::powi<6>(sigmax) * ac2(id, msc, kcgrd)) * cos2) / (grav * grav);
                    const float se1 = (fachfr * beta1) / sighf1;
                    const float se2 = (fachfr * beta2) / sighf2;
                    txhfr = txhfr + ((0.5F * (se1 + se2)) * ds) * coswav;
                    tyhfr = tyhfr + ((0.5F * (se1 + se2)) * ds) * sinwav;
                    // GOTO 5000: leaves both loops.
                    if (aux == 0.F) {
                        return;
                    }
                }

                if (itest >= 45) {
                    io.write(printf_, "(' SW4: XIS SIGHF1 SIGHF2 J :',3E12.4,I4)")
                        << xis << sighf1 << sighf2 << j;
                    io.write(printf_, "(' SW4: TXHFR TYHFR BETA1,2 :',4E12.4)")
                        << txhfr << tyhfr << beta1 << beta2;
                }

                sighf1 = sighf2;
            }
        }();

        if (itest >= 45) {
            io.write(printf_, "(' SW4: Twx Twy Thfx Thfy:',4E12.4)")
                << tauwx << tauwy << txhfr << tyhfr;
        }

        float tautot = rhoa * ufric2;
        tauwx = tauwx + txhfr * ufric2;
        tauwy = tauwy + tyhfr * ufric2;
        // SWAN computes the stress direction TAUDIR here, but never uses it.
        float tauw = (rhoa * dd) * math::sqrt(tauwx * tauwx + tauwy * tauwy);
        // swancom3.f:2550: minss, 0.999*TAUTOT the source, which drops a NaN
        // TAUW, as the tail makes it when XIS is zero.
        tauw = fortran::minss(tauw, 0.999F * tautot);

        if (itest >= 45) {
            ratio = tauw / tautot;
            io.write(printf_, "(' SW4: Tauw Taut  ratio :',3E12.4,' in ',I5)")
                << tauw << tautot << ratio << kcgrd;
        }

        // Newton-Raphson for the total stress.
        for (int ii = 1; ii <= 20; ++ii) {
            const float fa = math::sqrt(1.F - tauw / tautot);
            const float fb = ((zten * rhoa) * grav) / alpha;
            const float fc = fa * (fb / tautot - 1.F);
            const float fd = math::sqrt(tautot);
            const float fe = math::log(fc + 1.F);
            const float fcen = fd * fe - (math::sqrt(rhoa) * wind10) * xkappa;
            const float ff1 = (0.5F * fe) / fd;
            const float ff2 = ((0.5F * tauw) * fc) / fa - fa * fb;
            const float ff3 = math::pow(tautot, 1.5F) * (fc + fa);
            const float dcen = ff1 + ff2 / ff3;
            float taunew = tautot - fcen / dcen;

            if (itest > 30 && testfl) {
                io.write(printf_, "(' SW4: Tt Tnew Fcn DFcn II:',4E12.4,I2)")
                    << tautot << taunew << fcen << dcen << ii;
                io.write(printf_, "(' SW4: FA FB FC FD        :',4E12.4)") << fa << fb << fc << fd;
                io.write(printf_, "(' SW4: FE FF1 FF2 FF3     :',4E12.4)")
                    << fe << ff1 << ff2 << ff3;
            }

            if (taunew <= tauw) {
                taunew = 0.5F * (tautot + tauw);
            }
            if (std::abs(taunew - tautot) <= 1.E-5F) {
                break;
            }
            tautot = taunew;
        }

        ufric = math::sqrt(tautot / rhoa);

        if (itest >= 20 && testfl) {
            io.write(printf_, "(' SW4: Values after Newton-Raphson in point:',I5)") << kcgrd;
            io.write(printf_, "(' SW4: Tauw Taut rat Us :',4E12.4)")
                << tauw << tautot << tauw / tautot << ufric;
            io.write(printf_, "*");
        }

        const float zo = ((alpha * ufric) * ufric) / grav;
        ze = zo / math::sqrt(1.F - tauw / tautot);

        // Every lane of a warp has read USTAR and ZELEN at this point before
        // any lane replaces them.
        fortran::sync_lanes();
        ustar(kcgrd) = ufric;
        zelen(kcgrd) = ze;
        tauwv(kcgrd) = tauw;
    }

    // The wind input, the frequencies at once, each adding to its own bins.
    // SWAN also sets UFRIC2 here, but never uses it.
    const int iptst = m.swcomm4.iptst;
    fortran::do_concurrent(1, isstop, [&](int is) {
        const float sigma = spcsig(is);
        const float waven = kwave(is, 1);
        const float cw1 = sigma / waven;
        const float zcn = math::log((grav * ze) / (cw1 * cw1));
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (anywnd(id)) {
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                // swancom3.f:2632: maxss, 0. the source.
                const float cos1 = fortran::maxss(cosdif, 0.F);
                const float cos2 = cos1 * cos1;
                const float xfac2 = (ufric / cw1 + zalp) * (ufric / cw1 + zalp);
                float beta = 0.F;
                if (cos1 > 0.01F) {
                    zarg = xkappa / ((ufric / cw1 + zalp) * cos1);
                    zlog = zcn + zarg;
                    if (zlog < 0.F) {
                        beta = (f1 * math::exp(zlog)) * fortran::powi<4>(zlog);
                    }
                }
                float swineb = (((rhoaw * beta) * xfac2) * cos2) * sigma;
                if (aiceloc > 0.F) {
                    swineb = swineb * factor_on_sin;
                }
                imatra(id, is) = imatra(id, is) + swineb * ac2(id, is, kcgrd);
                if (testfl) {
                    plwnds(id, is, iptst) = plwnds(id, is, iptst) + swineb * ac2(id, is, kcgrd);
                }
                if constexpr (model::kRecordAdddis) {
                    genc0(id, is, 1) = genc0(id, is, 1) + swineb * ac2(id, is, kcgrd);
                }

                if (itest >= 30 && testfl) {
                    io.write(printf_, "(' SW4: ZARG ZLOG ID IS  :',2E12.4,' in',2I3)")
                        << zarg << zlog << id << is;
                    io.write(printf_, "(' SW4: COS1/2 XFAC BETA :',4E12.4)")
                        << cos1 << cos2 << xfac2 << beta;
                }
            }
        }

        if (itest >= 20 && testfl) {
            io.write(printf_, "(' SW4: SIG WAV CW1 ZCN :',4E12.4)") << sigma << waven << cw1 << zcn;
        }
    });

    if (itest >= 20 && testfl) {
        io.write(printf_, "(' SW4: POINT IDWMIN IDWMAX :',3I5)") << kcgrd << idwmin << idwmax;
        io.write(printf_, "(' SW4: WIND10 UFRIC THETAW :',3E12.4)")
            << wind10 << ufric << (thetaw * 180.F) / pi;
        io.write(printf_, "(' SW4: RHOAW  RHOA  RHOW   :',3E12.4)")
            << c3.pwind(9) << c3.pwind(16) << c3.pwind(17);
        io.write(printf_, "(' SW4: ALPHA XKAPPA ZTEN   :',3E12.4)")
            << c3.pwind(14) << c3.pwind(15) << zten;
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swind4(model::Sweep& m, fortran::Io& io, int idwmin, int idwmax,
                         const float* spcsig_, float wind10, float thetaw, float xis, float dd,
                         const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
                         const int* idcmax_, const float* ac2_, float& ufric, float* plwnds_,
                         int isstop, int iter, float* ustar_, float* zelen_, const float* spcdir_,
                         const bool* anywnd_, int it, float* tauwv_, float aiceloc) {
    swind4_body(m, io, idwmin, idwmax, spcsig_, wind10, thetaw, xis, dd, kwave_, imatra_, genc0_,
                idcmin_, idcmax_, ac2_, ufric, plwnds_, isstop, iter, ustar_, zelen_, spcdir_,
                anywnd_, it, tauwv_, aiceloc);
}
#endif

void swind4(model::Modules& m, fortran::Io& io, int idwmin, int idwmax, const float* spcsig_,
            float wind10, float thetaw, float xis, float dd, const float* kwave_, float* imatra_,
            float* genc0_, const int* idcmin_, const int* idcmax_, const float* ac2_, float& ufric,
            float* plwnds_, int isstop, int iter, float* ustar_, float* zelen_,
            const float* spcdir_, const bool* anywnd_, int it, float* tauwv_, float aiceloc) {
    swind4_body(m, io, idwmin, idwmax, spcsig_, wind10, thetaw, xis, dd, kwave_, imatra_, genc0_,
                idcmin_, idcmax_, ac2_, ufric, plwnds_, isstop, iter, ustar_, zelen_, spcdir_,
                anywnd_, it, tauwv_, aiceloc);
}

}  // namespace barracuda::swan
