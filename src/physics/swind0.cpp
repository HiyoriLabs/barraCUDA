// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/swind0.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWIND0 for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swind0_body(M& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                              int isstop, const float* spcsig_, float thetaw, const bool* anywnd_,
                              float ufric, float& fpm, float* plwnds_, float* imatra_,
                              const float* spcdir_, float* genc0_, const float* kwave_,
                              float aiceloc) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, model::Swcomm3::mgenr});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND0");
    }

    const float grav = c3.grav;
    const float pi = c3.pi;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;
    const int iptst = m.swcomm4.iptst;

    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    fpm = grav / (28.0F * ufric);
    float temp1 = c3.pwind(31) / (((grav * grav) * 2.F) * pi);
    if (aiceloc > 0.F) {
        const float factor_on_sin = 1.F - aiceloc * (1.F - c3.icewind);
        temp1 = temp1 * factor_on_sin;
    }
    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        const float sigma = spcsig(is);
        // swancom3.f:1787: minss, 2. the source.
        const float argu = fortran::minss(fpm / sigma, 2.F);
        const float filter = math::exp(-fortran::powi<4>(argu));
        const float temp2 = temp1 / sigma;
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (anywnd(id) && sigma >= 0.7F * fpm) {
                // SWAN also sets THETA = SPCDIR(ID,1) here, but never uses it.
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                // swancom3.f:1797 and 1798: maxss, 0. the source.
                const float temp3 = fortran::powi<4>(ufric * fortran::maxss(cosdif, 0.F));
                float swinea = fortran::maxss((temp2 * temp3) * filter, 0.F);
                const float freq1 = sigma / c3.pi2;
                const float reduc = freq1 > 1.F ? fortran::powi<-3>(freq1) : 1.F;
                swinea = reduc * swinea;
                imatra(id, is) = imatra(id, is) + swinea;
                if (testfl) {
                    plwnds(id, is, iptst) = swinea;
                }
                if constexpr (model::kRecordAdddis) {
                    genc0(id, is, 1) = genc0(id, is, 1) + swinea;
                }
                if (itest >= 80 && testfl) {
                    io.write(m.ocpcomm4.prtest,
                             "(' ID IS FILTER  WIND SOURCE (IMATRA)', 2I4, 1X, 2(1X,E11.4))")
                        << id << is << filter << swinea;
                }
            }
        }
    });

    // The wind stress of the input at the test point.
    if (itest >= 40 && testfl) {
        float taux = 0.F;
        float tauy = 0.F;
        for (int is = 1; is <= msc; ++is) {
            const float cinv2 = kwave(is, 1) / spcsig(is);
            for (int id = 1; id <= mdc; ++id) {
                const float cth = spcdir(id, 2);
                const float sth = spcdir(id, 3);
                taux = taux + (((((cth * cinv2) * plwnds(id, is, iptst)) * spcsig(is)) * c3.ddir) *
                               c3.frintf) *
                                  spcsig(is);
                tauy = tauy + (((((sth * cinv2) * plwnds(id, is, iptst)) * spcsig(is)) * c3.ddir) *
                               c3.frintf) *
                                  spcsig(is);
            }
        }
        taux = (taux * c3.pwind(17)) * grav;
        tauy = (tauy * c3.pwind(17)) * grav;
        io.write(printf_, "*") << "SWIND0: TAUX,TAUY = " << taux << tauy;
    }

    if (itest >= 60 && testfl) {
        io.write(printf_, "(' SWIND0: POINT  THETAW       :',I5,E12.4)")
            << c3.kcgrd(1) << (thetaw * 180.F) / pi;
        io.write(printf_, "(' SWIND0: TEMP1 FPM UFRC     :',3E12.4)") << temp1 << fpm << ufric;
        io.write(printf_, "*");
        // SWAN tests TESTFL again here; it is already true.
        if (itest >= 120) {
            for (int is = 1; is <= isstop; ++is) {
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                    io.write(printf_, "(' IS ID ANYWND : ', 2I5,1X,L2)") << is << id << anywnd(id);
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swind0(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         int isstop, const float* spcsig_, float thetaw, const bool* anywnd_,
                         float ufric, float& fpm, float* plwnds_, float* imatra_,
                         const float* spcdir_, float* genc0_, const float* kwave_, float aiceloc) {
    swind0_body(m, io, idcmin_, idcmax_, isstop, spcsig_, thetaw, anywnd_, ufric, fpm, plwnds_,
                imatra_, spcdir_, genc0_, kwave_, aiceloc);
}
#endif

void swind0(model::Modules& m, fortran::Io& io, const int* idcmin_, const int* idcmax_, int isstop,
            const float* spcsig_, float thetaw, const bool* anywnd_, float ufric, float& fpm,
            float* plwnds_, float* imatra_, const float* spcdir_, float* genc0_,
            const float* kwave_, float aiceloc) {
    swind0_body(m, io, idcmin_, idcmax_, isstop, spcsig_, thetaw, anywnd_, ufric, fpm, plwnds_,
                imatra_, spcdir_, genc0_, kwave_, aiceloc);
}

}  // namespace barracuda::swan
