// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/swind0_nrl.hpp"

#include <limits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWIND0_NRL for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swind0_nrl_body(M& m, fortran::Io& io, const float* spcsig_, float thetaw,
                                  const bool* anywnd_, float ufric, float& fpm, float* memsina_,
                                  const float* spcdir_, const float* kwave_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<float, 3> memsina(memsina_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND0_NRL");
    }

    const float grav = c3.grav;
    const float pi = c3.pi;
    const bool testfl = m.swcomm4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int printf_ = m.ocpcomm4.printf;

    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    fpm = grav / (28.0F * ufric);
    const float temp1 = c3.pwind(31) / (((grav * grav) * 2.F) * pi);
    fortran::Automatic<float, 2> swinea({mdc, msc}, std::numeric_limits<float>::max());

    // The test output below prints the filter of the last frequency. The
    // first loop shares its frequencies across a warp's lanes, each lane with
    // its own copy of FILTER; only that output, which a device never writes,
    // reads it after the loop.
    float filter = 0.F;
    fortran::do_concurrent(1, msc, [&](int is) {
        // SdsBabanin.f90:1467: minss, 2. the source.
        const float argu = fortran::minss(fpm / spcsig(is), 2.F);
        filter = math::exp(-fortran::powi<4>(argu));
        const float temp2 = temp1 / spcsig(is);
        for (int id = 1; id <= mdc; ++id) {
            if (anywnd(id) && spcsig(is) >= 0.7F * fpm) {
                // SWAN also sets THETA = SPCDIR(ID,1) here, but never uses it.
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                // SdsBabanin.f90:1480 and 1481: maxss, 0. the source.
                const float temp3 = fortran::powi<4>(ufric * fortran::maxss(cosdif, 0.F));
                swinea(id, is) = fortran::maxss((temp2 * temp3) * filter, 0.F);
                // Method 1: draw the input down above 1 Hz.
                float reduction = 1.0F;
                const float sigmasigma1 = spcsig(is) / (2.0F * pi);
                if (sigmasigma1 > 1.0F) {
                    reduction = fortran::powi<-3>(sigmasigma1);
                }
                swinea(id, is) = swinea(id, is) * reduction;
            } else {
                swinea(id, is) = 0.0F;
            }
        }
    });

    // Method 2: limit the stress of the input to 1% of the stress from UFRIC.
    const float tau_from_ufric = c3.pwind(16) * (ufric * ufric);
    float taux_linear = 0.0F;
    float tauy_linear = 0.0F;
    for (int is = 1; is <= msc; ++is) {
        const float cinv2 = kwave(is, 1) / spcsig(is);
        for (int id = 1; id <= mdc; ++id) {
            const float cth = spcdir(id, 2);
            const float sth = spcdir(id, 3);
            taux_linear =
                taux_linear +
                (((((cth * cinv2) * swinea(id, is)) * spcsig(is)) * c3.ddir) * c3.frintf) *
                    spcsig(is);
            tauy_linear =
                tauy_linear +
                (((((sth * cinv2) * swinea(id, is)) * spcsig(is)) * c3.ddir) * c3.frintf) *
                    spcsig(is);
        }
    }
    const float tau_magnitude =
        (math::sqrt(taux_linear * taux_linear + tauy_linear * tauy_linear) * c3.pwind(17)) * grav;
    if (tau_magnitude > 0.01F * tau_from_ufric) {
        const float reduction = (0.01F * tau_from_ufric) / tau_magnitude;
        fortran::do_concurrent(
            1, mdc, 1, msc, [&](int id, int is) { swinea(id, is) = swinea(id, is) * reduction; });
    }

    fortran::do_concurrent(1, msc, [&](int is) {
        if (spcsig(is) >= 0.7F * fpm) {
            for (int id = 1; id <= mdc; ++id) {
                memsina(id, is, c3.kcgrd(1)) = swinea(id, is);
                if (itest >= 80 && testfl) {
                    io.write(m.ocpcomm4.prtest,
                             "(' ID IS FILTER  WIND SOURCE ',2I4, 1X, 2(1X,E11.4))")
                        << id << is << filter << swinea(id, is);
                }
            }
        }
    });

    if (itest >= 60 && testfl) {
        io.write(printf_, "(' SWIND0: POINT  THETAW       :',I5,E12.4)")
            << c3.kcgrd(1) << (thetaw * 180.F) / pi;
        io.write(printf_, "(' SWIND0: TEMP1 FPM UFRC     :',3E12.4)") << temp1 << fpm << ufric;
        io.write(printf_, "*");
        // SWAN tests TESTFL again here; it is already true.
        if (itest >= 120) {
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    io.write(printf_, "(' IS ID ANYWND : ', 2I5,1X,L2)") << is << id << anywnd(id);
                }
            }
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swind0_nrl(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                             const bool* anywnd_, float ufric, float& fpm, float* memsina_,
                             const float* spcdir_, const float* kwave_) {
    swind0_nrl_body(m, io, spcsig_, thetaw, anywnd_, ufric, fpm, memsina_, spcdir_, kwave_);
}
#endif

void swind0_nrl(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
                const bool* anywnd_, float ufric, float& fpm, float* memsina_, const float* spcdir_,
                const float* kwave_) {
    swind0_nrl_body(m, io, spcsig_, thetaw, anywnd_, ufric, fpm, memsina_, spcdir_, kwave_);
}

}  // namespace barracuda::swan
