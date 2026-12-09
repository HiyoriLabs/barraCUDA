// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom3.ftn.

#include "physics/swind3.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SWIND3 for the module type M: model::Sweep in the sweep on both
// backends, and model::Modules for host code, which then copies no Sweep.
// nvcc makes no device code of the host's instance, whose calls of host code
// it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swind3_body(M& m, fortran::Io& io, const float* spcsig_, float thetaw,
                              const float* kwave_, float* imatra_, float* genc0_,
                              const int* idcmin_, const int* idcmax_, const float* ac2_,
                              float ufric, float fpm, float* plwnds_, int isstop,
                              const float* spcdir_, const bool* anywnd_, float aiceloc) {
    const int mdc = m.swcomm3.mdc;
    const int msc = m.swcomm3.msc;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, model::Swcomm3::micmax});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 3> genc0(genc0_, {mdc, msc, model::Swcomm3::mgenr});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, m.swcomm3.mcgrd});
    const fortran::ArrayView<float, 3> plwnds(plwnds_, {mdc, msc, m.swcomm4.nptst});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const bool, 1> anywnd(anywnd_, {mdc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWIND3");
    }

    const float ctw = math::cos(thetaw);
    const float stw = math::sin(thetaw);
    float temp1 = 0.25F * m.swcomm3.pwind(9);
    if (aiceloc > 0.F) {
        const float factor_on_sin = 1.F - aiceloc * (1.F - m.swcomm3.icewind);
        temp1 = temp1 * factor_on_sin;
    }
    const float temp2 = 28.0F * ufric;

    const int kcgrd = m.swcomm3.kcgrd(1);
    const int iptst = m.swcomm4.iptst;
    // The frequencies at once, each adding to its own bins.
    fortran::do_concurrent(1, isstop, [&](int is) {
        const float sigma = spcsig(is);
        const float cinv = kwave(is, 1) / sigma;
        const float temp3 = temp2 * cinv;
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            if (anywnd(id)) {
                // SWAN also sets THETA = SPCDIR(ID,1) here, but never uses it.
                const float cosdif = spcdir(id, 2) * ctw + spcdir(id, 3) * stw;
                float swineb = temp1 * (temp3 * cosdif - 1.0F);
                // swancom3.f:2084: maxss, 0. the source.
                swineb = fortran::maxss(swineb * sigma, 0.F);
                imatra(id, is) = imatra(id, is) + swineb * ac2(id, is, kcgrd);
                if (m.swcomm4.testfl) {
                    plwnds(id, is, iptst) = plwnds(id, is, iptst) + swineb * ac2(id, is, kcgrd);
                }
                if constexpr (model::kRecordAdddis) {
                    genc0(id, is, 1) = genc0(id, is, 1) + swineb * ac2(id, is, kcgrd);
                }
            }
        }
    });

    if (m.ocpcomm4.itest >= 80 && m.swcomm4.testfl) {
        const int prtest = m.ocpcomm4.prtest;
        io.write(prtest, "(' SWIND3: POINT  THETAW        :',I5,E12.4)")
            << kcgrd << (thetaw * 180.F) / m.swcomm3.pi;
        io.write(prtest,
                 "(' SWIND3: TEMP1 FPM UFRC     :',3E12.4, /,"
                 "'  IS ID1 ID2       Wind source term')")
            << temp1 << fpm << ufric;
        for (int is = 1; is <= msc; ++is) {
            auto write = io.write(prtest, "(3I4, 600e12.4)");
            write << is << idcmin(is) << idcmax(is);
            // The implied DO runs over the sweep's unwrapped directions, so
            // like SWAN it can read PLWNDS outside 1:MDC.
            const float* row = &plwnds(1, is, iptst);
            for (int id = idcmin(is); id <= idcmax(is); ++id) {
                write << row[id - 1];
            }
        }
        io.write(prtest, "*");
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void swind3(model::Sweep& m, fortran::Io& io, const float* spcsig_, float thetaw,
                         const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
                         const int* idcmax_, const float* ac2_, float ufric, float fpm,
                         float* plwnds_, int isstop, const float* spcdir_, const bool* anywnd_,
                         float aiceloc) {
    swind3_body(m, io, spcsig_, thetaw, kwave_, imatra_, genc0_, idcmin_, idcmax_, ac2_, ufric, fpm,
                plwnds_, isstop, spcdir_, anywnd_, aiceloc);
}
#endif

void swind3(model::Modules& m, fortran::Io& io, const float* spcsig_, float thetaw,
            const float* kwave_, float* imatra_, float* genc0_, const int* idcmin_,
            const int* idcmax_, const float* ac2_, float ufric, float fpm, float* plwnds_,
            int isstop, const float* spcdir_, const bool* anywnd_, float aiceloc) {
    swind3_body(m, io, spcsig_, thetaw, kwave_, imatra_, genc0_, idcmin_, idcmax_, ac2_, ufric, fpm,
                plwnds_, isstop, spcdir_, anywnd_, aiceloc);
}

}  // namespace barracuda::swan
