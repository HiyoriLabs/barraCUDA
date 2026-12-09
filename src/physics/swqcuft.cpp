// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcuft.hpp"

#include <type_traits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/qc_spectrum.hpp"

namespace barracuda::swan {

namespace {

// SWQCUFT for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep on a device. nvcc makes no device code of
// the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swqcuft_body(M& m, fortran::Io& io, std::complex<float>* uxft_,
                               std::complex<float>* uyft_, const float* dep2_, const float* ux2_,
                               const float* uy2_, std::complex<double>* cft_, double* rft_,
                               double* sft_, double* wft_, const double* wsave_) {
    const auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& g = model::genarr(m);
    const auto& q = model::qcm(m);
    const int ncoz = q.ncoz;
    const int mcgrd = c3.mcgrd;
    const fortran::ArrayView<std::complex<double>, 2> cft(cft_, {ncoz, ncoz});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<double, 2> rft(rft_, {ncoz, ncoz});
    const fortran::ArrayView<double, 2> sft(sft_, {ncoz, ncoz});
    const fortran::ArrayView<const float, 1> ux2(ux2_, {mcgrd});
    const fortran::ArrayView<std::complex<float>, 2> uxft(uxft_, {ncoz, ncoz});
    const fortran::ArrayView<const float, 1> uy2(uy2_, {mcgrd});
    const fortran::ArrayView<std::complex<float>, 2> uyft(uyft_, {ncoz, ncoz});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWQCUFT");
    }

    fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { uxft(i, j) = {0.F, 0.F}; });
    fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { uyft(i, j) = {0.F, 0.F}; });

    int ix = 0;
    int iy = 0;
    float xp = 0.F;
    float yp = 0.F;
    if (c2.optg != 5) {
        ix = c3.ixcgrd(1);
        iy = c3.iycgrd(1);
        xp = g.xcgrid(ix, iy);
        yp = g.ycgrid(ix, iy);
    } else {
        ix = 0;
        iy = 0;
        if constexpr (std::is_same_v<M, model::Modules>) {
            qc_vertex(m, xp, yp);
        } else {
            BARRACUDA_HOST_ONLY(m, qc_vertex(full, xp, yp));
        }
    }

    int ierr = 0;

    const float dp = dep2(c3.kcgrd(1));
    const float uxp = ux2(c3.kcgrd(1));
    const float uyp = uy2(c3.kcgrd(1));

    const float cgmx = c3.pnums(18) * math::sqrt(c3.grav * dp);

    // ft = the transform in cft, element by element.
    const auto keep = [&](const fortran::ArrayView<std::complex<float>, 2>& ft) {
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) {
            ft(i, j) = {static_cast<float>(cft(i, j).real()), static_cast<float>(cft(i, j).imag())};
        });
    };

    if (dp > c3.depmin) {
        // compute modulation of currents in coherent zone
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { rft(i, j) = 0.; });
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { sft(i, j) = 0.; });

        // The region's points at once: on the host I outer and J inner, as
        // SWAN visits them, with SVALQI's test output.
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int j, int i) {
            const float x = xp + q.xpsc(i);
            const float y = yp + q.xpsc(j);

            const float u = svalqi_for(m, io, x, y, 2, g.uxb.data(), 0, ix, iy);
            const float v = svalqi_for(m, io, x, y, 3, g.uyb.data(), 0, ix, iy);

            if (!(u != 0.F) && !(v != 0.F)) {
                return;
            }

            float uu = u * c2.cosvc + v * c2.sinvc;
            float vv = -(u * c2.sinvc) + v * c2.cosvc;

            const float vtot = math::sqrt(uu * uu + vv * vv);

            if (vtot > cgmx) {
                const float fac = cgmx / vtot;
                uu = fac * uu;
                vv = fac * vv;
            }

            rft(i, j) = static_cast<double>(uu - uxp);
            sft(i, j) = static_cast<double>(vv - uyp);
        });

        // u-component, then v-component
        if (qc_transform(m, io, rft_, ncoz, cft_, wsave_, q.lensav, wft_, q.lenwft, ierr)) {
            keep(uxft);
            if (qc_transform(m, io, sft_, ncoz, cft_, wsave_, q.lensav, wft_, q.lenwft, ierr)) {
                keep(uyft);
            }
        }
    }

    // 10
    if (ierr != 0) {
        if constexpr (std::is_same_v<M, model::Modules>) {
            qc_transform_failed(m, io, ierr);
        } else {
            BARRACUDA_HOST_ONLY(m, qc_transform_failed(full, io, ierr));
        }
        return;
    }
}

}  // namespace

void swqcuft(model::Modules& m, fortran::Io& io, std::complex<float>* uxft_,
             std::complex<float>* uyft_, const float* dep2_, const float* ux2_, const float* uy2_,
             std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
             const double* wsave_) {
    swqcuft_body(m, io, uxft_, uyft_, dep2_, ux2_, uy2_, cft_, rft_, sft_, wft_, wsave_);
}

#if defined(__CUDACC__)
// Out of line: see qcsource_on_device (qcsource.cpp).
__attribute__((noinline)) __device__ void swqcuft(
    model::Sweep& m, fortran::Io& io, std::complex<float>* uxft_, std::complex<float>* uyft_,
    const float* dep2_, const float* ux2_, const float* uy2_, std::complex<double>* cft_,
    double* rft_, double* sft_, double* wft_, const double* wsave_) {
    swqcuft_body(m, io, uxft_, uyft_, dep2_, ux2_, uy2_, cft_, rft_, sft_, wft_, wsave_);
}
#endif

}  // namespace barracuda::swan
