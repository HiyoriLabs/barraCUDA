// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcdft.hpp"

#include <type_traits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/svalqi.hpp"
#include "mathlib/math.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/qc_spectrum.hpp"

namespace barracuda::swan {

namespace {

// SWQCDFT for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep on a device. nvcc makes no device code of
// the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swqcdft_body(M& m, fortran::Io& io, float* sigft_, float* cgft_,
                               const float* dep2_, const float* kwave_, const float* cgo_,
                               std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
                               const double* wsave_) {
    const auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& g = model::genarr(m);
    const auto& q = model::qcm(m);
    const int ncoz = q.ncoz;
    const int msc = c3.msc;
    const fortran::ArrayView<std::complex<double>, 2> cft(cft_, {ncoz, ncoz});
    const fortran::ArrayView<float, 3> cgft(cgft_, {ncoz, ncoz, msc});
    const fortran::ArrayView<const float, 1> cgo(cgo_, {msc});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> kwave(kwave_, {msc});
    const fortran::ArrayView<double, 2> rft(rft_, {ncoz, ncoz});
    const fortran::ArrayView<double, 2> sft(sft_, {ncoz, ncoz});
    const fortran::ArrayView<float, 3> sigft(sigft_, {ncoz, ncoz, msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWQCDFT");
    }

    // SIGFT = 0. and CGFT = 0., each frequency's region at once.
    for (int is = 1; is <= msc; ++is) {
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { sigft(i, j, is) = 0.F; });
    }
    for (int is = 1; is <= msc; ++is) {
        fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { cgft(i, j, is) = 0.F; });
    }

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

    if (dp > c3.depmin) {
        // Each point's depth in the coherent region, and whether it is not
        // the bottom's exception value, for HMIN and HMAX.
        fortran::Automatic<float, 2> depth({ncoz, ncoz});
        fortran::Automatic<int, 2> wet({ncoz, ncoz});

        for (int is = 1; is <= msc; ++is) {
            const float k = kwave(is);

            const float sigp = g.spcsig(is);
            const float cgp = cgo(is);

            float hmin = 99999.F;
            float hmax = -99999.F;

            // compute modulation of relative frequency and group velocity in
            // coherent zone
            fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { rft(i, j) = 0.; });
            fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) { sft(i, j) = 0.; });

            // The region's points at once: on the host I outer and J inner, as
            // SWAN visits them, with SVALQI's test output.
            fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int j, int i) {
                const float x = xp + q.xpsc(i);
                const float y = yp + q.xpsc(j);

                float d = svalqi_for(m, io, x, y, 1, g.depth.data(), 1, ix, iy);

                wet(i, j) = d != c2.excfld(1) ? 1 : 0;
                if (d != c2.excfld(1)) {
                    if (c2.varwlv) {
                        const float wl = svalqi_for(m, io, x, y, 7, g.wlevl.data(), 1, ix, iy);
                        d = d + wl;
                    }
                    // add constant water level
                    d = d + c3.wlev;

                    const float sig = math::sqrt(k * c3.grav * math::tanh(k * d));
                    const float cg =
                        (sig / k) * 0.5F * (1.F + 2.F * k * d / (math::sinh(2.F * k * d)));

                    // note: sigp = sig(ish+1,ish+1) = spcsig; likewise,
                    // cgp = cg(ish+1,ish+1) = cgo
                    rft(i, j) = static_cast<double>(sig - sigp);
                    sft(i, j) = static_cast<double>(cg - cgp);
                }
                depth(i, j) = d;
            });

            // HMIN and HMAX over the points not dry, on every lane, in SWAN's
            // order.
            for (int i = 1; i <= ncoz; ++i) {
                for (int j = 1; j <= ncoz; ++j) {
                    if (wet(i, j) != 0) {
                        // SwanQCM.f90:856 and 857: minss and maxss, D the source.
                        hmin = fortran::minss(hmin, depth(i, j));
                        hmax = fortran::maxss(hmax, depth(i, j));
                    }
                }
            }

            if (k * hmin > 2.3F) {
                continue;
            }

            if ((hmax - hmin) / (q.xpsc(ncoz) - q.xpsc(1)) < 0.001F) {
                continue;
            }

            if (!qc_transform(m, io, rft_, ncoz, cft_, wsave_, q.lensav, wft_, q.lenwft, ierr)) {
                break;
            }

            // save only the imaginary part (to be used in the QC scatterer
            // term)
            fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) {
                sigft(i, j, is) = static_cast<float>(cft(i, j).imag());
            });

            if (!qc_transform(m, io, sft_, ncoz, cft_, wsave_, q.lensav, wft_, q.lenwft, ierr)) {
                break;
            }

            // save only the real part (to be used in the QC scatterer term)
            fortran::do_concurrent(1, ncoz, 1, ncoz, [&](int i, int j) {
                cgft(i, j, is) = static_cast<float>(cft(i, j).real());
            });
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

void swqcdft(model::Modules& m, fortran::Io& io, float* sigft_, float* cgft_, const float* dep2_,
             const float* kwave_, const float* cgo_, std::complex<double>* cft_, double* rft_,
             double* sft_, double* wft_, const double* wsave_) {
    swqcdft_body(m, io, sigft_, cgft_, dep2_, kwave_, cgo_, cft_, rft_, sft_, wft_, wsave_);
}

#if defined(__CUDACC__)
// Out of line: see qcsource_on_device (qcsource.cpp).
__attribute__((noinline)) __device__ void swqcdft(model::Sweep& m, fortran::Io& io, float* sigft_,
                                                  float* cgft_, const float* dep2_,
                                                  const float* kwave_, const float* cgo_,
                                                  std::complex<double>* cft_, double* rft_,
                                                  double* sft_, double* wft_,
                                                  const double* wsave_) {
    swqcdft_body(m, io, sigft_, cgft_, dep2_, kwave_, cgo_, cft_, rft_, sft_, wft_, wsave_);
}
#endif

}  // namespace barracuda::swan
