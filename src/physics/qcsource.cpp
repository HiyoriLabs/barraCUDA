// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/qcsource.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "model/sweep_arrays.hpp"
#include "physics/filqcm.hpp"
#include "physics/ssurf.hpp"
#include "physics/swangradwig.hpp"
#include "physics/swqcdft.hpp"
#include "physics/swqcscat.hpp"
#include "physics/swqcsurf.hpp"
#include "physics/swqcuft.hpp"
#include "physics/swqcwig.hpp"

namespace barracuda::swan {

namespace {

// QCSOURCE for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep on a device. nvcc makes no device code of
// the host's instance, whose calls of host code it needn't check. ECOS and
// ESIN are unused, as in SWAN.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void qcsource_body(M& m, fortran::Io& io, float* imatra_, float* imatda_, int iter,
                                const float* ac2_, const float* dep2_, const float* ux2_,
                                const float* uy2_, int swpdir, int ix, int iy, const float* rdx_,
                                const float* rdy_, const float* kwave_, const float* cgo_,
                                float* sigft_, float* cgft_, std::complex<float>* uxft_,
                                std::complex<float>* uyft_, float* memqcm_, float* memqcb_,
                                float* plqcs_, float* plwbrk_, float* dissc0_, float* dissc1_,
                                float* genc0_, float* genc1_, float* redc0_, float* redc1_,
                                const float* spcsig_, const float* spcdir_, const int* idcmin_,
                                const int* idcmax_, int isstop, float etot, float hm, float qb,
                                float smebrk, float kteta, float kmespc, std::complex<double>* cft_,
                                double* rft_, double* sft_, double* wft_, const double* wsave_,
                                std::complex<double>* cfd_, double* wfd_, const double* wsavd_) {
    constexpr bool host = std::is_same_v<M, model::Modules>;
    const auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& q = model::qcm(m);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});

    // The local variables, zero at entry as -finit-local-zero makes them. With
    // PROPSL 3, SWQCWIG leaves dwdx and dwdy so.
    float disbk = 0.F;
    fortran::Automatic<float, 2> dwdx({q.mkyc, q.mkxc});
    fortran::Automatic<float, 2> dwdy({q.mkyc, q.mkxc});
    fortran::Automatic<float, 3> w({q.mkyc, q.mkxc, 5});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "QCSOURCE");
    }

    // Whether the QC terms of this point are computed in this sweep: in the
    // first sweep, which reaches every point but those of the first column
    // and row, and in the later sweeps at those.
    const bool first = swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
                       (swpdir == 4 && (ix == c3.mxc && iy == 1));

    if (c3.igen == 4) {
        // set relevant matrix elements to 0
        if (c2.optg != 5) {
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { imatra(id, is) = 0.F; });
            fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { imatda(id, is) = 0.F; });
        }

        // set all dissipation, generation and redistribution coeff to 0, a
        // plane's bins at once
        if constexpr (model::kRecordAdddis) {
            constexpr int mdisp = model::Swcomm3::mdisp;
            constexpr int mgenr = model::Swcomm3::mgenr;
            constexpr int mreds = model::Swcomm3::mreds;
            const auto clear = [&](float* a_, int n) {
                const fortran::ArrayView<float, 3> a(a_, {mdc, msc, n});
                for (int k = 1; k <= n; ++k) {
                    fortran::do_concurrent(1, mdc, 1, msc,
                                           [&](int id, int is) { a(id, is, k) = 0.F; });
                }
            };
            clear(dissc0_, mdisp);
            clear(dissc1_, mdisp);
            clear(genc0_, mgenr);
            clear(genc1_, mgenr);
            clear(redc0_, mreds);
            clear(redc1_, mreds);
        }

        // compute surf breaking
        if (c3.isurf > 0) {
            // calculate the quasi-homogeneous surf breaking in every sweep for
            // the first iteration and also compute the bulk dissipation
            ssurf(m, io, etot, hm, qb, smebrk, kteta, kmespc, spcsig_, ac2_, imatra_, imatda_,
                  idcmin_, idcmax_, plwbrk_, isstop, dissc0_, dissc1_, disbk, iter);

            // calculate the QC surf breaking for all sweeps together from the
            // second iteration onwards
            if (first) {
                // store bulk dissipation at current iteration
                fortran::on_one_lane([&] { q.disbk1(c3.kcgrd(1)) = disbk; });

                // after first iteration spatial distribution of bulk
                // dissipation is available for computing discrete Fourier
                // transforms
                if (iter > 1) {
                    if constexpr (host) {
                        swqcsurf(m, io, memqcb_, ac2_, dep2_, cfd_, wfd_, wsavd_, kwave_, cgo_,
                                 spcdir_, spcsig_);
                    } else {
                        BARRACUDA_HOST_ONLY(m, swqcsurf(full, io, memqcb_, ac2_, dep2_, cfd_, wfd_,
                                                        wsavd_, kwave_, cgo_, spcdir_, spcsig_));
                    }
                }
            }
        }
    }

    // 10
    // compute quasi-coherent interactions due to medium (depth, current)
    if (c3.iqcm > 0) {
        // calculate the QC scattering for all sweeps together
        if (first) {
            // first, perform discrete Fourier transforms of the modulations
            // ...
            if (c3.iqcm == 1) {
                swqcdft(m, io, sigft_, cgft_, dep2_, kwave_, cgo_, cft_, rft_, sft_, wft_, wsave_);
            }
            if (c3.icur == 1) {
                swqcuft(m, io, uxft_, uyft_, dep2_, ux2_, uy2_, cft_, rft_, sft_, wft_, wsave_);
            }
            // A device's MSGERR doesn't raise LEVERR, but no level-4 one can precede this in an
            // admitted run: SWCAP8's IWCAP check and SOURCE's swell check can't fail, SWBIDW's
            // table guard stops the device in every image after its message, and SWBRBOT's and
            // SWFBXY's errors are the host's, in SWMAIN, which stops before SWCOMP.
            if (stpnow(m, io)) {
                return;
            }

            // next, compute the Wigner distribution and its derivatives in
            // geographical space ...
            if (c2.optg != 5) {
                // structured mesh
                swqcwig(m, io, w.data(), dwdx.data(), dwdy.data(), ac2_, dep2_, rdx_, rdy_, spcdir_,
                        spcsig_);
            } else {
                // unstructured mesh, which only the host computes on
                if constexpr (host) {
                    swangradwig(m, io, w.data(), dwdx.data(), dwdy.data(), ac2_, dep2_, spcdir_,
                                spcsig_);
                } else {
                    BARRACUDA_HOST_ONLY(m, swangradwig(full, io, w.data(), dwdx.data(), dwdy.data(),
                                                       ac2_, dep2_, spcdir_, spcsig_));
                }
            }

            // ... and finally, compute the scatterer
            swqcscat(m, io, memqcm_, w.data(), dwdx.data(), dwdy.data(), sigft_, cgft_, uxft_,
                     uyft_, dep2_, kwave_, cgo_, spcdir_, spcsig_);
        }
    }

    // get source term values for the bin that fall within a sweep and store
    // in right hand vector
    filqcm(m, io, imatra_, idcmin_, idcmax_, isstop, memqcm_, memqcb_, plqcs_, plwbrk_, redc0_,
           dissc0_);
}

}  // namespace

void qcsource(model::Modules& m, fortran::Io& io, float* imatra_, float* imatda_, int iter,
              const float* ac2_, const float* dep2_, const float* ux2_, const float* uy2_,
              int swpdir, int ix, int iy, const float* rdx_, const float* rdy_, const float* kwave_,
              const float* cgo_, float* sigft_, float* cgft_, std::complex<float>* uxft_,
              std::complex<float>* uyft_, float* memqcm_, float* memqcb_, float* plqcs_,
              float* plwbrk_, float* dissc0_, float* dissc1_, float* genc0_, float* genc1_,
              float* redc0_, float* redc1_, const float* spcsig_, const float* spcdir_,
              const int* idcmin_, const int* idcmax_, int isstop, const float* /*ecos_*/,
              const float* /*esin_*/, float etot, float hm, float qb, float smebrk, float kteta,
              float kmespc, std::complex<double>* cft_, double* rft_, double* sft_, double* wft_,
              const double* wsave_, std::complex<double>* cfd_, double* wfd_,
              const double* wsavd_) {
    qcsource_body(m, io, imatra_, imatda_, iter, ac2_, dep2_, ux2_, uy2_, swpdir, ix, iy, rdx_,
                  rdy_, kwave_, cgo_, sigft_, cgft_, uxft_, uyft_, memqcm_, memqcb_, plqcs_,
                  plwbrk_, dissc0_, dissc1_, genc0_, genc1_, redc0_, redc1_, spcsig_, spcdir_,
                  idcmin_, idcmax_, isstop, etot, hm, qb, smebrk, kteta, kmespc, cft_, rft_, sft_,
                  wft_, wsave_, cfd_, wfd_, wsavd_);
}

#if defined(__CUDACC__)
// Out of line on a device, as are its heavy callees (SWQCDFT, SWQCUFT,
// SWQCWIG, SWQCSCAT, and FFTPACK's CFFT2B and CFFT2F), which device LTO
// would otherwise inline: the diagnostic image's sweep kernel then takes a
// smaller stack and spills less, and the image links in less time and memory.
__attribute__((noinline)) __device__ void qcsource_on_device(
    model::Sweep& m, fortran::Io& io, float* imatra_, float* imatda_, int iter, const float* ac2_,
    const float* dep2_, const float* ux2_, const float* uy2_, int swpdir, int ix, int iy,
    float rdx1, float rdx2, float rdy1, float rdy2, const float* kwave_, const float* cgo_,
    float* plqcs_, float* plwbrk_, float* dissc0_, float* dissc1_, float* genc0_, float* genc1_,
    float* redc0_, float* redc1_, const float* spcsig_, const float* spcdir_, const int* idcmin_,
    const int* idcmax_, int isstop, float etot, float hm, float qb, float smebrk, float kteta,
    float kmespc) {
    // The warp's slot: its work arrays start at the slot times their counts.
    // It must be barracuda_sweep_diagonal's slot for the warp (t =
    // blockIdx.x, at which its mine() places the other work arrays): only
    // that kernel reaches QCSOURCE on a device, in the diagnostic image, as
    // the normal image leaves QCSOURCE out (BARRACUDA_DEVICE_HEAVY) and
    // meshes refuse the quasi-coherent model.
    const auto slot = static_cast<std::size_t>(blockIdx.x);
    const model::QcWork& w = model::qc_work(m);
    const std::array<float, 2> rdx{rdx1, rdx2};
    const std::array<float, 2> rdy{rdy1, rdy2};
    qcsource_body(m, io, imatra_, imatda_, iter, ac2_, dep2_, ux2_, uy2_, swpdir, ix, iy,
                  rdx.data(), rdy.data(), kwave_, cgo_, w.sigft + (slot * w.sigft_count),
                  w.cgft + (slot * w.sigft_count), w.uxft + (slot * w.uxft_count),
                  w.uyft + (slot * w.uxft_count), w.memqcm, nullptr, plqcs_, plwbrk_, dissc0_,
                  dissc1_, genc0_, genc1_, redc0_, redc1_, spcsig_, spcdir_, idcmin_, idcmax_,
                  isstop, etot, hm, qb, smebrk, kteta, kmespc, w.cft + (slot * w.region_count),
                  w.rft + (slot * w.region_count), w.sft + (slot * w.region_count),
                  w.wft + (slot * w.wft_count), w.wsave, nullptr, nullptr, nullptr);
}
#endif

}  // namespace barracuda::swan
