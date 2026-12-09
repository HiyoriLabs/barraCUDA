// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swqcscat.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/automatic.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/math.hpp"
#include "model/sweep_arrays.hpp"

namespace barracuda::swan {

namespace {

// SWQCSCAT for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep on a device. nvcc makes no device code of
// the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void swqcscat_body(M& m, fortran::Io& io, float* memqcm_, const float* w_,
                                const float* dwdx_, const float* dwdy_, const float* sigft_,
                                const float* cgft_, const std::complex<float>* uxft_,
                                const std::complex<float>* uyft_, const float* dep2_,
                                const float* kwave_, const float* cgo_, const float* spcdir_,
                                const float* spcsig_) {
    const auto& c3 = m.swcomm3;
    const auto& q = model::qcm(m);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int mcgrd = c3.mcgrd;
    const int ncoz = q.ncoz;
    const int mkxc = q.mkxc;
    const int mkyc = q.mkyc;
    constexpr int micmax = model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 3> cgft(cgft_, {ncoz, ncoz, msc});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 2> dwdx(dwdx_, {mkyc, mkxc});
    const fortran::ArrayView<const float, 2> dwdy(dwdy_, {mkyc, mkxc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, micmax});
    const fortran::ArrayView<float, 3> memqcm(memqcm_, {mdc, msc, mcgrd});
    const fortran::ArrayView<const float, 3> sigft(sigft_, {ncoz, ncoz, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const std::complex<float>, 2> uxft(uxft_, {ncoz, ncoz});
    const fortran::ArrayView<const std::complex<float>, 2> uyft(uyft_, {ncoz, ncoz});
    const fortran::ArrayView<const float, 2> w(w_, {mkyc, mkxc});
    const int kc = c3.kcgrd(1);

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWQCSCAT");
    }

    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) { memqcm(id, is, kc) = 0.F; });

    const float dp = dep2(kc);
    if (!(dp > c3.depmin)) {
        return;
    }

    const int ish = ncoz / 2;

    // array to store data temporarily
    fortran::Automatic<float, 2> arr({mkyc, mkxc});

    // The wave number grid's points at once, each with its own sums in
    // SWAN's order: on the host IKX outer and IKY inner, as in SWAN.
    fortran::do_concurrent(1, mkyc, 1, mkxc, [&](int iky, int ikx) {
        const float kxl = q.kx(ikx);
        const float kyl = q.ky(iky);

        float k = math::sqrt(kxl * kxl + kyl * kyl);

        float sig = 0.F;
        if (k > 0.F) {
            sig = math::sqrt(k * c3.grav * math::tanh(k * dp));
        } else {
            k = 1.F;
            sig = spcsig(1);
        }

        // frequencies are logarithmically distributed
        const float ikb = math::log(sig / spcsig(1)) / c3.frintf;

        int ikm = 0;
        float wf2 = 0.F;
        if (ikb < 0.F) {
            ikm = 1;
            wf2 = 0.F;
        } else if (!(ikb < static_cast<float>(msc - 1))) {
            ikm = msc - 1;
            wf2 = 1.F;
        } else {
            ikm = static_cast<int>(ikb);
            wf2 = ikb - static_cast<float>(ikm);
            ikm = ikm + 1;
        }

        const float wf1 = 1.F - wf2;

        float cg = wf1 * cgft(ish + 1, ish + 1, ikm) + wf2 * cgft(ish + 1, ish + 1, ikm + 1);

        std::complex<float> u = uxft(ish + 1, ish + 1);
        std::complex<float> v = uyft(ish + 1, ish + 1);

        float cax = cg * kxl / k + u.real();
        float cay = cg * kyl / k + v.real();

        float ctb = cax * dwdx(iky, ikx) + cay * dwdy(iky, ikx);

        // Each sum spells its terms out, as SWAN does: GCC does not inline
        // a lambda for them, which made QC runs twice as slow as the
        // reference's.

        // sum in the negative direction of kx and ky
        for (int ik = 0; ik <= std::min(ikx - 1, ish - 1); ++ik) {
            for (int jk = 0; jk <= std::min(iky - 1, ish - 1); ++jk) {
                sig = wf1 * sigft(ish + 1 + ik, ish + 1 + jk, ikm) +
                      wf2 * sigft(ish + 1 + ik, ish + 1 + jk, ikm + 1);
                cg = wf1 * cgft(ish + 1 + ik, ish + 1 + jk, ikm) +
                     wf2 * cgft(ish + 1 + ik, ish + 1 + jk, ikm + 1);

                u = uxft(ish + 1 + ik, ish + 1 + jk);
                v = uyft(ish + 1 + ik, ish + 1 + jk);

                cax = cg * kxl / k + u.real();
                cay = cg * kyl / k + v.real();

                ctb = ctb + 2.F * (sig + kxl * u.imag() + kyl * v.imag()) * w(iky - jk, ikx - ik) -
                      cax * dwdx(iky - jk, ikx - ik) - cay * dwdy(iky - jk, ikx - ik);
            }
        }

        // sum in the positive direction of kx and ky
        for (int ik = 0; ik <= std::min(mkxc - ikx, ish - 1); ++ik) {
            for (int jk = 0; jk <= std::min(mkyc - iky, ish - 1); ++jk) {
                sig = wf1 * sigft(ish + 1 + ik, ish + 1 + jk, ikm) +
                      wf2 * sigft(ish + 1 + ik, ish + 1 + jk, ikm + 1);
                cg = wf1 * cgft(ish + 1 + ik, ish + 1 + jk, ikm) +
                     wf2 * cgft(ish + 1 + ik, ish + 1 + jk, ikm + 1);

                u = uxft(ish + 1 + ik, ish + 1 + jk);
                v = uyft(ish + 1 + ik, ish + 1 + jk);

                cax = cg * kxl / k + u.real();
                cay = cg * kyl / k + v.real();

                ctb = ctb - 2.F * (sig + kxl * u.imag() + kyl * v.imag()) * w(iky + jk, ikx + ik) -
                      cax * dwdx(iky + jk, ikx + ik) - cay * dwdy(iky + jk, ikx + ik);
            }
        }

        // sum in the negative direction of kx and in the positive
        // direction of ky
        for (int ik = 1; ik <= std::min(ikx - 1, ish - 1); ++ik) {
            for (int jk = 1; jk <= std::min(mkyc - iky, ish - 1); ++jk) {
                sig = wf1 * sigft(ish + 1 + ik, ish + 1 - jk, ikm) +
                      wf2 * sigft(ish + 1 + ik, ish + 1 - jk, ikm + 1);
                cg = wf1 * cgft(ish + 1 + ik, ish + 1 - jk, ikm) +
                     wf2 * cgft(ish + 1 + ik, ish + 1 - jk, ikm + 1);

                u = uxft(ish + 1 + ik, ish + 1 - jk);
                v = uyft(ish + 1 + ik, ish + 1 - jk);

                cax = cg * kxl / k + u.real();
                cay = cg * kyl / k + v.real();

                ctb = ctb + 2.F * (sig + kxl * u.imag() + kyl * v.imag()) * w(iky + jk, ikx - ik) -
                      cax * dwdx(iky + jk, ikx - ik) - cay * dwdy(iky + jk, ikx - ik);
            }
        }

        // sum in the positive direction of kx and in the negative
        // direction of ky
        for (int ik = 1; ik <= std::min(mkxc - ikx, ish - 1); ++ik) {
            for (int jk = 1; jk <= std::min(iky - 1, ish - 1); ++jk) {
                sig = wf1 * sigft(ish + 1 + ik, ish + 1 - jk, ikm) +
                      wf2 * sigft(ish + 1 + ik, ish + 1 - jk, ikm + 1);
                cg = wf1 * cgft(ish + 1 + ik, ish + 1 - jk, ikm) +
                     wf2 * cgft(ish + 1 + ik, ish + 1 - jk, ikm + 1);

                u = uxft(ish + 1 + ik, ish + 1 - jk);
                v = uyft(ish + 1 + ik, ish + 1 - jk);

                cax = cg * kxl / k + u.real();
                cay = cg * kyl / k + v.real();

                ctb = ctb - 2.F * (sig + kxl * u.imag() + kyl * v.imag()) * w(iky - jk, ikx + ik) -
                      cax * dwdx(iky - jk, ikx + ik) - cay * dwdy(iky - jk, ikx + ik);
            }
        }

        // store the total source term
        arr(iky, ikx) = ctb;
    });

    // transform the scatterer back to frequency-direction space
    const float dkx = (q.kx(mkxc) - q.kx(1)) / static_cast<float>(mkxc - 1);
    const float dky = (q.ky(mkyc) - q.ky(1)) / static_cast<float>(mkyc - 1);

    // The spectrum's bins at once: on the host IS outer and ID inner, as in
    // SWAN.
    fortran::do_concurrent(1, mdc, 1, msc, [&](int id, int is) {
        // for each frequency and direction compute the corresponding wave
        // number vector ...
        const float kxl = kwave(is, 1) * spcdir(id, 2);
        const float kyl = kwave(is, 1) * spcdir(id, 3);

        // ... and subsequently the corresponding interpolation factors
        const float ikb = (kxl - q.kx(1)) / dkx;
        const float jkb = (kyl - q.ky(1)) / dky;

        bool outsid = false;

        int ik = 0;
        float wi2 = 0.F;
        if (ikb < 0.F) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
            outsid = true;
        } else if (ikb > static_cast<float>(mkxc - 1)) {
            outsid = true;
        } else if (!(ikb != static_cast<float>(mkxc - 1))) {
            ik = mkxc - 1;
            wi2 = 1.F;
        } else {
            ik = static_cast<int>(ikb);
            wi2 = ikb - static_cast<float>(ik);
            ik = ik + 1;
        }

        int jk = 0;
        float wj2 = 0.F;
        if (jkb < 0.F) {  // NOLINT(bugprone-branch-clone): SWAN's order of tests
            outsid = true;
        } else if (jkb > static_cast<float>(mkyc - 1)) {
            outsid = true;
        } else if (!(jkb != static_cast<float>(mkyc - 1))) {
            jk = mkyc - 1;
            wj2 = 1.F;
        } else {
            jk = static_cast<int>(jkb);
            wj2 = jkb - static_cast<float>(jk);
            jk = jk + 1;
        }

        float ctb = 0.F;
        if (outsid) {
            ctb = 0.F;
        } else {
            const float wi1 = 1.F - wi2;
            const float wj1 = 1.F - wj2;
            ctb = wi1 * wj1 * arr(jk, ik) + wi1 * wj2 * arr(jk + 1, ik) +
                  wi2 * wj1 * arr(jk, ik + 1) + wi2 * wj2 * arr(jk + 1, ik + 1);
        }

        // multiply with the inverse of Jacobian
        memqcm(id, is, kc) = ctb * kwave(is, 1) / cgo(is, 1);
    });
}

}  // namespace

void swqcscat(model::Modules& m, fortran::Io& io, float* memqcm_, const float* w_,
              const float* dwdx_, const float* dwdy_, const float* sigft_, const float* cgft_,
              const std::complex<float>* uxft_, const std::complex<float>* uyft_,
              const float* dep2_, const float* kwave_, const float* cgo_, const float* spcdir_,
              const float* spcsig_) {
    swqcscat_body(m, io, memqcm_, w_, dwdx_, dwdy_, sigft_, cgft_, uxft_, uyft_, dep2_, kwave_,
                  cgo_, spcdir_, spcsig_);
}

#if defined(__CUDACC__)
// Out of line: see qcsource_on_device (qcsource.cpp).
__attribute__((noinline)) __device__ void swqcscat(
    model::Sweep& m, fortran::Io& io, float* memqcm_, const float* w_, const float* dwdx_,
    const float* dwdy_, const float* sigft_, const float* cgft_, const std::complex<float>* uxft_,
    const std::complex<float>* uyft_, const float* dep2_, const float* kwave_, const float* cgo_,
    const float* spcdir_, const float* spcsig_) {
    swqcscat_body(m, io, memqcm_, w_, dwdx_, dwdy_, sigft_, cgft_, uxft_, uyft_, dep2_, kwave_,
                  cgo_, spcdir_, spcsig_);
}
#endif

}  // namespace barracuda::swan
