// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom2.f.

#include "physics/sturbv.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// STURBV for the module type M: model::Sweep in the sweep on both backends, and
// model::Modules for host code, which then copies no Sweep. nvcc makes no
// device code of the host's instance, whose calls of host code it needn't
// check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD void sturbv_body(M& m, fortran::Io& io, const float* turbv2_, const float* dep2_,
                              float* imatda_, const int* idcmin_, const int* idcmax_, int isstop,
                              const float* kwave_, float* dissc1_, float* plturb_) {
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const auto sigpow = fortran::view(m.m_wcap.sigpow);
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 2> kwave(kwave_, {msc, c3.icmax});
    const fortran::ArrayView<float, 3> dissc1(dissc1_, {mdc, msc, model::Swcomm3::mdisp});
    const fortran::ArrayView<const float, 1> turbv2(turbv2_, {c3.mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {c3.mcgrd});
    const fortran::ArrayView<float, 3> plturb(plturb_, {mdc, msc, c4.nptst});
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "STURBV");
    }

    const float viscloc = turbv2(c3.kcgrd(1));

    if (c4.testfl && m.ocpcomm4.itest >= 60) {
        io.write(m.ocpcomm4.prtest, "( 'test STURBV, point ', 2I3, 3X, 2E12.4)")
            << c3.ixcgrd(1) - 1 << c3.iycgrd(1) - 1 << viscloc << c3.pturbv(1);
    }

    if (viscloc > 0.F) {
        if (c3.iturbv == 1) {
            // The frequencies at once, each adding to its own bins.
            fortran::do_concurrent(1, isstop, [&](int is) {
                const float xkd = kwave(is, 1) * dep2(c3.kcgrd(1));
                // swancom2.f:1164: gfortran evaluates the two MIN(30.,XKD) once, as
                // minss with XKD the source.
                const float coshkd = math::cosh(fortran::minss(30.F, xkd));
                const float cvisc =
                    ((((c3.pturbv(1) * viscloc) * kwave(is, 1)) * sigpow(is, 2)) / c3.grav) *
                    (math::tanh(fortran::minss(30.F, xkd)) - (xkd / (coshkd * coshkd)));
                for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                    const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;

                    imatda(id, is) = imatda(id, is) + cvisc;
                    if (c4.testfl) {
                        plturb(id, is, c4.iptst) = -1.F * cvisc;
                    }
                    if constexpr (model::kRecordAdddis) {
                        dissc1(id, is, 6) = dissc1(id, is, 6) + cvisc;
                    }
                }
            });
        }
    }
}

}  // namespace

#if defined(__CUDACC__)
BARRACUDA_HD void sturbv(model::Sweep& m, fortran::Io& io, const float* turbv2_, const float* dep2_,
                         float* imatda_, const int* idcmin_, const int* idcmax_, int isstop,
                         const float* kwave_, float* dissc1_, float* plturb_) {
    sturbv_body(m, io, turbv2_, dep2_, imatda_, idcmin_, idcmax_, isstop, kwave_, dissc1_, plturb_);
}
#endif

void sturbv(model::Modules& m, fortran::Io& io, const float* turbv2_, const float* dep2_,
            float* imatda_, const int* idcmin_, const int* idcmax_, int isstop, const float* kwave_,
            float* dissc1_, float* plturb_) {
    sturbv_body(m, io, turbv2_, dep2_, imatda_, idcmin_, idcmax_, isstop, kwave_, dissc1_, plturb_);
}

}  // namespace barracuda::swan
