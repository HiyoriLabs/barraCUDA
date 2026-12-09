// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "kinematics/kscip1.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

#ifndef __CUDA_ARCH__
namespace {
int entries = 0;
}  // namespace

int& detail::kscip1_entries() {
    return entries;
}
#endif

BARRACUDA_HD void kscip1(model::Sweep& m, fortran::Io& io, int mmt, const float* sig_, float d,
                         float* k_, float* cg_, float* n_, float* nd_) {
    using fortran::powi;
#ifdef __CUDA_ARCH__
    static int ient = 0;
#else
    int& ient = entries;
#endif
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "KSCIP1");
    }
    const fortran::ArrayView<const float, 1> sig(sig_, {mmt});
    const fortran::ArrayView<float, 1> k(k_, {mmt});
    const fortran::ArrayView<float, 1> cg(cg_, {mmt});
    const fortran::ArrayView<float, 1> n(n_, {mmt});
    const fortran::ArrayView<float, 1> nd(nd_, {mmt});
    const float grav = m.swcomm3.grav;

    const float rootdg = math::sqrt(d / grav);
    const float wgd = rootdg * grav;
    fortran::do_concurrent(1, mmt, [&](int is) {
        const float snd = sig(is) * rootdg;
        if (snd >= 2.5F) {
            k(is) = (sig(is) * sig(is)) / grav;
            cg(is) = (0.5F * grav) / sig(is);
            n(is) = 0.5F;
            nd(is) = 0.F;
        } else if (snd < 1.E-6F) {
            k(is) = snd / d;
            cg(is) = wgd;
            n(is) = 1.F;
            nd(is) = 0.F;
        } else {
            const float snd2 = snd * snd;
            const float c = math::sqrt(
                (grav * d) / (snd2 + 1.F / ((((1.F + 0.666F * snd2) + 0.445F * (snd2 * snd2)) -
                                             0.105F * powi<3>(snd2)) +
                                            0.272F * powi<4>(snd2))));
            k(is) = sig(is) / c;
            const float knd = k(is) * d;
            const float fac1 = (2.F * knd) / math::sinh(2.F * knd);
            n(is) = 0.5F * (1.F + fac1);
            cg(is) = n(is) * c;
            float fac2 = snd2 / knd;
            const float fac3 = (2.F * fac2) / (1.F + fac2 * fac2);
            fac2 = -((k(is) * (2.F * n(is) - 1.F)) / ((2.F * d) * n(is)));
            nd(is) = fac1 * (((0.5F / d) - (k(is) / fac3)) + fac2 * ((0.5F / k(is)) - (d / fac3)));
        }
    });
}

}  // namespace barracuda::swan
