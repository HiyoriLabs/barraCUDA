#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The Wigner distribution at one point of a wave number grid, as SWQCWIG,
// SwanGradWig and SWQCSURF (SwanQCM.ftn90) each compute it with the same
// statements: the action density ac2(MDC,MSC) of one grid point at depth dp,
// interpolated bilinearly to the relative frequency and direction of the wave
// number (kxv, kyv), times the Jacobian cg/k. It is zero at k = 0 and outside
// the spectral grid. M is model::Modules, or model::Sweep in the sweep.

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

template <typename M>
BARRACUDA_HD float qc_wigner(const M& m, float kxv, float kyv, float dp, const float* ac2_,
                             const float* spcdir_, const float* spcsig_) {
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<const float, 2> ac2(ac2_, {mdc, msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});

    bool outsid = false;

    // calculate absolute wave number, frequency, direction and group velocity
    // in wave number space
    float k = math::sqrt(kxv * kxv + kyv * kyv);
    float sig = 0.F;
    float dir = 0.F;
    float cg = 0.F;
    if (k > 0.F) {
        sig = math::sqrt(k * c3.grav * math::tanh(k * dp));
        dir = math::atan2(kyv, kxv);
        cg = (sig / k) * 0.5F * (1.F + 2.F * k * dp / (math::sinh(2.F * k * dp)));
    } else {
        k = 1.F;
        sig = spcsig(1);
        dir = spcdir(1, 1);
        cg = 0.F;
        outsid = true;
    }

    // interpolate action density to given frequency and direction
    // (frequencies are logarithmically distributed)
    const float ikb = math::log(sig / spcsig(1)) / c3.frintf;

    int ik = 0;
    float wi2 = 0.F;
    if (ikb < 0.F) {
        outsid = true;
    } else if (ikb > static_cast<float>(msc - 1)) {
        outsid = true;
    } else if (!(ikb != static_cast<float>(msc - 1))) {
        ik = msc - 1;
        wi2 = 1.F;
    } else {
        ik = static_cast<int>(ikb);
        wi2 = ikb - static_cast<float>(ik);
        ik = ik + 1;
    }

    const float jkb = (dir - spcdir(1, 1)) / c3.ddir;

    int jk = 0;
    float wj2 = 0.F;
    if (jkb < 0.F) {
        outsid = true;
    } else if (jkb > static_cast<float>(mdc - 1)) {
        outsid = true;
    } else if (!(jkb != static_cast<float>(mdc - 1))) {
        jk = mdc - 1;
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
        ctb = wi1 * wj1 * ac2(jk, ik) + wi1 * wj2 * ac2(jk + 1, ik) + wi2 * wj1 * ac2(jk, ik + 1) +
              wi2 * wj2 * ac2(jk + 1, ik + 1);
    }

    // multiply with the Jacobian
    return ctb * cg / k;
}

}  // namespace barracuda::swan
