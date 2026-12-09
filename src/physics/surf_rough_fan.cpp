// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SdsBabanin.f90.

#include "physics/surf_rough_fan.hpp"

#include <cmath>

#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

BARRACUDA_HD void surf_rough_fan(float fpi, float u, float& ust, float& cd) {
    using fortran::powi;
    constexpr float g = 9.8F;
    constexpr float capa = 0.4F;
    constexpr float pii = 3.141517F;

    // Drag coefficient from the wind speed alone.
    float cdftn = 0.F;
    if (u <= 0.F) {
        cdftn = 0.000001F;  // SWAN also sets Z0FTN, which it does not use.
    } else if (u <= 12.5F) {
        const float z0ftn = (0.0185F / g) * powi<2>((0.001F * u) * u + 0.028F * u);
        cdftn = (0.4F * 0.4F) * powi<-2>(math::log(10.F / z0ftn));
    } else {
        const float z0ftn = (0.085F * u - 0.58F) * 0.001F;
        cdftn = (0.4F * 0.4F) * powi<-2>(math::log(10.F / z0ftn));
    }

    // SWAN reads UST here although it is INTENT(OUT), so this sees the
    // caller's value. Both branches below overwrite it.
    if (ust <= 0.F) {
        ust = math::sqrt(cdftn) * u;
    }

    // Phase velocity at the peak.
    const float cpeak = math::sqrt((g * g) / powi<2>((2.F * pii) * fpi));

    if (u <= 0.F) {
        cd = 0.000001F;
        ust = 0.000001F;
        return;
    }

    // Newton iteration for UST, from the drag of the wind speed alone.
    float x = math::sqrt(cdftn) * u;
    float zch = 0.F;
    for (int i = 1; i <= 5; ++i) {
        const float wage = cpeak / x;

        // Charnock coefficient from the wave age.
        const float xx1 = 100.0F;
        const float slope = 0.15F * (u / 12.5F);
        zch = (0.023F / math::pow(xx1, slope)) * math::pow(wage, slope);

        const float fx = (x / capa) * math::log((10.F * g) / ((x * x) * zch)) - u;
        if (std::abs(fx) >= 0.001F) {
            x = x - ((x / capa) * math::log((10.F * g) / ((x * x) * zch)) - u) /
                        ((1.F / capa) * (math::log((10.F * g) / ((x * x) * zch)) - 2.F));
        } else {
            ust = x;
        }
    }

    // Roughness length and drag coefficient.
    ust = x;
    float z0 = ((ust * ust) * zch) / g;
    if (z0 < 0.00001F) {
        z0 = 0.00001F;
    }
    cd = powi<-2>((1.F / capa) * math::log(10.F / z0));
}

}  // namespace barracuda::swan
