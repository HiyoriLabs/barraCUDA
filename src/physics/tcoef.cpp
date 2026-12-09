// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/tcoef.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void tcoef(model::Modules& m, fortran::Io& io, float w1, float w2, float w12, float k1, float k2,
           float k12, float dep, float& r, float& s) {
    using fortran::powi;
    // QuadWave1D's optimisation parameters. A1 = 1 makes X**A1 just X.
    constexpr float a2 = 0.4F;
    constexpr float a3 = 5.5F;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "TCOEF");
    }

    r = 0.F;
    s = 1.F;
    if (w1 == 0.F || k1 == 0.F) {
        return;
    }

    const int itrf = static_cast<int>(m.swcomm3.ptriad(10));
    const float grav = m.swcomm3.grav;

    const float dep_2 = dep * dep;
    const float dep_3 = powi<3>(dep);

    const float b = 1.F / 15.F;
    const float b2 = 2.F * b;
    const float b3 = b + 1.F / 3.F;

    if (itrf == 1) {
        r = 0.75F * w1;
        s = -(dep * math::sqrt(grav * dep));
    } else if (itrf == 2) {
        // swancom4.f:3154: maxss, 1.E-20 the source.
        const float prod = fortran::sign(fortran::maxss(std::abs(k2 * k12), 1.E-20F), k2 * k12);
        const float klm = k2 + k12;
        r = (0.5F + ((w2 * w12) / ((grav * dep) * prod))) * (klm * klm);
        s = -(2.F / grav) * ((((grav * dep) * k1) + (((b2 * grav) * dep_3) * powi<3>(k1))) -
                             (((b3 * dep_2) * k1) * (w1 * w1)));
    } else if (itrf == 3 || itrf == 4) {
        const float klm = k2 + k12;
        const float wlm2 = (grav * klm) * math::tanh(klm * dep);

        const float fac1 = (std::abs(klm) * dep) * (std::abs(klm) / std::abs(k1));
        float fac2 = math::exp(-math::pow(fac1 / a3, a2));
        if (itrf == 3) {
            fac2 = 1.F;
        }

        // swancom4.f:3170: maxss, 1.E-20 the source.
        const float prod = fortran::sign(fortran::maxss(std::abs(w2 * w12), 1.E-20F), w2 * w12);
        r = -((((0.5F * fac2) * grav) / prod) *
              (((wlm2 * k2) * k12) + ((w1 * klm) * ((k2 * w12) + (k12 * w2))))) -
            (((0.5F * fac2) * wlm2) / grav) * ((w2 * w12) - (w1 * w1));
        s = ((w1 * w1) - wlm2) / (k1 - klm);
    }
}

}  // namespace barracuda::swan
