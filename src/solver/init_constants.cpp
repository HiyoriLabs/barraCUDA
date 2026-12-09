// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from m_constants.f90.

#include "solver/init_constants.hpp"

#include "mathlib/math.hpp"

namespace barracuda::swan {

void init_constants(model::Modules& m) {
    const model::Swcomm3& c3 = m.swcomm3;
    model::MConstants& k = m.m_constants;

    k.pih = 0.5F * c3.pi;
    k.dera = c3.pi / 180.F;
    k.rade = 180.F / c3.pi;

    k.expmin = -20.F;
    k.expmax = 20.F;

    k.sqrtg = math::sqrt(c3.grav);
    k.gsq = c3.grav * c3.grav;
    k.nu = 1.e-6F;
    k.d_air = c3.pwind(16);
    k.d_water = c3.pwind(17);

    k.trshdep = c3.depmin;
}

}  // namespace barracuda::swan
