#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP2 (swancom3.ftn): the wind-sea energy etotw at point KCGRD(1) for
// the first-generation wind input with IWIND 2. It sums the action over the
// directions idwmin..idwmax of the wind sector, from the first frequency
// above 0.7 fpm (that bin weighted by the part above), adds the diagnostic
// tail and sets etotw. sigpkd and wind10 are unused.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void windp2(model::Sweep& m, fortran::Io& io, int idwmin, int idwmax, float sigpkd,
                         float fpm, float& etotw, const float* ac2_, const float* spcsig_,
                         float wind10);
BARRACUDA_SWEEP_HOST(windp2)

}  // namespace barracuda::swan
