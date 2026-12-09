#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP1 (swancom3.ftn): the wind parameters at point KCGRD(1). From the
// wind (wx2, wy2 or U10 and WDIC) relative to the current (ux2, uy2), it
// sets the wind speed wind10 and direction thetaw, the wind sector
// idwmin..idwmax and the directions in it (anywnd). With IWIND 1 or 2 it
// sets fpm and the friction velocity ufric and converts wind10 to the
// first- and second-generation reference; with IWIND 3 and above it sets
// ufric and fpm from the drag formula IDRAG, which for IDRAG 3 depends on
// the directional spread of ac2 and for IDRAG 6 on the wind input genc0.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void windp1(model::Sweep& m, fortran::Io& io, float& wind10, float& thetaw,
                         int& idwmin, int& idwmax, float& fpm, float& ufric, const float* wx2_,
                         const float* wy2_, bool* anywnd_, const float* spcdir_, const float* ux2_,
                         const float* uy2_, const float* spcsig_, const float* ac2_,
                         const float* genc0_, const float* kwave_);
BARRACUDA_SWEEP_HOST(windp1)

}  // namespace barracuda::swan
