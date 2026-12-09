#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

// The point where depth DP crosses the ray from (XP1,YP1) to (XP2,YP2): 1 and
// the point in XX, YY if there is one, otherwise 0.
int siray(model::Modules& m, fortran::Io& io, float dp, float xp1, float yp1, float xp2, float yp2,
          float& xx, float& yy, bool botdep, const float* botlev_, const float* watlev_);

}  // namespace barracuda::swan
