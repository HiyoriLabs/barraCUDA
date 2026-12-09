#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINTRP (swanser.ftn): interpolates between the spectra fl1 and fl2 with
// weights w1 and w2, shifting each in direction and frequency towards the
// weighted mean so that the interpolated spectrum keeps a single peak.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sintrp(model::Modules& m, fortran::Io& io, float w1, float w2, const float* fl1_,
            const float* fl2_, float* fl_, const float* spcdir_, const float* spcsig_);

}  // namespace barracuda::swan
