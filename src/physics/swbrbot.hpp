#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBRBOT (SwanBraggScat.f90): the mean depth dpmean and the bed elevation
// spectrum fb (module SwanBraggScat) at each point of the computational grid,
// from the depths of the first input grid in a region of PBRAG(1) by
// PBRAG(1) points around it. The spectrum is the user's, botspc, if the
// BRAGG command read one; otherwise it is the spectrum of the depths less
// their bilinear fit (FIT2), by FFTPACK's complex FFT. Allocates dpmean and fb
// if they are not.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swbrbot(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
