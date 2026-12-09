#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// tukeywin (SwanQCM.ftn90): multiplies the n by n field a by a tapered
// cosine (Tukey) window with taper 0.2 in each direction, scaled to 1 in the
// middle, so that it goes smoothly to zero at its edges before a Fourier
// transform.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

void tukeywin(model::Modules& m, fortran::Io& io, double* a_, int n);
#if defined(__CUDACC__)
// From the sweep, where QCSOURCE transforms the modulations: the same, the
// lanes of the warp sharing out each row's elements.
BARRACUDA_HD void tukeywin(model::Sweep& m, fortran::Io& io, double* a_, int n);
#endif

}  // namespace barracuda::swan
