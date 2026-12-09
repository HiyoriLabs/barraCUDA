#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// HJLIM (swancom1.ftn): limits the change of the action density at the
// current point between two iterations by the limiter of Hersbach and
// Janssen (1999), which grows with the friction velocity ustar (at least
// that of a fully developed sea) and the time step DT. Decreases are limited
// only where the fraction of breaking waves qb_loc is below PNUMS(28). Each
// limited bin adds one to nflim and lowers islmin to its frequency index.
// cgo is not used.

#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void hjlim(model::Sweep& m, float* ac2_, const float* ac2old_, const float* cgo_,
                        const float* kwave_, const float* spcsig_, const bool* anybin_,
                        int* islmin_, int* nflim_, float qb_loc, const float* ustar_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void hjlim(model::Modules& m, float* ac2_, const float* ac2old_, const float* cgo_,
           const float* kwave_, const float* spcsig_, const bool* anybin_, int* islmin_,
           int* nflim_, float qb_loc, const float* ustar_);

}  // namespace barracuda::swan
