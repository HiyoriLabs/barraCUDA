#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBIDW (swancom4.ftn): the biphase bip, before scaling with the Ursell
// number, from lookup tables of the bottom slope in the mean wave direction
// and the peak period (De Wit, 2022).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// Whether SWBIDW reads outside its tables, where SWAN is undefined: at a
// bottom slope ddds of exactly the last node of its table, 0.5, or a peak
// period tp of exactly the last of its, 12 s, or at either NaN, MINLOC finds
// no node above the value, and the interpolation reads the node before the
// first. A device stops there; the host keeps SWAN's statements.
BARRACUDA_HD constexpr bool swbidw_outside_tables(float ddds, float tp) {
    return !(ddds < 0.5F || ddds > 0.5F) || !(tp < 12.F || tp > 12.F);
}

#if defined(__CUDACC__)
BARRACUDA_HD void swbidw(model::Sweep& m, fortran::Io& io, float& bip, const float* ac2_,
                         const float* spcsig_, const float* rdx_, const float* rdy_,
                         const float* botlv_, const float* ecos_, const float* esin_);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device, so that its callers' calls
// through BARRACUDA_HOST_VIA_MODULES stay as they were. It runs the routine on
// the module state itself, copying no Sweep.
void swbidw(model::Modules& m, fortran::Io& io, float& bip, const float* ac2_, const float* spcsig_,
            const float* rdx_, const float* rdy_, const float* botlv_, const float* ecos_,
            const float* esin_);

}  // namespace barracuda::swan
