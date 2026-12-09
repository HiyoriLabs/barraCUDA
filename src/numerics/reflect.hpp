#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REFLECT (swanser.ftn): adds to REFLSO the action that the obstacle side
// from corner 3 to corner 4 reflects back to grid point 1 across link
// ILINK, specular or scattered over neighbouring directions, with a
// coefficient REF0 that may vary with frequency. REFLTST becomes false
// where reflection and transmission together exceed one.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

#if defined(__CUDACC__)
BARRACUDA_HD void reflect(model::Sweep& m, fortran::Io& io, const float* ac2_, float* reflso_,
                          float x1, float y1, float x2, float y2, float x3, float y3, float x4,
                          float y4, const float* cax_, const float* cay_, const float* rdx_,
                          const float* rdy_, int ilink, float& ref0, int lrefdiff, float pown,
                          const bool* anybin_, int lrfrd, const float* spcsig_,
                          const float* spcdir_, float fd1, float fd2, float fd3, float fd4,
                          const float* obredf_, bool& refltst);
#endif
// The overload that host code calls with the whole module state, out of
// line as before the routine ran on the device. It runs the routine on the
// module state itself, copying no Sweep.
void reflect(model::Modules& m, fortran::Io& io, const float* ac2_, float* reflso_, float x1,
             float y1, float x2, float y2, float x3, float y3, float x4, float y4,
             const float* cax_, const float* cay_, const float* rdx_, const float* rdy_, int ilink,
             float& ref0, int lrefdiff, float pown, const bool* anybin_, int lrfrd,
             const float* spcsig_, const float* spcdir_, float fd1, float fd2, float fd3, float fd4,
             const float* obredf_, bool& refltst);

}  // namespace barracuda::swan
