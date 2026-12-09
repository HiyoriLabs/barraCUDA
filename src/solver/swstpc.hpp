#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSTPC (swancom1.ftn): the curvature-based convergence check. Updates the
// significant wave height and mean frequency of the last three iterations at
// the wet points of rows i1myc..i2myc, with their changes delhs and deltm,
// and sets accur to the percentage of wet points that have converged in wave
// height and period, rounded up to two decimals.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "solver/convergence.hpp"

namespace barracuda::swan {

void swstpc(model::Modules& m, fortran::Io& io, float* hsacc0_, float* hsacc1_, float* hsacc2_,
            float* sacc0_, float* sacc1_, float* sacc2_, float* hsdifc_, float* tmdifc_,
            float* delhs_, float* deltm_, const float* dep2_, float& accur, int i1myc, int i2myc);

// SWSTPC's three loops one point at a time, for a backend that runs each
// loop at every point at once: swstpc_keep at every point, then
// swstpc_moments, then swstpc_converged, then swstpc_accuracy with the
// counts. Each point's steps read and write that point's values only.

// The first loop at point indx: the last iterations' wave heights and mean
// frequencies move back one iteration. Whether indx is wet.
BARRACUDA_HD bool swstpc_keep(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                              int indx);

// The second: this iteration's, from AC2. -1 where the quasi-coherent model
// finds a negative variance, which takes indx out of the wet points, else 0.
BARRACUDA_HD int swstpc_moments(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                                const float* spcsig_, const float* ac2_, int indx);

// The third, at grid point (ix, iy), whose index is indx: the changes, in
// delhs and deltm, and whether the iteration has converged there. At a test
// point it also writes the changes on PRINT, after a heading while lhead.
BARRACUDA_HD bool swstpc_converged(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                   const float* dep2_, float* delhs_, float* deltm_,
                                   const int* xytst_, int ix, int iy, int indx, bool& lhead);

// The three loops at the occurrences of one index, indx, which SWAN's loops
// meet at that many points: all its keeps, then all its moments, then all its
// convergence checks. The exception points all have the dummy grid point's
// index, 1, which is wet below DEPMIN -1.
//
// A keep's state settles after two occurrences, and moments gives the same
// values every time. A convergence check reads the changes that the previous
// one wrote, and repeats its second result from then on. So two occurrences
// of each step give SWAN's state, and the counts scale with occurrences. Test
// points, the checks' only use of a point's coordinates, don't run with this.
// Only a device runs it.
#if defined(__CUDACC__)
struct Occurrences {
    int wet = 0;
    int converged = 0;
};
BARRACUDA_HD Occurrences swstpc_occurrences(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                            const float* dep2_, const float* spcsig_,
                                            const float* ac2_, float* delhs_, float* deltm_,
                                            const int* xytst_, int indx, int occurrences);
#endif

// ACCUR, from the numbers of converged and of wet points.
float swstpc_accuracy(model::Modules& m, fortran::Io& io, int iaccur, int wetgrd);

}  // namespace barracuda::swan
