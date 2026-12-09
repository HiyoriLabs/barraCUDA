#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SACCUR (swancom1.ftn): the convergence check by relative and absolute
// changes. Moves the significant wave height and mean frequency of the last
// iteration to hsacc1 and sacc1 at the wet points of rows i1myc..i2myc,
// computes this iteration's into hsacc2 and sacc2, with their changes delhs
// and deltm, and sets accur to the percentage of wet points whose wave
// height and period have converged.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "solver/convergence.hpp"

namespace barracuda::swan {

void saccur(model::Modules& m, fortran::Io& io, const float* dep2_, const int* kgrpnt_,
            const int* xytst_, const float* ac2_, const float* spcsig_, float& accur,
            float* hsacc1_, float* hsacc2_, float* sacc1_, float* sacc2_, float* delhs_,
            float* deltm_, int i1myc, int i2myc);

// SACCUR's four loops for a backend that runs the per-point ones at every
// point at once: saccur_keep at every point, then saccur_moments, then
// saccur_sums and saccur_means, then saccur_converged, then saccur_accuracy
// with the count. Each per-point step reads and writes that point's values
// only; saccur_sums adds over all points in SWAN's order.

// The first loop at point indx: the last iteration's wave height and mean
// frequency.
BARRACUDA_HD void saccur_keep(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                              int indx);

// The second: this iteration's, from AC2.
BARRACUDA_HD void saccur_moments(const model::Swcomm3& c3, const Convergence& c, const float* dep2_,
                                 const float* spcsig_, const float* ac2_, int indx);

// The wave heights and mean frequencies of the wet points, added up, and how
// many points there are.
struct SaccurSums {
    float hsmn2 = 0.F;
    float smn2 = 0.F;
    int nindx = 0;
};

// The third loop, over the points of r in SWAN's order: the sums.
BARRACUDA_HD SaccurSums saccur_sums(const model::Swcomm3& c3, const Convergence& c,
                                    const float* dep2_, const int* kgrpnt_,
                                    const CriterionRange& r);

// The means over all subdomains, from each one's sums: the mean wave height
// and mean frequency, and the number of wet points.
SaccurSums saccur_means(model::Modules& m, fortran::Io& io, const SaccurSums& sums);

// The changes that the fourth loop's test output writes. At a dry point it
// writes those of the last wet point, as SWAN keeps them.
struct SaccurChanges {
    bool lhead = true;
    float tmrel = 0.F;
    float tmabs = 0.F;
    float tmoval = 0.F;
    float hsrel = 0.F;
    float hsabs = 0.F;
    float hsoval = 0.F;
};

// The fourth loop, at grid point (ix, iy), whose index is indx, with the
// means of saccur_means: the changes, in delhs and deltm, and whether the
// iteration has converged there, with SACCUR's test output.
BARRACUDA_HD bool saccur_converged(model::Sweep& m, fortran::Io& io, const Convergence& c,
                                   const float* dep2_, float* delhs_, float* deltm_,
                                   const int* xytst_, int ix, int iy, int indx,
                                   const SaccurSums& means, SaccurChanges& changes);

// The first two loops at the occurrences of one index, indx, which SWAN's
// loops meet at that many points (swstpc_occurrences): all its keeps, which
// give one state, then all its moments, which do too. Only a device runs
// these two.
#if defined(__CUDACC__)
BARRACUDA_HD void saccur_occurrences_moments(const model::Swcomm3& c3, const Convergence& c,
                                             const float* dep2_, const float* spcsig_,
                                             const float* ac2_, int indx, int occurrences);

// The fourth loop at them, each of which reads the same values and writes the
// same changes: the number of them that converge. Test points, the only use
// of a point's coordinates, don't run with this.
BARRACUDA_HD int saccur_occurrences_converged(model::Sweep& m, fortran::Io& io,
                                              const Convergence& c, const float* dep2_,
                                              float* delhs_, float* deltm_, const int* xytst_,
                                              int indx, const SaccurSums& means, int occurrences);
#endif

// ACCUR, from the number of converged points and of wet points.
float saccur_accuracy(model::Modules& m, fortran::Io& io, int iaccur, int nindx);

}  // namespace barracuda::swan
