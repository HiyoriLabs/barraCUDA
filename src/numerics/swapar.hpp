#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWAPAR (swancom5.ftn): the wave numbers kwave and group velocities cgo at
// the icmax points of the computational stencil, from the depths dep, and
// with mud (IMUD 1) the mud dissipation rates dmw, for a mud layer of
// thickness mudl or PMUD(1).

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void swapar(model::Sweep& m, fortran::Io& io, const float* dep_, const float* mudl_,
                         float* kwave_, float* cgo_, float* dmw_, const float* spcsig_);
BARRACUDA_SWEEP_HOST(swapar)

// The wave numbers kwave and group velocities cgo at the MSC frequencies of a
// point of depth deploc, as SWAPAR gives them at a point of the stencil:
// KSCIP1's, or -1 and 0 where the point is dry; with mud (IMUD 1), KSCIP2's
// from KSCIP1's for a layer of thickness dm, and the mud dissipation rates in
// dmw, 0 where the point is dry. n and nd take KSCIP1's and KSCIP2's other
// results, MSC each.
BARRACUDA_HD void wave_numbers(model::Sweep& m, fortran::Io& io, float deploc, float dm,
                               const float* spcsig_, float* kwave_, float* cgo_, float* n_,
                               float* nd_, float* dmw_);
BARRACUDA_SWEEP_HOST(wave_numbers)

// SWAPAR without mud, from wave_numbers' results at every compact grid point,
// kwaveg and cgog (MSC values for each point in turn): kwave and cgo get
// those of the points of the stencil, and dmw zero at the dry ones. A device
// gathers them so, rather than run KSCIP1 at each point of every stencil; it
// runs SWAPAR's TRACE and TEST output nowhere (backend/cuda/unsupported.cpp).
BARRACUDA_HD void swapar_gathered(const model::Swcomm3& c3, const float* dep_, const float* kwaveg_,
                                  const float* cgog_, float* kwave_, float* cgo_, float* dmw_);

// The old time level's group velocities that S&L reads on a device: in cgo1
// (MSC x MICMAX), at the stencil's points 2 to 5, those of cgog1 (MSC values
// for each compact grid point, wave_numbers' from the old depths), as SWAPAR
// on the old depths gives them there.
BARRACUDA_HD void old_group_velocities(const model::Swcomm3& c3, const float* cgog1_, float* cgo1_);

// With mud (IMUD 1), SWAPAR's dmw at the points of the stencil, from dmwg,
// wave_numbers' at every compact grid point (MSC values for each point in
// turn), which a device gathers so after swapar_gathered.
BARRACUDA_HD void dmw_gathered(const model::Swcomm3& c3, const float* dmwg_, float* dmw_);

#if defined(__CUDACC__)
// The device's kwaveg and cgog for swapar_gathered, the old depths' cgog1 for
// old_group_velocities, and with mud dmwg for dmw_gathered, which the CUDA
// backend fills for each SWCOMP (backend/cuda/wave_cache.hpp).
__device__ const float* device_kwaveg();
__device__ const float* device_cgog();
__device__ const float* device_cgo1g();
__device__ const float* device_dmwg();
#endif

}  // namespace barracuda::swan
