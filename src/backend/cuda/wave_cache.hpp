#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The wave numbers and group velocities at every compact grid point, and with
// mud the mud's dissipation rates, which SWOMPU gathers on a device for the
// points of its stencil (swan::swapar_gathered, swan::dmw_gathered). They
// depend only on the depths and the layers of mud, which change during a
// SWCOMP only where set-up changes the depths, after the sweeps of an
// iteration.

#include "fortran/io.hpp"
#include "model/sweep.hpp"

namespace barracuda::backend::cuda {

// Fills kwaveg and cgog, MSC values for each of the MCGRD compact grid points
// on the device, and with mud (IMUD 1) dmwg too, with swan::wave_numbers, from
// the depths dep, the layers of mud mudl, which only VARMUD reads, and the
// frequencies spcsig on the device and with m, a module state on the device.
void fill_wave_cache(model::Sweep* m, fortran::Io* io, const model::Swcomm3& c3, const float* dep,
                     const float* mudl, const float* spcsig, float* kwaveg, float* cgog,
                     float* dmwg);

// Gives kwaveg and cgog, cgo1g, the old depths' group velocities, which S&L
// reads (swan::old_group_velocities), and dmwg to the sweep's next launches.
void set_wave_cache(const float* kwaveg, const float* cgog, const float* cgo1g, const float* dmwg);

}  // namespace barracuda::backend::cuda
