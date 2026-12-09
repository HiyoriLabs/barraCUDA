#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The module arrays that the sweep's template bodies read on the device
// through the accessors of model/sweep_arrays.hpp, and the backend's arrays of
// the quasi-coherent model.

#include "model/sweep_arrays.hpp"

namespace barracuda::backend::cuda {

// Gives arrays, views of arrays on the device, to the normal image's next
// launches of the sweep. The diagnostic image's and the mesh image's are
// their own, which their barracuda_set_sweep_arrays sets.
void set_sweep_arrays(const model::SweepArrays& arrays);

}  // namespace barracuda::backend::cuda
