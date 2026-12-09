#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SINPGR (swanpre1.ftn): reads the rest of an INPGRID command, the input grid
// igrid1 (and igrid2 with it, for the second component of a vector field):
// its type, regular, curvilinear or unstructured, with its location and
// meshes, the exception value, and the times of a nonstationary field. A
// structured grid becomes the frame snameg in the list of point sets.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void sinpgr(model::Modules& m, fortran::Io& io, int igrid1, int igrid2, std::string_view snameg);

}  // namespace barracuda::swan
