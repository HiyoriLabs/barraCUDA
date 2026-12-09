#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKWriteHeader (SwanVTKWriteHeader.ftn90): writes the XML header of a
// VTK file to unit uvtk, connected for unformatted stream access, up to the
// underscore that starts its appended data. The header gives the extent
// mxkf-1 to mxkl-1 by mykf-1 to mykl-1 of a structured output grid (pstype
// F or H), or the vertices and cells of an unstructured one (U), and the
// offsets in the appended data of the nvar quantities ivtyp, of the
// coordinates and, on an unstructured grid, of the cells.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanvtkwriteheader(model::Modules& m, fortran::Io& io, int uvtk, std::string_view pstype,
                        int nvar, const int* ivtyp_, int mxkf, int mxkl, int mykf, int mykl);

}  // namespace barracuda::swan
