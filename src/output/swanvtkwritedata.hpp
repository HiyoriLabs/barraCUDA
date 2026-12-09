#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKWriteData (SwanVTKWriteData.ftn90): writes the appended data of a
// VTK file to unit uvtk, connected for unformatted stream access, after the
// header SwanVTKWriteHeader wrote, and ends the file. Each block of data
// starts with its length in bytes: the nvar quantities ivtyp, each a column
// voqr(ivtyp) of data (mxk*myk, *), vectors with two columns and a third
// component of zero, at the lenp points of the mxk by myk output points that
// lie in this process's subdomain (ionod), then their coordinates, columns
// voqr(1) and voqr(2), and on an unstructured grid (pstype U) the
// connectivity, offsets and types of the cells.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanvtkwritedata(model::Modules& m, fortran::Io& io, int uvtk, std::string_view pstype,
                      int nvar, const int* ivtyp_, const int* voqr_, const float* data_, int lenp,
                      int mxk, int myk, const int* ionod_);

}  // namespace barracuda::swan
