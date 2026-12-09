#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKPDataSets (SwanVTKPDataSets.ftn90): writes the parallel VTK file of
// a parallel run's block output to unit upvt: its quantities ivtyp, and a
// piece for each process's VTK file, named after vtkfile with the process's
// number in place of _001. On a structured output grid (pstype F or H) of
// mxk by myk points, each piece gives its extent from iarr (4, 0:NPROC-1),
// the first and last indices in x and y of each process's part of the grid,
// which must abut in one direction. A collection file (upvd above 0) puts
// each process's files in a directory of its own. psname names the frame in
// the messages.

#include <string_view>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swanvtkpdatasets(model::Modules& m, fortran::Io& io, int upvt, std::string_view pstype,
                      int nvar, const int* ivtyp_, int mxk, int myk,
                      const fortran::Character<model::Ocpcomm2::lenfnm>& vtkfile, int upvd,
                      std::string_view psname, const int* iarr_);

}  // namespace barracuda::swan
