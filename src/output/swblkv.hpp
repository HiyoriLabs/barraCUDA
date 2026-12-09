#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLKV (swanout2.ftn): writes a block output request to a VTK file: a
// structured grid (.vts) for a frame (pstype F or H) of mxk by myk points,
// or an unstructured one (.vtu) for the computational mesh (U). The file is
// named after the request's, oqi(2), whose extension starts .VT or .vt.
// When the request has a collection file, its time step's file goes in the
// request's directory with the step's number in its name, and the
// collection gains a data set at the time oqr(1) - oqr(2). voq (mxk*myk, *)
// holds the oqi(3) quantities ivtyp at the columns voqr gives; ionod gives
// the parallel node of each point. A parallel run also writes a parallel
// VTK file, which names each node's file.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swblkv(model::Modules& m, fortran::Io& io, const int* oqi_, const double* oqr_,
            const int* ivtyp_, int mxk, int myk, const int* voqr_, const float* voq_,
            std::string_view pstype, std::string_view psname, const int* ionod_);

}  // namespace barracuda::swan
