#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLOK (swanout2.ftn): writes a block output request of type rtype (BLKP
// prints it with headings, BLKD and BLKL write the bare values) for the
// oqi(3) quantities ivtyp over the mxk by myk points of frame psname, each
// divided by its factor fac, or by a power of ten chosen from the
// quantity's range or values when the factor is not positive. A file whose
// name has the extension .mat is written in binary MATLAB format, and one
// with .raw holds the wave partitions instead. voq (mxk*myk, *) holds the
// quantities at the columns voqr gives; the printed ones are scaled in
// place. irq is the request's number. A unit oqi(1) of 0 has FOR open the
// request's file, and oqi(1) then holds its unit.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swblok(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const double* oqr_, const int* ivtyp_, const float* fac_, std::string_view psname,
            int mxk, int myk, int irq, const int* voqr_, float* voq_);

}  // namespace barracuda::swan
