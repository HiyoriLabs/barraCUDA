#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWSPEC (swanout2.ftn): writes the spectra of request type rtype at the mip
// points of an output point set to unit oqi(1) in SWAN's standard spectral
// file format: 2-D spectra by WRSPEC when rtype(4:4) is C, otherwise per
// frequency the density, mean direction and spread; of absolute frequency
// for SPEC and SPE1, of relative frequency otherwise, as for NESTOUT (SPRC).
// The heading comes only with a unit not yet open, oqi(1) = 0. NODATA marks
// the points that are dry, without depth or off the grid. ac2, dep2, kgrpnt
// and cross are as SWCMSP takes them; voq (mip, *) holds the points'
// quantities at the columns voqr gives. In a parallel run only the points
// of this node, by ionod, get a spectrum.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swspec(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const double* oqr_, int mip, const int* voqr_, const float* voq_, const float* ac2_,
            float* acloc_, const float* spcsig_, const float* spcdir_, const float* dep2_,
            const int* kgrpnt_, const bool* cross_, const int* ionod_);

}  // namespace barracuda::swan
