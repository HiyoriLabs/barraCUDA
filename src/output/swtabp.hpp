#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWTABP (swanout2.ftn): writes table output of request type rtype (TABP,
// TABI, TABD, TABS or TABT) for the oqi(3) quantities ivtyp at the mip
// points of point set psname, from voq (mip, *) at the columns voqr gives,
// with the table's heading when the unit, oqi(1), is the print file or not
// yet open. In a parallel run only the points of this node, by ionod.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swtabp(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const int* ivtyp_, std::string_view psname, int mip, const int* voqr_,
            const float* voq_, const int* ionod_);

}  // namespace barracuda::swan
