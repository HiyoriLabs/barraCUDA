#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTRETI (ocpmix.ftn): the time string tstrng, in the coding iopt gives
// (see DTSTTI), as seconds after 0:00 of the reference day (see DTTIME).

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void dtreti(model::Modules& m, fortran::Io& io, std::string_view tstrng, int iopt, double& timesc);

}  // namespace barracuda::swan
