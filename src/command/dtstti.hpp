#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DTSTTI (ocpids.ftn): reads the time string timstr into dttime (year,
// month, day, hour, minute, second), in the coding iopt gives:
//   1  19870530.153000    ISO notation
//   2  30-May-87 15:30:00
//   3  05/30/87 15:30:00
//   4  15:30:00           the date is all zeros
//   5  87/05/30 15:30:00
//   6  8705301530         WAM, with no seconds
// Two-digit years before 30 are in the 21st century. An unreadable string,
// a wrong month name and a wrong option are reported.

#include <span>
#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void dtstti(model::Modules& m, fortran::Io& io, int iopt, std::string_view timstr,
            std::span<int, 6> dttime);

}  // namespace barracuda::swan
