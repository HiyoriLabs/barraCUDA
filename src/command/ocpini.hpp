#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// OCPINI (ocpids.ftn): reads the file units, file names and characters the
// command reader uses from the initialisation file inifil, or takes the
// defaults when there is none, and writes the file anew when it is older
// than version 4. Then it opens the print file, which starts with the time
// the clock gives, the test file and the screen file, and, with lread, the
// command file, which RDINIT starts reading. inerr becomes 950 when the
// initialisation file cannot be opened, 930 when it cannot be read, 935
// when its version is wrong, 920 when the print file cannot be opened, and
// 0 otherwise.

#include <string_view>

#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void ocpini(model::Modules& m, fortran::Io& io, const Clock& clock, std::string_view inifil,
            bool lread, int& inerr);

}  // namespace barracuda::swan
