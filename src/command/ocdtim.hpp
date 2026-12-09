#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// OCDTIM (ocpids.ftn): the date and time of the clock, as prctim (year,
// month, day, hour, minute, second).

#include <span>

#include "command/clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void ocdtim(model::Modules& m, fortran::Io& io, const Clock& clock, std::span<int, 6> prctim);

}  // namespace barracuda::swan
