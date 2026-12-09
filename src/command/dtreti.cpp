// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/dtreti.hpp"

#include <array>

#include "command/dtstti.hpp"
#include "command/dttime.hpp"

namespace barracuda::swan {

void dtreti(model::Modules& m, fortran::Io& io, std::string_view tstrng, int iopt, double& timesc) {
    // SWAN leaves the elements DTSTTI does not set undefined: all of them
    // after a wrong option, and the ones after an unreadable field.
    std::array<int, 6> itime{};
    dtstti(m, io, iopt, tstrng, itime);
    const float rtmp = dttime(m, io, itime);
    timesc = static_cast<double>(rtmp);
}

}  // namespace barracuda::swan
