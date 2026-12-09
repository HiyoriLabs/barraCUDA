// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/dttiwr.hpp"

#include <array>

#include "command/dtinti.hpp"
#include "command/dttist.hpp"

namespace barracuda::swan {

fortran::Character<18> dttiwr(model::Modules& m, fortran::Io& io, int iopt, double timesc) {
    std::array<int, 6> itime{};
    dtinti(m, timesc, itime);
    fortran::Character<24> tstrng;
    dttist(m, io, iopt, tstrng, itime);
    return {tstrng.substr(1, 18)};
}

}  // namespace barracuda::swan
