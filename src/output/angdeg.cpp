// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "output/angdeg.hpp"

#include "command/ocpmix.hpp"

namespace barracuda::swan {

float angdeg(model::Modules& m, fortran::Io& io, float radian) {
    static int ient = 0;
    strace(m, io, ient, "ANGDEG");
    return (radian * 180.F) / m.swcomm3.pi;
}

}  // namespace barracuda::swan
