// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanprog.ftn, PROGRAM SWAN.

#include "program/program.hpp"

#include "command/ocpmix.hpp"
#include "fortran/stop.hpp"
#include "program/swexitmpi.hpp"
#include "program/swinitmpi.hpp"
#include "program/swmain.hpp"

namespace barracuda::swan {

int program(model::Modules& m, fortran::Io& io, const Clock& clock, const Solver& solver) {
    try {
        swinitmpi(m);
        if (!stpnow(m, io)) {
            swmain(m, io, clock, solver);
        }
        // 999 CONTINUE
        swexitmpi();
    } catch (const fortran::Stop& stop) {
        return fortran::report_stop(stop);
    }
    return 0;
}

}  // namespace barracuda::swan
