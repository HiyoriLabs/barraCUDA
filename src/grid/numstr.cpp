// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/numstr.hpp"

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

fortran::Character<20> numstr(int ival, float rval, std::string_view form) {
    fortran::Character<20> numstr;
    if (ival != model::Ocpcomm4::inan) {
        fortran::write_internal(numstr.span(), form) << ival;
    } else if (rval != model::Ocpcomm4::rnan) {
        fortran::write_internal(numstr.span(), form) << rval;
    } else {
        numstr = "";
    }
    return numstr;
}

}  // namespace barracuda::swan
