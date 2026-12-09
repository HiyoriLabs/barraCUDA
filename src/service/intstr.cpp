// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "service/intstr.hpp"

#include <cstddef>
#include <string_view>
#include <vector>

#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"

namespace barracuda::swan {

fortran::Character<20> intstr(int& ival) {
    // IVAL/10**IPOS .GE. 1.: the INTEGER quotient reaches the REAL 1 exactly
    // when it reaches the INTEGER 1.
    int ipos = 1;
    while (ival / fortran::powi(10, ipos) >= 1) {
        ipos = ipos + 1;
    }
    std::vector<char> cval(static_cast<std::size_t>(ipos));

    // CHAR keeps the low byte, which is not a digit when ival is negative.
    for (int i = ipos; i >= 1; --i) {
        const int iquo = ival / fortran::powi(10, i - 1);
        cval[static_cast<std::size_t>(ipos - i)] = static_cast<char>(iquo + 48);
        ival = ival - (iquo * fortran::powi(10, i - 1));
    }

    // WRITE (INTSTR,*) (CVAL(I), I=1,IPOS)
    fortran::Character<20> intstr;
    {
        auto transfer = fortran::write_internal(intstr.span(), "*");
        for (const char& c : cval) {
            transfer << std::string_view(&c, 1);
        }
    }
    return intstr;
}

}  // namespace barracuda::swan
