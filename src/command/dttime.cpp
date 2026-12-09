// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/dttime.hpp"

#include <array>
#include <cstddef>

namespace barracuda::swan {

float dttime(model::Modules& m, fortran::Io& io, std::span<const int, 6> inttim) {
    static constexpr std::array<int, 12> idymon = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    static bool logref = false;
    auto& c1 = m.ocpcomm1;

    const int iyear = inttim[0];
    const int iyrm1 = iyear - 1;
    const bool leapyr = (iyear % 4 == 0 && iyear % 100 != 0) || iyear % 400 == 0;
    int idnow = 0;
    if (inttim[1] > 12) {
        auto write =
            io.write(m.ocpcomm4.printf, "(' erroneous month ', I2, ' in date/time ', 6I4)");
        write << inttim[1];
        for (const int value : inttim) {
            write << value;
        }
    } else if (inttim[1] > 1) {
        for (int i = 1; i <= inttim[1] - 1; ++i) {
            idnow += idymon[static_cast<std::size_t>(i - 1)];
        }
    }
    idnow += inttim[2];
    if (leapyr && inttim[1] > 2) {
        idnow += 1;
    }
    idnow = idnow + iyear * 365 + iyrm1 / 4 - iyrm1 / 100 + iyrm1 / 400 + 1;
    if (iyear == 0) {
        idnow -= 1;
    }

    float result = 0.F;
    if (!logref) {
        c1.refday = idnow;
        logref = true;
        result = 0.F;
    } else {
        result = static_cast<float>(idnow - c1.refday) * 24.F * 3600.F;
    }
    return result + 3600.F * static_cast<float>(inttim[3]) + 60.F * static_cast<float>(inttim[4]) +
           static_cast<float>(inttim[5]);
}

}  // namespace barracuda::swan
