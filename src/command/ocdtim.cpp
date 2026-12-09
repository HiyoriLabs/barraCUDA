// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpids.ftn.

#include "command/ocdtim.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

#include "command/dtstti.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void ocdtim(model::Modules& m, fortran::Io& io, const Clock& clock, std::span<int, 6> prctim) {
    // CALL DATE_AND_TIME (TIMSTR(1:8), TIMSTR(10:20), ...): DATE and TIME as
    // libgfortran's date_and_time.c prints them, eight and ten characters,
    // and a blank to fill TIMSTR(10:20).
    const LocalTime now = clock.now();
    std::array<char, 9> date{};
    std::array<char, 11> time{};
    (void)std::snprintf(date.data(), date.size(), "%04d%02d%02d", now.year, now.month, now.day);
    (void)std::snprintf(time.data(), time.size(), "%02d%02d%02d.%03d", now.hour, now.minute,
                        now.second, now.millisecond);
    // SWAN leaves TIMSTR(9:9) and TIMSTR(21:24) undefined; DTSTTI skips them
    // unless it reports the string unreadable.
    fortran::Character<24> timstr = "";
    std::copy_n(date.begin(), 8, timstr.span(1, 8).begin());
    std::copy_n(time.begin(), 10, timstr.span(10, 20).begin());
    dtstti(m, io, 1, timstr.view(), prctim);
}

}  // namespace barracuda::swan
