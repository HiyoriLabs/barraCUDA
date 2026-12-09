// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpids.ftn.

#include "command/dttist.hpp"

#include <array>
#include <cstddef>
#include <string_view>

#include "command/ocpmix.hpp"

namespace barracuda::swan {

void dttist(model::Modules& m, fortran::Io& io, int iopt, fortran::Character<24>& timstr,
            std::span<int, 6> dttime) {
    static constexpr std::array<std::string_view, 12> monc = {
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    // The year within its century.
    const auto two_digits = [&dttime] {
        if (dttime[0] >= 2000) {
            dttime[0] = dttime[0] - 2000;
        } else {
            dttime[0] = dttime[0] - 1900;
        }
    };

    timstr = "    ";
    // SWAN leaves LTS undefined after a wrong option.
    int lts = 0;
    if (iopt == 1) {
        auto write = fortran::write_internal(timstr.span(), "(I4,I2,I2,'.',3I2)");
        for (const int value : dttime) {
            write << value;
        }
        write.finish();
        lts = 15;
    } else if (iopt == 2) {
        two_digits();
        // MONC(DTTIME(2)) is out of bounds for a month outside 1 to 12, so
        // undefined; take blanks.
        const std::string_view month = dttime[1] >= 1 && dttime[1] <= 12
                                           ? monc[static_cast<std::size_t>(dttime[1] - 1)]
                                           : "   ";
        fortran::write_internal(timstr.span(), "(I2,'-',A3,'-',I2,'.',I2,':',I2,':',I2)")
            << dttime[2] << month << dttime[0] << dttime[3] << dttime[4] << dttime[5];
        lts = 18;
    } else if (iopt == 3) {
        two_digits();
        fortran::write_internal(timstr.span(), "(I2,'/',I2,'/',I2,'.',I2,':',I2,':',I2)")
            << dttime[1] << dttime[2] << dttime[0] << dttime[3] << dttime[4] << dttime[5];
        lts = 17;
    } else if (iopt == 4) {
        fortran::write_internal(timstr.span(), "(I2,':',I2,':',I2)")
            << dttime[3] << dttime[4] << dttime[5];
        lts = 8;
    } else if (iopt == 5) {
        two_digits();
        auto write =
            fortran::write_internal(timstr.span(), "(I2,'/',I2,'/',I2,'.',I2,':',I2,':',I2)");
        for (const int value : dttime) {
            write << value;
        }
        write.finish();
        lts = 17;
    } else if (iopt == 6) {
        two_digits();
        auto write = fortran::write_internal(timstr.span(), "(5I2)");
        for (const int value : dttime.first<5>()) {
            write << value;
        }
        write.finish();
        lts = 10;
    } else {
        msgerr(m, io, 2, "wrong time coding option in subroutine DTTIST");
    }
    for (int ic = 1; ic <= lts; ++ic) {
        if (timstr(ic) == ' ') {
            timstr(ic) = '0';
        }
    }
}

}  // namespace barracuda::swan
