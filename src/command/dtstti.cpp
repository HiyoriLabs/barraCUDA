// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpids.ftn.

#include "command/dtstti.hpp"

#include <array>
#include <cstddef>
#include <string>

#include "command/ocpmix.hpp"
#include "command/upcase.hpp"
#include "fortran/character.hpp"

namespace barracuda::swan {

void dtstti(model::Modules& m, fortran::Io& io, int iopt, std::string_view timstr,
            std::span<int, 6> dttime) {
    static constexpr int jumpyear = 30;
    static constexpr std::array<std::string_view, 12> monc = {
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"};
    static constexpr fortran::Handles err{.error = true};
    // A two-digit year.
    const auto century = [&dttime] {
        if (dttime[0] < jumpyear) {
            dttime[0] = 2000 + dttime[0];
        } else {
            dttime[0] = 1900 + dttime[0];
        }
    };

    // Whether the READ, which has ERR=98, succeeds.
    bool readable = true;
    if (iopt == 1) {
        auto read = fortran::read_internal(timstr, "(I4,I2,I2,1X,3I2)", err);
        for (int& value : dttime) {
            read >> value;
        }
        readable = read.finish() == 0;
    } else if (iopt == 2) {
        // SWAN leaves MONCI undefined; the READ sets it before any use.
        fortran::Character<3> monci = "";
        auto read = fortran::read_internal(timstr, "(I2,1X,A3,1X,I2,3(1X,I2))", err);
        read >> dttime[2] >> monci >> dttime[0] >> dttime[3] >> dttime[4] >> dttime[5];
        readable = read.finish() == 0;
        if (readable) {
            century();
            dttime[1] = 0;
            for (int imm = 1; imm <= 12; ++imm) {
                upcase(m, io, monci.span());
                if (monci == monc[static_cast<std::size_t>(imm - 1)]) {
                    dttime[1] = imm;
                    return;
                }
            }
            msgerr(m, io, 2, "incorrect month string: " + monci.str());
        }
    } else if (iopt == 3) {
        auto read = fortran::read_internal(timstr, "(I2,5(1X,I2))", err);
        read >> dttime[1] >> dttime[2] >> dttime[0] >> dttime[3] >> dttime[4] >> dttime[5];
        readable = read.finish() == 0;
        if (readable) {
            century();
        }
    } else if (iopt == 4) {
        auto read = fortran::read_internal(timstr, "(I2,2(1X,I2))", err);
        read >> dttime[3] >> dttime[4] >> dttime[5];
        readable = read.finish() == 0;
        if (readable) {
            dttime[0] = 0;
            dttime[1] = 0;
            dttime[2] = 0;
        }
    } else if (iopt == 5) {
        auto read = fortran::read_internal(timstr, "(I2,5(1X,I2))", err);
        for (int& value : dttime) {
            read >> value;
        }
        readable = read.finish() == 0;
        if (readable) {
            century();
        }
    } else if (iopt == 6) {
        auto read = fortran::read_internal(timstr, "(5I2)", err);
        for (int& value : dttime.first<5>()) {
            read >> value;
        }
        readable = read.finish() == 0;
        if (readable) {
            dttime[5] = 0;
            century();
        }
    } else {
        msgerr(m, io, 2, "wrong time coding option in subroutine DTSTTI");
    }
    if (!readable) {
        msgerr(m, io, 2, "time string unreadable: " + std::string(timstr));
    }
}

}  // namespace barracuda::swan
