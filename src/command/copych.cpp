// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/copych.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {

void copych(model::Modules& m, fortran::Io& io, std::span<char> string, char move,
            std::span<int> iarray, int& lenarr, int& ierr) {
    static int ient = 0;
    strace(m, io, ient, "COPYCH");
    const auto& c4 = m.ocpcomm4;
    // OPMNLI characters to an integer, each below OPMLFC.
    constexpr int opmnli = 4;
    constexpr int opmlfc = 128;
    const std::string_view move_text(&move, 1);
    // STRING as it stands, also while move 'F' fills it.
    const std::string_view text(string.data(), string.size());
    const int lens1 = static_cast<int>(string.size());

    if (lenarr > 360) {
        msgerr(m, io, 2, "extremely long string in COPYCH");
        // STRING(1:80) runs past a shorter STRING, which is undefined; the
        // port writes STRING.
        io.write(c4.prtest, "*") << " test COPYCH  " << move_text << lenarr << lens1 << " "
                                 << text.substr(0, 80);
        lenarr = 360;
    }
    const int lens2 = lenarr * opmnli;
    const auto exit_trace = [&] {
        if (c4.itest >= 230) {
            auto out = io.write(c4.prtest, "(' exit COPYCH ', I3, 1X, A20, 1X, A1, 4(1X,I12))");
            out << lens1 << text << move_text;
            for (int ii = 1; ii <= lenarr; ++ii) {
                out << iarray[static_cast<std::size_t>(ii - 1)];
            }
        }
    };

    if (move == 'T') {
        int nsl = 0;
        for (int ii = 1; ii <= lenarr; ++ii) {
            int mchar = 0;
            for (int ic = 1; ic <= opmnli; ++ic) {
                ++nsl;
                const char cc = nsl <= lens1 ? string[static_cast<std::size_t>(nsl - 1)] : ' ';
                int ll = static_cast<unsigned char>(cc);
                if (ll >= opmlfc) {
                    ierr = 803;
                    io.write(c4.prtest, "(' character cannot be copied: ', A1)")
                        << std::string_view(&cc, 1);
                    ll = '?';
                }
                mchar = opmlfc * mchar + ll;
            }
            iarray[static_cast<std::size_t>(ii - 1)] = mchar;
        }
        // SWAN then looks for nonblanks in STRING(LENS1+1:LENS2) when LENS1
        // exceeds LENS2, a loop that never runs, so it never reports 801.
    } else if (move == 'F') {
        std::fill(string.begin(), string.end(), ' ');
        int nsl = 0;
        for (int ii = 1; ii <= lenarr; ++ii) {
            int mc1 = iarray[static_cast<std::size_t>(ii - 1)];
            for (int ic = 1; ic <= opmnli; ++ic) {
                const int mm = fortran::powi(opmlfc, opmnli - ic);
                const int ll = mc1 / mm;
                ++nsl;
                if (nsl <= lens1) {
                    string[static_cast<std::size_t>(nsl - 1)] = static_cast<char>(ll);
                } else if (static_cast<char>(ll) != ' ') {
                    if (ierr != 802) {
                        msgerr(m, io, 1, "string shorter than capacity of array");
                    }
                    if (c4.itest >= 50) {
                        io.write(c4.prtest, "*") << " test COPYCH  " << move_text << lenarr << lens1
                                                 << lens2 << " " << text;
                    }
                    ierr = 802;
                    exit_trace();
                    return;
                }
                mc1 -= ll * mm;
            }
            // SWAN reports ' Error COPYCH' here when MC1 is not zero, which
            // it always is: the last character takes what remains.
        }
    } else {
        msgerr(m, io, 2, "error COPYCH, argument MOVE");
    }
    exit_trace();
}

}  // namespace barracuda::swan
