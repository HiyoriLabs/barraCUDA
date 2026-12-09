// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from ocpmix.ftn.

#include "command/lsplit.hpp"

#include <algorithm>
#include <cstddef>

#include "command/ocpmix.hpp"

namespace barracuda::swan {
namespace {

// Fortran's assignment target = text: text, padded with blanks or truncated.
void assign(std::span<char> target, std::string_view text) {
    const std::size_t n = std::min(target.size(), text.size());
    std::copy_n(text.begin(), n, target.begin());
    std::fill(target.begin() + static_cast<std::ptrdiff_t>(n), target.end(), ' ');
}

}  // namespace

void lsplit(model::Modules& m, fortran::Io& io, std::string_view reline,
            std::span<const std::span<char>> datitm) {
    static int ient = 0;
    strace(m, io, ient, "LSPLIT");
    const auto& c4 = m.ocpcomm4;
    constexpr char quote = '\'';
    const int numitm = static_cast<int>(datitm.size());
    const int lenlin = static_cast<int>(reline.size());

    bool lchstr = false;
    int ritm = 1;
    int icr1 = 1;
    for (const std::span<char> item : datitm) {
        assign(item, "    ");
    }
    if (c4.itest >= 150) {
        io.write(c4.prtest, "*") << " test LSPLIT " << reline;
    }

    // RELINE(i:j), 1-based.
    const auto substring = [reline](int i, int j) {
        return j < i ? std::string_view{}
                     : reline.substr(static_cast<std::size_t>(i - 1),
                                     static_cast<std::size_t>(j - i + 1));
    };
    const auto too_many = [&](int iitm) {
        if (iitm > numitm) {
            msgerr(m, io, 2, "too many items on input line");
            const std::size_t last = reline.find_last_not_of(' ');
            io.write(c4.printf, "*")
                << " -> " << reline.substr(0, last == std::string_view::npos ? 0 : last + 1);
        }
    };
    // DATITM(IITM) = text. SWAN stores past the end of DATITM when the line
    // holds more items than that, which is undefined; the port drops them.
    const auto store = [&](int iitm, std::string_view text) {
        if (iitm <= numitm) {
            assign(datitm[static_cast<std::size_t>(iitm - 1)], text);
        }
    };

    int iitm = 1;
    for (int ill = 1; ill <= lenlin; ++ill) {
        const char crl = reline[static_cast<std::size_t>(ill - 1)];
        if (lchstr) {
            // In a string enclosed in quotes.
            if (crl == quote) {
                lchstr = false;
                ritm = 2;
                too_many(iitm);
                store(iitm, substring(icr1, ill - 1));
            }
        } else if (crl == ',') {
            if (ritm == 0) {
                // An empty item.
                ++iitm;
                too_many(iitm);
                store(iitm, "    ");
            } else {
                if (ritm == 1) {
                    store(iitm, substring(icr1, ill));
                }
                ritm = 0;
            }
        } else if (crl == ' ' || crl == m.ocpcomm1.tabc(1)) {
            if (ritm == 1) {
                too_many(iitm);
                store(iitm, substring(icr1, ill));
                ritm = 2;
            }
        } else if (ritm != 1) {
            ++iitm;
            too_many(iitm);
            if (crl == quote) {
                icr1 = ill + 1;
                lchstr = true;
            } else {
                icr1 = ill;
                ritm = 1;
            }
        }
        if (c4.itest >= 250) {
            io.write(c4.prtest, "(' test LSPLIT ', A1, 3I3, 2X, A20)")
                << std::string_view(&crl, 1) << ritm << iitm << icr1;
        }
    }
    if (c4.itest >= 130) {
        for (int i = 1; i <= numitm; ++i) {
            const std::span<char> item = datitm[static_cast<std::size_t>(i - 1)];
            io.write(c4.prtest, "(' LSPLIT data item ', I2, ' is: ', A)")
                << i << std::string_view(item.data(), item.size());
        }
    }
}

}  // namespace barracuda::swan
