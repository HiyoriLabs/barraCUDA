// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanser.ftn.

#include "grid/txpbla.hpp"

#include <cstddef>

namespace barracuda::swan {

void txpbla(std::string_view text, int& if_, int& il) {
    constexpr char itabvl = '\t';
    const int lentxt = static_cast<int>(text.size());
    const auto blank = [&](int i) {
        const char c = text[static_cast<std::size_t>(i - 1)];
        return c == ' ' || c == itabvl;
    };

    if_ = 1;
    bool found = false;
    while (if_ <= lentxt && !found) {
        if (!blank(if_)) {
            found = true;
        } else {
            if_ = if_ + 1;
        }
    }
    il = lentxt + 1;
    found = false;
    while (il > 1 && !found) {
        il = il - 1;
        if (!blank(il)) {
            found = true;
        }
    }
}

}  // namespace barracuda::swan
