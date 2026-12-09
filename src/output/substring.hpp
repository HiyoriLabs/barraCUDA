#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// S(i:j) = text, Fortran's assignment to a substring: text truncated to the
// substring's length, or padded to it with blanks.

#include <algorithm>
#include <cstddef>
#include <span>
#include <string_view>

namespace barracuda::swan {

inline void assign(std::span<char> substring, std::string_view text) {
    const std::size_t n = std::min(substring.size(), text.size());
    std::copy_n(text.begin(), n, substring.begin());
    std::fill(substring.begin() + static_cast<std::ptrdiff_t>(n), substring.end(), ' ');
}

}  // namespace barracuda::swan
