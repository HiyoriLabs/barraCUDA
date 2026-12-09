#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Bitwise comparison of a port's results with the reference's.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <ios>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>

namespace barracuda::differential {

template <typename T>
auto bits(T x) {
    if constexpr (std::is_same_v<T, float>) {
        return std::bit_cast<std::uint32_t>(x);
    } else if constexpr (std::is_same_v<T, double>) {
        return std::bit_cast<std::uint64_t>(x);
    } else {
        return x;
    }
}

// Empty when port and reference agree bit for bit; otherwise the number of
// elements that differ and the first few of them, with 1-based indices and
// hexadecimal values.
template <typename T>
std::string mismatches(std::span<const T> port, std::span<const T> reference) {
    if (port.size() != reference.size()) {
        return "sizes differ: " + std::to_string(port.size()) + " and " +
               std::to_string(reference.size());
    }
    std::ostringstream report;
    report << std::hexfloat;
    std::size_t count = 0;
    for (std::size_t i = 0; i < port.size(); ++i) {
        if (bits(port[i]) != bits(reference[i])) {
            if (count < 5) {
                report << " [" << i + 1 << "] port " << port[i] << " reference " << reference[i]
                       << ";";
            }
            ++count;
        }
    }
    if (count == 0) {
        return {};
    }
    return std::to_string(count) + " of " + std::to_string(port.size()) + " differ:" + report.str();
}

}  // namespace barracuda::differential
