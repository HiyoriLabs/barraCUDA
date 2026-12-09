#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The NaN that tests feed routines. It is x86's default NaN, the one an
// invalid operation such as 0/0 gives, so the NaNs a routine makes from it
// and those it makes itself have the same bits: when two NaNs meet, x86 keeps
// the first operand's, and the port and the reference may order the operands
// of a commutative operation differently.

#include <bit>
#include <cstdint>

namespace barracuda::differential {

inline constexpr float kNaN = std::bit_cast<float>(std::uint32_t{0xFFC00000U});

}  // namespace barracuda::differential
