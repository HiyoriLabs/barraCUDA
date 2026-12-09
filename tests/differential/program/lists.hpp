#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The five lists that DELETE and SWCLME free, for the program tests: nodes
// drawn with each pointer array allocated or not, and the reading of their
// XQ and YQ, which differential::load skips unless PSTYPE is 'R'.

#include <random>
#include <string_view>

#include "model/modules.hpp"

namespace barracuda::differential::program {

using Rng = std::mt19937;

// Every PSTYPE SWREAD gives a point set, and the blank of a head that never
// held one.
inline constexpr std::string_view kPstypes = "CFHNPRU ";

// Replaces each list of m by a head and nodes - 1 later nodes, each pointer
// array allocated when allocate is true or, for a draw, when rng says so.
// The heads of OUTP_DATA's lists hold point set pstype; the later nodes take
// their PSTYPE from kPstypes. The flags stay as they are.
void fill_lists(model::Modules& m, Rng& rng, int nodes, char pstype, bool draw, bool allocate);

// Sets the five flags.
void set_flags(model::Modules& m, bool value);

// Reads XQ and YQ of every node of FOPS from the reference into m, as load
// does only for PSTYPE 'R'.
void load_q(model::Modules& m);

}  // namespace barracuda::differential::program
