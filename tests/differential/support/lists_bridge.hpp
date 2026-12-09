#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWAN's linked lists for modules_bridge.cpp: load, store and differences
// call these after the plain module variables. lists_bridge.f90 walks the
// lists in the reference build.

#include <string>
#include <vector>

#include "model/modules.hpp"

namespace barracuda::differential::detail {

// Reads every node from the head. A pointer array component is read when it
// is associated, except XQ and YQ, which are read only for PSTYPE 'R', as
// SWAN's DELETEOPS does: SWAN leaves them undefined in other point sets.
void load_lists(model::Modules& m);

// Rebuilds each list from m's nodes, allocating exactly the pointer arrays
// that m has allocated, with their bounds, and nullifying the others.
void store_lists(const model::Modules& m);

void list_differences(const model::Modules& a, const model::Modules& b,
                      std::vector<std::string>& out);

}  // namespace barracuda::differential::detail
