#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Moves SWAN's module variables between the reference build (swan_ref) and
// BarraCUDA's model structs, and lists the fields that differ. Differential
// tests use it to start both sides from one state and to find the first
// field where they part.

#include <string>
#include <vector>

#include "model/modules.hpp"

namespace barracuda::differential {

// Copies every module variable of the reference build into m.
void load(model::Modules& m);

// Copies m into the reference build's module variables, reallocating its
// allocatable arrays to m's bounds.
void store(const model::Modules& m);

// One line per field whose bits differ, naming the module, the variable and,
// for arrays, the first differing elements.
std::vector<std::string> differences(const model::Modules& a, const model::Modules& b);

}  // namespace barracuda::differential
