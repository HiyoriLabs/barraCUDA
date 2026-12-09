#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWAN's grid objects (SwanGridobjects.ftn90) for modules_bridge.cpp: load,
// store and differences call these after the plain module variables.
// grid_bridge.f90 reaches GRIDOBJECT's pointer arrays in the reference
// build.

#include <string>
#include <vector>

#include "model/modules.hpp"

namespace barracuda::differential::detail {

// Reads VERT_GRID, CELL_GRID and FACE_GRID where they are associated.
void load_grid(model::Modules& m);

// Points each array at a target of m's size filled from m, or nullifies it
// where m's is not allocated.
void store_grid(const model::Modules& m);

void grid_differences(const model::Modules& a, const model::Modules& b,
                      std::vector<std::string>& out);

}  // namespace barracuda::differential::detail
