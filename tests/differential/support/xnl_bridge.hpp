#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The module variables of the exact quadruplets, M_XNLDATA (mod_xnl4v5.f90)
// and M_FILEIO (m_fileio.f90), for modules_bridge.cpp: load, store and
// differences call these after the other modules' variables.

#include <string>
#include <vector>

#include "model/modules.hpp"

namespace barracuda::differential::detail {

// Copies the reference's M_XNLDATA and M_FILEIO into m.
void load_xnl(model::Modules& m);

// Copies m's into the reference's, reallocating its allocatable arrays to
// m's bounds.
void store_xnl(const model::Modules& m);

void xnl_differences(const model::Modules& a, const model::Modules& b,
                     std::vector<std::string>& out);

}  // namespace barracuda::differential::detail
