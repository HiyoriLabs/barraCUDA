#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The oracle's hooks: the BCUDA_ORACLE_ routines that the oracle's SWCOMP
// calls (cmake/SwanOracle.cmake). They report to a Snapshots as the port's
// SWCOMP does, so a test can compare the two with one recording type. An
// executable that links them links the swan_oracle object and swan_ref.

#include "solver/snapshots.hpp"

namespace barracuda::differential::oracle {

// Where the oracle's SWCOMP reports from now on; nowhere if null, as at the
// start.
void report_to(swan::Snapshots* snapshots);

}  // namespace barracuda::differential::oracle
