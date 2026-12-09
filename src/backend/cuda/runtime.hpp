#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>

namespace barracuda::backend::cuda {

// The version of the CUDA runtime linked into this binary, as "major.minor".
// It needs no GPU or driver.
std::string runtime_version();

// The number of CUDA devices this process can use: 0 without a driver or a
// device.
int device_count();

}  // namespace barracuda::backend::cuda
