// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/unported.hpp"

#include <gtest/gtest.h>

namespace barracuda::fortran {
namespace {

TEST(UnportedDeathTest, StopsTheRunNamingTheRoutine) {
    EXPECT_DEATH(unported("SWPART"), "barracuda: SWAN routine SWPART is not ported yet");
}

}  // namespace
}  // namespace barracuda::fortran
