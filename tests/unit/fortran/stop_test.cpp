// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/stop.hpp"

#include <gtest/gtest.h>

#include <string>

namespace barracuda::fortran {
namespace {

TEST(Stop, PlainStopWritesNothingAndExitsWithZero) {
    const Stop stop;
    EXPECT_STREQ(stop.what(), "STOP");
    EXPECT_FALSE(stop.code().has_value());
    EXPECT_FALSE(stop.text().has_value());
    EXPECT_EQ(stop.status(), 0);
    EXPECT_EQ(stop_message(stop, 0), "");
}

TEST(Stop, NumericStopWritesItsCodeAndExitsWithIt) {
    const Stop stop(-1);
    EXPECT_STREQ(stop.what(), "STOP -1");
    EXPECT_EQ(stop.status(), -1);
    EXPECT_EQ(stop_message(stop, 0), "STOP -1\n");
    EXPECT_EQ(stop_message(Stop(0), 0), "STOP 0\n");
}

TEST(Stop, TextStopKeepsItsBlanksAndExitsWithZero) {
    const Stop stop(" two  words ");
    EXPECT_STREQ(stop.what(), "STOP  two  words ");
    EXPECT_EQ(stop.text(), " two  words ");
    EXPECT_EQ(stop.status(), 0);
    EXPECT_EQ(stop_message(stop, 0), "STOP  two  words \n");
    EXPECT_EQ(stop_message(Stop(""), 0), "STOP \n");
}

TEST(Stop, SignallingExceptionsComeFirstInLibgfortranOrder) {
    const std::string note = "Note: The following floating-point exceptions are signalling:";
    EXPECT_EQ(stop_message(Stop(3), kFpDivideByZero), note + " IEEE_DIVIDE_BY_ZERO\nSTOP 3\n");
    EXPECT_EQ(stop_message(Stop(), kFpInvalid), note + " IEEE_INVALID_FLAG\n");
    EXPECT_EQ(stop_message(Stop("x"), kFpInvalid | kFpDenormal | kFpDivideByZero | kFpOverflow |
                                          kFpUnderflow | kFpInexact),
              note +
                  " IEEE_INVALID_FLAG IEEE_DIVIDE_BY_ZERO IEEE_OVERFLOW_FLAG"
                  " IEEE_UNDERFLOW_FLAG IEEE_DENORMAL\nSTOP x\n");
}

TEST(Stop, InexactAloneIsNotReported) {
    EXPECT_EQ(stop_message(Stop(2), kFpInexact), "STOP 2\n");
}

}  // namespace
}  // namespace barracuda::fortran
