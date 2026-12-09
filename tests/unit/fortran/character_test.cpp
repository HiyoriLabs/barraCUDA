// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "fortran/character.hpp"

#include <gtest/gtest.h>

#include <string_view>

namespace barracuda::fortran {
namespace {

using std::string_view_literals::operator""sv;

TEST(Character, StartsAsNulBytesLikeStaticStorage) {
    const Character<3> c;
    EXPECT_EQ(c.view(), "\0\0\0"sv);
}

TEST(Character, AssignmentPadsWithBlanksAndTruncates) {
    Character<4> c("ab");
    EXPECT_EQ(c.view(), "ab  ");
    c = "abcdef";
    EXPECT_EQ(c.view(), "abcd");
    Character<6> longer;
    longer = c;
    EXPECT_EQ(longer.view(), "abcd  ");
    Character<2> shorter;
    shorter = c;
    EXPECT_EQ(shorter.view(), "ab");
}

TEST(Character, ComparesAsIfPaddedWithBlanks) {
    const Character<6> c("ab");
    EXPECT_TRUE(c == "ab");
    EXPECT_TRUE(c == Character<2>("ab"));
    EXPECT_FALSE(c == "abc");
    EXPECT_FALSE(Character<2>() == "");
}

TEST(Character, TrimsAndTakesSubstrings) {
    Character<8> c("swan 1");
    EXPECT_EQ(c.len_trim(), 6);
    EXPECT_EQ(c.trimmed(), "swan 1");
    EXPECT_EQ(c.substr(2, 4), "wan");
    EXPECT_EQ(c.substr(3, 2), "");
    c(1) = 'S';
    EXPECT_EQ(c(1), 'S');
}

TEST(Character, SpansAreWritableSubstrings) {
    Character<8> c("Errfile");
    const auto tail = c.span(8, 8);
    tail[0] = '-';
    EXPECT_EQ(c.view(), "Errfile-");
    EXPECT_EQ(c.span().size(), 8U);
    EXPECT_TRUE(c.span(3, 2).empty());
}

TEST(Character, IndexFindsTheFirstOccurrence) {
    EXPECT_EQ(index("Errfile ", " "), 8);
    EXPECT_EQ(index("abcabc", "bc"), 2);
    EXPECT_EQ(index("abc", "x"), 0);
}

}  // namespace
}  // namespace barracuda::fortran
