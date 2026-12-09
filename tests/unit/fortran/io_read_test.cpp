// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <gtest/gtest.h>

#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "fortran/io.hpp"

namespace barracuda::fortran {
namespace {

TEST(IoRead, EditsTheFieldsOfAnInternalRecord) {
    int i = 0;
    float x = 0;
    double y = 0;
    std::string text(4, '?');
    bool flag = false;
    auto transfer = read_internal(" 42 1.25 -3.5D2abcd  T", "(I3, F5.2, D7.1, A4, L3)", kIostat);
    transfer >> i >> x >> y >> std::span<char>(text) >> flag;
    EXPECT_EQ(transfer.finish(), 0);
    EXPECT_EQ(i, 42);
    EXPECT_EQ(x, 1.25F);
    EXPECT_EQ(y, -350.0);
    EXPECT_EQ(text, "abcd");
    EXPECT_TRUE(flag);
}

// A short record is padded with blanks, which read as zero, and the end of
// the format starts a record that an internal file does not have.
TEST(IoRead, PadsTheRecordAndEndsTheFile) {
    int i = -1;
    int j = -1;
    auto padded = read_internal("7", "(I1, I3)", kIostat);
    padded >> i >> j;
    EXPECT_EQ(padded.finish(), 0);
    EXPECT_EQ(i, 7);
    EXPECT_EQ(j, 0);
    auto reverted = read_internal("12", "(I1)", kIostat);
    reverted >> i >> j;
    EXPECT_EQ(reverted.finish(), kIostatEnd);
    EXPECT_EQ(reverted.iomsg(), "End of file");
    EXPECT_EQ(i, 1);
}

// A record without any storage reads as an empty one: blanks for a field,
// and the end of the file for a list.
TEST(IoRead, ARecordWithoutStorageIsEmpty) {
    std::string text(2, '?');
    auto formatted = read_internal(std::string_view{}, "(A)", kIostat);
    formatted >> std::span<char>(text);
    EXPECT_EQ(formatted.finish(), 0);
    EXPECT_EQ(text, "  ");
    int i = -1;
    auto listed = read_internal(std::string_view{}, "*", kIostat);
    listed >> i;
    EXPECT_EQ(listed.finish(), kIostatEnd);
    EXPECT_EQ(i, -1);
}

TEST(IoRead, ReportsABadValue) {
    int i = -1;
    auto formatted = read_internal("1x3", "(I3)", kIostat);
    formatted >> i;
    EXPECT_EQ(formatted.finish(), 5010);
    EXPECT_EQ(formatted.iomsg(), "Bad value during integer read");
    EXPECT_EQ(i, -1);
    auto listed = read_internal("abc", "*", kIostat);
    listed >> i;
    EXPECT_EQ(listed.finish(), 5010);
    EXPECT_EQ(listed.iomsg(), "Bad integer for item 1 in list input");
}

// Separators are commas or blanks, r*value repeats a value, r* and two
// adjacent commas are null values that leave the item alone, and a slash
// ends the input.
TEST(IoRead, ListDirected) {
    int i = 0;
    float x = 0;
    float y = 0;
    std::string text(4, '?');
    bool flag = true;
    int untouched = -1;
    int last = -1;
    auto transfer = read_internal(" 1, 2*3.5 'ab' , F,, 2* /", "*", kIostat);
    transfer >> i >> x >> y >> std::span<char>(text) >> flag >> untouched >> last >> last;
    EXPECT_EQ(transfer.finish(), 0);
    EXPECT_EQ(i, 1);
    EXPECT_EQ(x, 3.5F);
    EXPECT_EQ(y, 3.5F);
    EXPECT_EQ(text, "ab  ");
    EXPECT_FALSE(flag);
    EXPECT_EQ(untouched, -1);
    EXPECT_EQ(last, -1);
}

// A moved statement is finished once, by the transfer it moved to.
TEST(IoRead, AMovedTransferFinishesTheStatement) {
    int i = 0;
    int j = 0;
    auto first = read_internal("1 2", "*", kIostat);
    first >> i;
    Transfer second = std::move(first);
    second >> j;
    EXPECT_EQ(second.finish(), 0);
    EXPECT_EQ(i, 1);
    EXPECT_EQ(j, 2);
}

}  // namespace
}  // namespace barracuda::fortran
