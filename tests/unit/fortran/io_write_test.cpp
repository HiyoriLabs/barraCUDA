// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "fortran/io.hpp"

namespace barracuda::fortran {
namespace {

// The record of an internal WRITE into 40 blanks, and its IOSTAT and IOMSG.
struct Written {
    std::string record = std::string(40, ' ');
    int iostat = 0;
    std::string iomsg;
};

template <typename... Items>
Written write(std::string_view format, std::size_t length, const Items&... items) {
    Written result;
    result.record.resize(length, ' ');
    auto transfer = write_internal(result.record, format, kIostat);
    (transfer << ... << items);
    result.iostat = transfer.finish();
    result.iomsg = transfer.iomsg();
    return result;
}

template <typename... Items>
std::string record(std::string_view format, const Items&... items) {
    const Written written = write(format, 40, items...);
    EXPECT_EQ(written.iostat, 0) << written.iomsg;
    return written.record.substr(0, written.record.find_last_not_of(' ') + 1);
}

TEST(IoWrite, EditsIntegers) {
    EXPECT_EQ(record("(I5)", 42), "   42");
    EXPECT_EQ(record("(I2)", 123), "**");
    EXPECT_EQ(record("(I5.3, I4.0, I3)", 7, 0, -0), "  007      0");
}

TEST(IoWrite, EditsReals) {
    EXPECT_EQ(record("(F8.3)", 3.14159F), "   3.142");
    // 1234.5 is exact, and the tie rounds to even.
    EXPECT_EQ(record("(E12.4)", 1234.5F), "  0.1234E+04");
    EXPECT_EQ(record("(1P, E12.4, 0P, F8.2, G12.4)", 1234.5F, 2.5F, 0.001F),
              "  1.2345E+03    2.50  0.1000E-02");
    EXPECT_EQ(record("(F5.1, F4.1, F6.2)", -0.0F, 0.04F, -0.001F), " -0.0 0.0 -0.00");
}

TEST(IoWrite, EditsLogicalAndCharacter) {
    EXPECT_EQ(record("(L3, A5, A2)", true, "abc", "abcd"), "  T  abcab");
    EXPECT_EQ(record("('abc', 2X, A)", "xy"), "abc  xy");
}

TEST(IoWrite, TabsAndSkips) {
    EXPECT_EQ(record("(T10, A, TL5, A, T2, A)", "x", "y", "z"), " z   y   x");
    // Trailing skips are not written, but an internal record is padded.
    const Written written = write("(A, 5X)", 8, "q");
    EXPECT_EQ(written.record, "q       ");
}

TEST(IoWrite, RevertsToANewRecordThatAScalarFileDoesNotHave) {
    const Written written = write("(3(I3, 1X))", 40, 1, 2, 3, 4, 5);
    EXPECT_EQ(written.iostat, kIostatEnd);
    EXPECT_EQ(written.iomsg, "End of file");
    EXPECT_EQ(written.record.substr(0, 20), "  1   2   3   4   5 ");
}

TEST(IoWrite, ReportsTheEndOfTheRecord) {
    const Written written = write("(I5)", 4, 1);
    EXPECT_EQ(written.iostat, kIostatEor);
    EXPECT_EQ(written.iomsg, "End of record");
    EXPECT_EQ(written.record, "    ");
}

TEST(IoWrite, ChecksTheItemType) {
    const Written written = write("(I5)", 8, 1.5F);
    EXPECT_EQ(written.iostat, 5006);
    EXPECT_EQ(written.iomsg,
              "Expected INTEGER for item 1 in formatted transfer, got REAL\n(I5)\n ^");
}

// List-directed output starts with a blank and puts one between items, but
// not between two CHARACTER items.
TEST(IoWrite, ListDirected) {
    EXPECT_EQ(record("*", 1), "           1");
    EXPECT_EQ(record("*", 1.0F, 2.0F), "   1.00000000       2.00000000");
    EXPECT_EQ(record("*", 1.5), "   1.5000000000000000");
    EXPECT_EQ(record("*", true, false), " T F");
    EXPECT_EQ(record("*", "a", "b", 1, "c"), " ab           1 c");
    const Written overflow = write("*", 10, 1, 2);
    EXPECT_EQ(overflow.iostat, kIostatEor);
    EXPECT_EQ(overflow.iomsg, "End of record");
}

}  // namespace
}  // namespace barracuda::fortran
