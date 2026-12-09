// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Formatted internal READ statements through fortran::read_internal and
// through gfortran's runtime (io_probe.f90.in), compared value for value,
// with IOSTAT and IOMSG, over sweeps of edit descriptors and records.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "io_probe.hpp"

namespace barracuda::differential::io {
namespace {

// Items whose values show whether a READ assigned them.
const Item kInteger = integer(-77);
const Item kReal = real(-7.5F);
const Item kDouble = real8(-7.5);
const Item kLogical = logical(true);

std::string read_difference(std::string_view format, const std::vector<Item>& items,
                            std::string_view record) {
    const Result reference = reference_read_internal(format, items, record);
    const Result port = port_read_internal(format, items, record);
    const std::string diff = difference(port, reference);
    if (diff.empty()) {
        return {};
    }
    return "READ (" + std::string(format) + ") from \"" + std::string(record) + "\"" + diff;
}

// Reads every record with every format, and returns the number of
// statements whose results differ, after reporting the first few.
int count_differences(const std::vector<std::string>& formats, const std::vector<Item>& items,
                      const std::vector<std::string>& records) {
    int differences = 0;
    for (const std::string& format : formats) {
        for (const std::string& record : records) {
            const std::string diff = read_difference(format, items, record);
            if (!diff.empty()) {
                if (differences < 8) {
                    ADD_FAILURE() << diff;
                }
                ++differences;
            }
        }
    }
    return differences;
}

void expect_same_reads(const std::vector<std::string>& formats, const std::vector<Item>& items,
                       const std::vector<std::string>& records) {
    EXPECT_EQ(count_differences(formats, items, records), 0)
        << "statements differ out of " << formats.size() * records.size();
}

TEST(IoReadDifferential, Integers) {
    const std::vector<std::string> records = {
        "",           " ",           "1",          "12345",       "-1",          "+1",    "- 1",
        "1 2",        " 12 ",        "1-2",        "12a",         "a",           "+",     "-",
        "2147483647", "-2147483648", "2147483648", "-2147483649", "99999999999", "\t1",   "1,2",
        "0",          "-0",          "007",        "1.5",         "1e2",         "  -12", "1  ",
        "+-1",        "123456789012"};
    expect_same_reads(
        {"(I1)", "(I3)", "(I5)", "(I12)", "(I5.3)", "(BZ,I5)", "(BN,I5)", "(BZ,I12)", "(bz,I5)",
         "(B Z,I5)", "(I5,BZ)", "(BN,BZ,I5)", "(I0)", "(2I3)", "(I3,I3)", "(I2,I2)"},
        {kInteger, kInteger}, records);
}

TEST(IoReadDifferential, Reals) {
    const std::vector<std::string> records = {"1",
                                              "1.5",
                                              "  1.5",
                                              "15",
                                              "-15",
                                              "1.5E2",
                                              "1.5e+2",
                                              "1.5D-2",
                                              "1.5d2",
                                              "1.5+2",
                                              "1.5-2",
                                              "1.5Q2",
                                              ".5",
                                              "-.5",
                                              "5.",
                                              "+.",
                                              ".",
                                              "-",
                                              "",
                                              "   ",
                                              "1 5",
                                              "1.5 E 2",
                                              "Inf",
                                              "-Inf",
                                              "+Infinity",
                                              "INF",
                                              "Infinity",
                                              "infinit",
                                              "NaN",
                                              "nan",
                                              "NaN(1)",
                                              "NaN()",
                                              "nan(abc)",
                                              "1e400",
                                              "1e-400",
                                              "1e-45",
                                              "3.4028236e38",
                                              "1.5x",
                                              "x",
                                              "1,5",
                                              "0",
                                              "-0",
                                              "-0.0",
                                              "1.e5",
                                              "1e",
                                              "1e+",
                                              "+1.5",
                                              "1.5 ",
                                              "12345678901234567890",
                                              "1.5e2.5",
                                              "1.5EE2",
                                              "1.5E+",
                                              " -1.25D+03",
                                              "1 . 5",
                                              "0.1",
                                              "-0.1E-1",
                                              "1.5e-",
                                              "1.5e 2",
                                              "E5",
                                              "1.5,2"};
    expect_same_reads(
        {"(F5.0)",    "(F8.3)",    "(F10.2)",   "(F12.0)",   "(E12.4)",  "(ES12.4)",  "(EN12.4)",
         "(D15.6)",   "(G12.4)",   "(G12.0)",   "(E12.4E3)", "(2PF8.3)", "(-2PF8.3)", "(2PE12.4)",
         "(BZ,F8.3)", "(BN,F8.3)", "(DC,F8.3)", "(F3.1)",    "(F1.0)",   "(2F4.1)"},
        {kReal, kDouble}, records);
}

TEST(IoReadDifferential, Logicals) {
    const std::vector<std::string> records = {
        "T", "F", "t", "f",  ".T", ".F", ".TRUE.", ".false.", "TRUE", "  T",  " .t",  "x",
        "",  " ", ".", ".x", "1",  "Tx", ",T",     "T,F",     "F T",  ".F.T", "  F ", "\tT"};
    expect_same_reads({"(L1)", "(L2)", "(L5)", "(L8)", "(2L2)", "(L1,L1)"}, {kLogical, kLogical},
                      records);
}

TEST(IoReadDifferential, Characters) {
    const std::vector<std::string> records = {"", "ab", "abcde", "abcdefghij", "a b  ", "  x"};
    const std::vector<std::string> formats = {"(A)",  "(A1)",  "(A3)",  "(A5)",
                                              "(A8)", "(2A2)", "(A,A)", "(A2,1X,A)"};
    for (const std::size_t length : {0, 1, 3, 5, 8}) {
        const Item item = character(std::string(length, '?'));
        expect_same_reads(formats, {item, character("??")}, records);
    }
}

TEST(IoReadDifferential, PositioningAndControl) {
    const std::vector<std::string> records = {"1234567890", "12", "", "1 3 5 7 9 ", "-1-2-3-4-5"};
    expect_same_reads(
        {"(I2,2X,I2)",        "(T3,I2)",     "(T3,I2,TL4,I2)", "(TR1,I2,I2)", "(I2,T1,I2)",
         "(I2/I2)",           "(I2,:,I2)",   "(2(I1,1X))",     "(I1,10X,I1)", "(X,I1,I1)",
         "(I1,T20,I1)",       "('ab',I2)",   "(I2,$)",         "(I2,I2,$)",   "(S,SP,SS,I2,I2)",
         "(1X,2(I1,TL1),I2)", "(2(I2))",     "(I2)",           "(I2,/)",      "(/,I2)",
         "(T11,I1)",          "(TL5,I2,I2)", "(3HABC,I2)",     "(I2,8X,I2)",  "(:,I2)",
         "(:,I2,:,I1)"},
        {kInteger, kInteger}, records);
}

TEST(IoReadDifferential, MixedItemsAndReversion) {
    const std::vector<Item> items = {character("?????"), kInteger, kReal, kLogical, kDouble};
    expect_same_reads({"(A5,I3,F6.2,L2,D10.3)", "(A,I3,F6.2,L2,D10.3)", "(A5/I3)",
                       "(A5,I3,F6.2,L2)", "(A5,I3,(F6.2,L2))", "(A2,I2,F5.1,L1,E9.2)"},
                      items,
                      {"SWAN 12 -3.25 T  1.5D+02", "ab12-1.5e1T  0.1", "", "SWAN",
                       "abcdefghijklmnopqrstuvwxyz0123456789"});
}

TEST(IoReadDifferential, BadFormats) {
    expect_same_reads(
        {"(I)",      "(F5)",      "(Q5)",     "(I5",       "I5)",       "(F0.2)",    "(E0.2)",
         "(A0)",     "(L0)",      "(I-1)",    "(F5.)",     "(5)",       "(T)",       "(TL)",
         "(X5)",     "()",        "(I5,,I5)", "('ab)",     "(*)",       "(2*I2)",    "(G0)",
         "(D0.1)",   "(I5.6)",    "(DT)",     "(DT'abc')", "(DT(1,2))", "(I5.)",     "(I0.2)",
         "(+X, I3)", "(P, F5.1)", "(1PI5)",   "(Hx, I3)",  "(9Hab)",    "(G0.)",     "(E10.3E)",
         "(I3, ())", "(2(), I3)", "(*('x'))", "($, I5)",   "(I5, $)",   "(DP, F5.1)"},
        {kInteger, kReal}, {"12345", ""});
}

// B, O and Z read the bits of any item, as gfortran's default -std=gnu
// allows, into the first byte of a CHARACTER item, and G reads any type.
// Not into a LOGICAL: gfortran keeps the bit pattern there, which a bool
// cannot hold.
TEST(IoReadDifferential, RadixAndGeneral) {
    const std::vector<std::string> records = {
        "",    "   ",      "101",       "-101",     "+7", "-",
        "1 1", "777",      "8",         "ff",       "FF", "fg",
        "zz",  "FFFFFFFF", "100000000", "7FFFFFFF", "1",  "FFFFFFFFFFFFFFFFF"};
    for (const Item& item : {kInteger, kReal, kDouble, character("????")}) {
        expect_same_reads({"(B8)", "(BZ,B8)", "(O6)", "(Z4)", "(Z8)", "(BZ,Z8)", "(Z16)", "(Z20)",
                           "(B70)", "(O30)"},
                          {item}, records);
    }
    const std::vector<std::string> general = {"12", " T", ".true.", "x", "1 2", "", "-3", "F"};
    expect_same_reads({"(G6)", "(G6.2)", "(2G3)", "(G2)"}, {kInteger, kLogical}, general);
    expect_same_reads({"(G6)", "(G6.2)", "(G2)"}, {character("????"), kDouble}, general);
}

TEST(IoReadDifferential, RoundingAndSpecialForms) {
    const std::vector<std::string> numbers = {
        "0.1",   "-0.1", "1.00000001", "3.14159265358979",    "123456789",
        "1e-50", "1e39", "-1e39",      "0.33333333333333333", "1,5",
        "2.5"};
    const std::vector<std::string> rounding = {
        "(RU,F10.3)", "(RD,F10.3)", "(RZ,F10.3)",   "(RN,F10.3)", "(RC,F10.3)",
        "(RP,F10.3)", "(RU,E12.4)", "(RD,1PE12.4)", "(DC,F10.3)", "(DC,DP,F10.3)"};
    const std::vector<std::string> special = {
        "NaN( )",  "nan(a b)",  "NaN(abc)",  "NaN)",          "NaN(x))",   "inf()",
        "NAN(",    "nan(1)",    "NaN 1",     "inf x",         "  NaN",     "NaN(q",
        "-inf",    "+Infinity", "INFINITYx", "1.5E 3",        "1.5E99999", "1.5E-99999",
        "1E10000", "1E9999",    "1E-10000",  "1D99999999999", "1.5E3x",    "1.5E+",
        "1.5E",    "1.5D-",     "1 5E1",     "1.5E 1 ",       "NaN(a-b)"};
    const std::vector<std::string> special_formats = {"(F10.0)",    "(BZ,F10.0)", "(E12.3)",
                                                      "(BZ,E12.3)", "(F4.0)",     "(F14.2)"};
    for (const Item& item : {kReal, kDouble}) {
        expect_same_reads(rounding, {item}, numbers);
        expect_same_reads(special_formats, {item}, special);
    }
}

// Random values as a WRITE with %g would show them, read back with F, E,
// D and G edit descriptors, which convert them as strtod and strtof do.
TEST(IoReadDifferential, RandomDecimals) {
    std::mt19937_64 random(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp)
    std::vector<std::string> records;
    std::array<char, 64> text{};
    for (int i = 0; i < 1500; ++i) {
        const double value = std::bit_cast<double>(random());
        const auto precision = static_cast<int>(random() % 25) + 1;
        (void)std::snprintf(text.data(), text.size(), "%.*g", precision, value);
        records.emplace_back(text.data());
        const float single = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
        (void)std::snprintf(text.data(), text.size(), "%.*e", precision % 12,
                            static_cast<double>(single));
        records.emplace_back(text.data());
    }
    for (int i = 0; i < 500; ++i) {
        // Digit strings with an implied decimal point and exponent letters.
        std::string digits = (random() % 2) != 0 ? "-" : "";
        const auto count = static_cast<int>(random() % 20) + 1;
        for (int j = 0; j < count; ++j) {
            digits += static_cast<char>('0' + random() % 10);
        }
        const std::array<std::string_view, 5> exponents = {"", "E", "D", "e+", "-"};
        const std::string_view letter = exponents.at(random() % exponents.size());
        if (!letter.empty()) {
            digits += std::string(letter) + std::to_string(random() % 40);
        }
        records.push_back(digits);
    }
    EXPECT_EQ(
        count_differences(
            {"(F40.0)", "(E40.7)", "(D40.3)", "(G40.10)", "(F40.5)", "(3PF40.2)", "(-1PE40.0)"},
            {kReal}, records) +
            count_differences({"(F40.0)", "(E40.7)", "(F40.5)", "(2PD40.2)"}, {kDouble}, records),
        0);
}

// List-directed input: separators, null values, repeat counts and slashes,
// with every type after every other.
TEST(IoListReadDifferential, Integers) {
    const std::vector<std::string> records = {"",
                                              " ",
                                              "1",
                                              " 12 ",
                                              "1,2",
                                              "1 2",
                                              "1, 2",
                                              "1 ,2",
                                              "1 , 2",
                                              "1\t2",
                                              "\t1",
                                              ",2",
                                              ", 2",
                                              " ,2",
                                              ",,",
                                              ",,3",
                                              "1,,2",
                                              "1,",
                                              "1/",
                                              "/",
                                              "1 /",
                                              "1,/",
                                              "1/2",
                                              "2*5",
                                              "2*",
                                              "2*,3",
                                              "3*7 8",
                                              "2* 5",
                                              "2*-5",
                                              "2*+5",
                                              "0*5",
                                              "*5",
                                              "2**5",
                                              "1*",
                                              "1*1*1",
                                              "99999999999*1",
                                              "200000000*1",
                                              "200000001*1",
                                              "-2147483648",
                                              "2147483647",
                                              "2147483648",
                                              "-2147483649",
                                              "99999999999999999999",
                                              "+5",
                                              "-5",
                                              "- 5",
                                              "+",
                                              "-",
                                              "+,",
                                              "1.5",
                                              "1e2",
                                              "12a",
                                              "a",
                                              "1;2",
                                              "1 ;2",
                                              "1 ; 2",
                                              "1\n2",
                                              "1\n\n2",
                                              "\n1",
                                              "1 2 3 4",
                                              "'1'",
                                              "1\r2",
                                              "1\r\n2",
                                              "007",
                                              "-0"};
    expect_same_reads({"*"}, {kInteger, kInteger}, records);
    expect_same_reads({"*"}, {kInteger, kInteger, kInteger}, records);
    expect_same_reads({"*"}, {kInteger}, records);
}

TEST(IoListReadDifferential, Reals) {
    const std::vector<std::string> records = {"1",           "1.5",      "-1.5",
                                              "+.5",         ".5",       ".",
                                              "+.",          "-",        "+",
                                              "1e5",         "1E5",      "1d5",
                                              "1D-5",        "1q5",      "1Q+5",
                                              "1+5",         "1-5",      "1.5+5",
                                              "1.e5",        "1e",       "1e+",
                                              "1e+x",        "e5",       "1.5e",
                                              "inf",         "-inf",     "+Inf",
                                              "infinity",    "INFINITY", "infinit",
                                              "infx",        "inf,1",    "-Infinity 2",
                                              "nan",         "NaN",      "-nan",
                                              "+NAN",        "nan()",    "nan(abc)",
                                              "nan(a b)",    "nan(",     "nan(x)y",
                                              "na",          "nanx",     "i",
                                              "n",           "2*1.5",    "2*",
                                              "2*inf",       "2*-1",     "2*.5",
                                              "2*nan",       "2*x",      "3*1.5 2",
                                              "1.5 2.5",     "1.5,2.5",  "1.5/",
                                              "1e400",       "-1e400",   "1e-400",
                                              "1e-50",       "1e39",     "3.4028236e38",
                                              "0x10",        "1.5.5",    "1..5",
                                              "..5",         "1.5e5.5",  "1,5",
                                              "5*",          "1.5;2",    "1.5 ;2",
                                              "2*1.5 2*2.5", "1 2",      "  -0.0  ",
                                              "-0",          ".e5",      "1.2345678901234567890123",
                                              "0.1",         "16777217", "9007199254740993",
                                              "1.5x",        "1.5\n2.5", "\n\n1.5",
                                              ",1.5",        "1.5,,2.5", "1*1.5",
                                              "0*1.5",       "2*+",      "2*-.5e1"};
    expect_same_reads({"*"}, {kReal, kReal}, records);
    expect_same_reads({"*"}, {kDouble, kDouble}, records);
    expect_same_reads({"*"}, {kReal, kDouble}, records);
    expect_same_reads({"*"}, {kDouble, kReal}, records);
}

TEST(IoListReadDifferential, Logicals) {
    const std::vector<std::string> records = {
        "T",
        "F",
        "t",
        "f",
        ".T",
        ".F",
        ".TRUE.",
        ".false.",
        "TRUE",
        "true",
        "  T",
        "x",
        "",
        " ",
        ".",
        ".x",
        "1",
        "Tx",
        "Tx,F",
        "T,F",
        "F T",
        ".F.T",
        "2*T",
        "2*",
        "2*.F",
        "T/",
        "tx(1)",
        "tx=1",
        "t(1) F",
        "f=",
        "T F",
        "!",
        "0*T",
        "2*x",
        "Txyz F",
        ",T",
        "T,,F",
        "2*,T",
        "3*T F",
        "2*T F",
        "Tx(",
        "t=",
        ".t.f",
        "T\nF",
        "\nT",
        "T\r\nF",
        ".",
        "T;F",
        "2*\n",
        "12*T",
        "2x*T",
        "200000001*T",
        "Txxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx T"};
    expect_same_reads({"*"}, {kLogical, kLogical}, records);
    expect_same_reads({"*"}, {kLogical, kLogical, kLogical}, records);
}

TEST(IoListReadDifferential, Characters) {
    const std::vector<std::string> records = {
        "abc",       "'abc'",  "\"abc\"",       "'a''b'",  "\"a\"\"b\"", "'a\"b'",
        "ab'c",      "a,b",    "a b",           "'a,b'",   "'a b'",      "'unterminated",
        "'ab'c",     "12",     "2*ab",          "2*'ab'",  "2*",         "2*,x",
        "12ab",      "1*",     "' '",           "''",      "a/b",        "'a/b'",
        ",",         ", ab",   "'a\nb'",        "'ab\n'",  "abcdefghij", "'abcdefghij'",
        "2*abcdefg", "0*a",    "3*x y",         "'a' 'b'", "'a''",       "a'b'c",
        "\"a'b\"",   "'a'b",   "'a';'b'",       "a;b",     "  'x'  ",    "a\tb",
        "2*\"q\"",   "x\ny",   "\nx",           "2 3",     "1*x",        "'a\r\nb'",
        "/",         "'ab' /", "99999999999*a", "a\r\nb"};
    for (const std::size_t length : {1, 3, 5}) {
        expect_same_reads({"*"}, {character(std::string(length, '?')), character("???")}, records);
    }
}

// Bytes above 127 are negative characters to libgfortran, so 0xFF in an
// internal file is the end of the file.
TEST(IoListReadDifferential, BytesAboveAscii) {
    const std::vector<std::string> records = {
        "\xe9",    "a\xe9 b", "'\xe9'", "\xff",  "a\xff b",   "'a\xffz'", "'\xff'",
        "1\xff 2", "\x80",    "2*\xff", "t\xff", "tx\xe9(1)", "1.5\xff",  "\xff 1"};
    expect_same_reads({"*"}, {character("???"), character("???")}, records);
    expect_same_reads({"*"}, {kInteger, kInteger}, records);
    expect_same_reads({"*"}, {kReal, kReal}, records);
    expect_same_reads({"*"}, {kLogical, kLogical}, records);
    expect_same_reads({"*"}, {kLogical, character("???")}, records);
}

TEST(IoListReadDifferential, MixedItems) {
    const std::vector<Item> items = {character("?????"), kInteger, kReal, kLogical, kDouble};
    expect_same_reads({"*"}, items,
                      {"'SWAN' 12 -3.25 T 1.5D+02",
                       "SWAN,12,-3.25,T,1.5D+02",
                       "a 1 2 T 3",
                       ", , , , ",
                       ",,,,",
                       "/",
                       "a 2*1",
                       "2*a 1",
                       "a 1 2*1.5",
                       "a 1 1.5 2*T",
                       "a 2*",
                       "a 4*",
                       "5*",
                       "5*,",
                       "a 1 1.5 T 2 extra",
                       "a 1 1.5 T",
                       "a\n1\n1.5\nT\n2",
                       "a 1 x",
                       "a 1.5",
                       "a 1 T",
                       "a 1 1.5 T x",
                       "a 1 1.5 1 2",
                       "'a' 1, 1.5 /",
                       "1 2 3 4 5"});
    expect_same_reads({"*"}, {kInteger, kReal, kDouble},
                      {"2*1", "3*1", "1 2*1.5", "1 2*1", "3*", "1 2*", "1 1.5 2", "1 1.5 3*2"});
    expect_same_reads({"*"}, {kLogical, kInteger}, {"2*T", "2*1", "T 2*1", "tx(1)", "tx=1", "f(5"});
    expect_same_reads({"*"}, {kLogical, character("????")},
                      {"tx(1)", "tx=1", "t(1) F", "2*,tx(1)", "2*,tx=1"});
    expect_same_reads({"*"}, {kLogical, kLogical, kLogical, character("????")},
                      {"2*,tx(1)", "2*,tx(1) 'x'"});
}

// A statement without IOSTAT= that fails ends the program with
// libgfortran's message and exit status 2.
TEST(IoReadDifferential, UnhandledErrorsEndTheProgram) {
    for (const auto& [format, record] :
         std::vector<std::pair<std::string, std::string>>{{"(I5)", "12a"},
                                                          {"(F5.1)", "1.5x"},
                                                          {"(L2)", "x"},
                                                          {"(2I5)", "1"},
                                                          {"(I)", "1"},
                                                          {"*", "12a"},
                                                          {"*", "1"},
                                                          {"*", "1;2"},
                                                          {"*", "0*1"}}) {
        const Exit reference = run_child(
            [&] { (void)reference_read_internal(format, {kInteger, kInteger}, record, false); });
        const Exit port = run_child(
            [&] { (void)port_read_internal(format, {kInteger, kInteger}, record, false); });
        EXPECT_EQ(port.status, reference.status) << format;
        EXPECT_EQ(port.out, reference.out) << format;
        EXPECT_EQ(runtime_error_message(port.err), runtime_error_message(reference.err)) << format;
    }
}

}  // namespace
}  // namespace barracuda::differential::io
