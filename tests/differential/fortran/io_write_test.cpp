// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Formatted internal WRITE statements through fortran::write_internal and
// through gfortran's runtime (io_probe.f90.in), compared byte for byte over
// sweeps of edit descriptors and values.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "io_probe.hpp"

namespace barracuda::differential::io {
namespace {

// Runs WRITE (record, format) items both ways. The record starts as '#'
// bytes, so that what a statement leaves unwritten shows.
std::string write_difference(std::string_view format, const std::vector<Item>& items,
                             std::size_t length = 80, bool handled = true) {
    const std::string record(length, '#');
    const Result reference = reference_write_internal(format, items, record, handled);
    const Result port = port_write_internal(format, items, record, handled);
    const std::string diff = difference(port, reference);
    if (diff.empty()) {
        return {};
    }
    return "WRITE (" + std::string(format) + ") " + describe(items) + diff;
}

void expect_same_write(std::string_view format, const std::vector<Item>& items,
                       std::size_t length = 80) {
    EXPECT_EQ(write_difference(format, items, length), "");
}

// Writes all values with one descriptor into a record, and on a difference
// finds the values that differ one at a time. Returns the number of values
// that differ, after reporting the first few.
int count_differences(const std::string& descriptor, const std::vector<Item>& values,
                      std::size_t width) {
    const std::string format = "(" + std::to_string(values.size()) + "(" + descriptor + ", '|'))";
    const std::size_t length = values.size() * (width + 1);
    if (write_difference(format, values, length).empty()) {
        return 0;
    }
    int differences = 0;
    const std::string single = "(" + descriptor + ")";
    for (const Item& value : values) {
        const std::string diff = write_difference(single, {value}, width);
        if (!diff.empty()) {
            if (differences < 5) {
                ADD_FAILURE() << diff;
            }
            ++differences;
        }
    }
    if (differences == 0) {
        ADD_FAILURE() << "only the whole record differs: " << format;
    }
    return differences;
}

void expect_same_sweep(const std::vector<std::string>& descriptors, const std::vector<Item>& values,
                       std::size_t width) {
    int differences = 0;
    for (const std::string& descriptor : descriptors) {
        differences += count_differences(descriptor, values, width);
    }
    EXPECT_EQ(differences, 0) << "values differ over " << descriptors.size() << " descriptors";
}

// Special values, ties at every scale, then random values: random bit
// patterns cover every exponent, and random decimals the usual magnitudes.
template <typename T>
std::vector<T> real_values(int random_count) {
    using limits = std::numeric_limits<T>;
    const auto t = [](double v) { return static_cast<T>(v); };
    std::vector<T> values = {T{0},
                             -T{0},
                             limits::infinity(),
                             -limits::infinity(),
                             limits::quiet_NaN(),
                             -limits::quiet_NaN(),
                             limits::denorm_min(),
                             -limits::denorm_min(),
                             limits::min(),
                             limits::max(),
                             limits::lowest(),
                             limits::epsilon(),
                             T{1},
                             T{-1},
                             t(0.1),
                             t(-0.1),
                             T{1} / T{3},
                             T{2} / T{3},
                             t(9.999999),
                             t(99.99),
                             t(0.0999),
                             t(0.995),
                             t(0.9995)};
    // Exact binary values with a 5 where they round: ties.
    for (int k = 0; k < 24; ++k) {
        values.push_back(T(k) + T{0.5});
        values.push_back(std::ldexp(T(2 * k + 1), -4));
        values.push_back(-(T(k) + T{0.5}) * T{10});
        values.push_back((T(k) + T{0.5}) * T{1000});
    }
    for (int e = limits::min_exponent10 - 1; e <= limits::max_exponent10; ++e) {
        values.push_back(std::pow(T{10}, T(e)));
    }
    std::mt19937_64 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same values every run
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    std::uniform_int_distribution<Bits> bits;
    std::uniform_real_distribution<T> mantissa(T{1}, T{10});
    std::uniform_int_distribution<int> exponent(-6, 8);
    for (int i = 0; i < random_count; ++i) {
        values.push_back(std::bit_cast<T>(bits(rng)));
        const T v = mantissa(rng) * std::pow(T{10}, T(exponent(rng)));
        values.push_back(i % 2 == 0 ? v : -v);
    }
    return values;
}

std::vector<Item> real_items(int random_count) {
    std::vector<Item> items;
    for (const float v : real_values<float>(random_count)) {
        items.push_back(real(v));
    }
    return items;
}

std::vector<Item> real8_items(int random_count) {
    std::vector<Item> items;
    for (const double v : real_values<double>(random_count)) {
        items.push_back(real8(v));
    }
    return items;
}

// Fw.d, or F0.d when minimal, whose fields can be hundreds of digits long.
std::vector<std::string> fixed_descriptors(bool minimal) {
    std::vector<std::string> descriptors;
    for (const int w : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 40, 60}) {
        for (const int d : {0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30}) {
            if ((w == 0) == minimal && (d < w || w == 0)) {
                descriptors.push_back("F" + std::to_string(w) + "." + std::to_string(d));
            }
        }
    }
    return descriptors;
}

std::vector<std::string> exponent_descriptors(const std::string& name) {
    std::vector<std::string> descriptors;
    for (const int w : {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 45}) {
        for (const int d : {0, 1, 2, 3, 4, 5, 6, 8, 10, 16, 17, 20}) {
            if (d >= w) {
                continue;
            }
            const std::string base = name + std::to_string(w) + "." + std::to_string(d);
            descriptors.push_back(base);
            for (const int e : {1, 2, 3, 4}) {
                descriptors.push_back(base + "E" + std::to_string(e));
            }
        }
    }
    return descriptors;
}

TEST(IoWriteDifferential, FixedPointReals) {
    expect_same_sweep(fixed_descriptors(false), real_items(150), 60);
    expect_same_sweep(fixed_descriptors(true), real_items(150), 80);
}

TEST(IoWriteDifferential, FixedPointDoubles) {
    expect_same_sweep(fixed_descriptors(false), real8_items(150), 60);
    expect_same_sweep(fixed_descriptors(true), real8_items(150), 400);
}

TEST(IoWriteDifferential, ExponentReals) {
    for (const char* name : {"E", "ES", "EN", "D"}) {
        expect_same_sweep(exponent_descriptors(name), real_items(60), 45);
    }
}

TEST(IoWriteDifferential, ExponentDoubles) {
    for (const char* name : {"E", "ES", "EN", "D"}) {
        expect_same_sweep(exponent_descriptors(name), real8_items(60), 45);
    }
}

TEST(IoWriteDifferential, GeneralReals) {
    expect_same_sweep(exponent_descriptors("G"), real_items(80), 45);
    expect_same_sweep(exponent_descriptors("G"), real8_items(80), 45);
}

// Width 0 asks for the shortest field, where gfortran allows it.
TEST(IoWriteDifferential, MinimalWidthReals) {
    std::vector<std::string> descriptors = {"G0", "E0", "ES0", "EN0", "D0", "F0"};
    for (const char* name : {"F0.", "E0.", "ES0.", "EN0.", "D0.", "G0."}) {
        for (const int d : {0, 1, 2, 3, 5, 8, 17}) {
            descriptors.push_back(name + std::to_string(d));
        }
    }
    descriptors.emplace_back("E0.3E2");
    descriptors.emplace_back("G0.3E3");
    expect_same_sweep(descriptors, real_items(100), 70);
    expect_same_sweep(descriptors, real8_items(100), 400);
}

TEST(IoWriteDifferential, ScaleFactors) {
    std::vector<std::string> descriptors;
    for (const int k : {-30, -20, -8, -3, -2, -1, 0, 1, 2, 3, 4, 5, 8}) {
        const std::string p = std::to_string(k) + "P, ";
        for (const char* edit : {"F10.3", "F12.0", "F0.2", "E12.4", "E12.4E3", "D15.6", "G12.4",
                                 "G15.6E2", "ES12.4", "EN12.4", "E0.4", "G0.4", "E10.0"}) {
            descriptors.push_back(p + edit);
        }
    }
    expect_same_sweep(descriptors, real_items(40), 60);
    expect_same_sweep(descriptors, real8_items(40), 400);
}

TEST(IoWriteDifferential, SignAndRoundingModes) {
    std::vector<std::string> descriptors;
    for (const char* mode : {"S", "SP", "SS", "RU", "RD", "RZ", "RN", "RC", "RP", "DC", "SP, RZ"}) {
        for (const char* edit : {"F10.3", "F0.1", "E12.4", "ES12.3", "EN12.3", "G12.4", "G0",
                                 "F6.0", "E9.1E1", "I6", "I0"}) {
            descriptors.push_back(std::string(mode) + ", " + edit);
        }
    }
    const std::vector<Item> values = real_items(40);
    std::vector<Item> reals;
    std::vector<Item> integers;
    for (const Item& v : values) {
        reals.push_back(v);
        integers.push_back(integer(static_cast<std::int32_t>(std::fmod(v.real, 1e6F))));
    }
    std::vector<std::string> real_descriptors;
    std::vector<std::string> integer_descriptors;
    for (const std::string& d : descriptors) {
        (d.find('I') == std::string::npos ? real_descriptors : integer_descriptors).push_back(d);
    }
    expect_same_sweep(real_descriptors, reals, 60);
    expect_same_sweep(real_descriptors, real8_items(40), 400);
    expect_same_sweep(integer_descriptors, integers, 30);
}

std::vector<Item> integer_items() {
    constexpr std::int32_t kMin = std::numeric_limits<std::int32_t>::min();
    constexpr std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    std::vector<Item> items;
    for (const std::int32_t v :
         {0,    1,   -1,   7,     -7,     9,     10,     42,   -42,  99,      100,
          -100, 999, 1000, 12345, -12345, 99999, 100000, kMax, kMin, kMin + 1}) {
        items.push_back(integer(v));
    }
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same values every run
    std::uniform_int_distribution<std::int32_t> any(kMin, kMax);
    std::uniform_int_distribution<std::int32_t> small(-5000, 5000);
    for (int i = 0; i < 60; ++i) {
        items.push_back(integer(any(rng)));
        items.push_back(integer(small(rng)));
    }
    return items;
}

TEST(IoWriteDifferential, Integers) {
    std::vector<std::string> descriptors = {"I0", "B0", "O0", "Z0", "G0", "I0.0", "I0.5"};
    for (const int w : {1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 15, 20, 33, 40}) {
        const std::string ws = std::to_string(w);
        for (const char* name : {"I", "B", "O", "Z", "G"}) {
            descriptors.push_back(name + ws);
        }
        descriptors.push_back("G" + ws + ".3");
        for (const int m : {0, 1, 2, 3, 5, 8, 12, 32}) {
            if (m <= w) {
                for (const char* name : {"I", "B", "O", "Z"}) {
                    descriptors.push_back(name + ws + "." + std::to_string(m));
                }
            }
        }
    }
    expect_same_sweep(descriptors, integer_items(), 40);
    std::vector<std::string> signed_descriptors;
    for (const char* mode : {"SP, ", "SS, ", "S, "}) {
        for (const char* edit : {"I5", "I0", "I6.4", "I1", "G8"}) {
            signed_descriptors.push_back(mode + std::string(edit));
        }
    }
    expect_same_sweep(signed_descriptors, integer_items(), 12);
}

TEST(IoWriteDifferential, LogicalsAndCharacters) {
    std::vector<std::string> logical_descriptors = {"L", "G0", "L0"};
    for (const int w : {1, 2, 3, 7}) {
        logical_descriptors.push_back("L" + std::to_string(w));
        logical_descriptors.push_back("G" + std::to_string(w) + ".2");
    }
    expect_same_sweep(logical_descriptors, {logical(true), logical(false)}, 8);

    std::vector<std::string> character_descriptors = {"A", "G0"};
    for (const int w : {1, 2, 3, 5, 8, 12}) {
        character_descriptors.push_back("A" + std::to_string(w));
        character_descriptors.push_back("G" + std::to_string(w));
    }
    const std::vector<Item> strings = {character(""), character("x"), character("abc"),
                                       character("'quoted' \"text\""),
                                       character("a longer value with blanks   ")};
    expect_same_sweep(character_descriptors, strings, 40);
}

TEST(IoWriteDifferential, Literals) {
    for (const char* format :
         {"('abc')", "(\"abc\")", "('it''s', \"say \"\"hi\"\"\")", "('')", "(3Habc, 2HA')",
          "(1H , 'x')", "('a', 'b', 3X, 'c')", "(2('ab'))", "(2(2('xy', 1X)))", "('$', A)",
          "(A, $)", "('a' 'b')", "(' ** ', A, ': ',A)", "(A, ': ',A)"}) {
        expect_same_write(format, {character("item"), character("next")});
        expect_same_write(format, {});
    }
}

// The SWAN formats with each kind of positioning, and the T, TL, TR and X
// edge cases.
TEST(IoWriteDifferential, Positioning) {
    const std::vector<Item> items = {character("ab"), integer(42), real(1.5F), character("z")};
    for (const char* format :
         {"(A, 3X, I4, F6.2, A)", "(T10, A, T2, I4, TL3, F6.2, TR2, A)", "(A, T1, I4, F6.2, A)",
          "(TL5, A, I4, F6.2, A)", "(A, TL10, I4, F6.2, A)", "(A, 10X)", "(A, 5X, I4, F6.2, A, 5X)",
          "(T20, A, T5, I4, T30, F6.2, T1, A)", "(A, TR0, I4, X, F6.2, 0X, A)",
          "(A, TR3, TL2, I4, F6.2, A)", "(1X, A, T3, I4, F6.2, 3X, A, T60)",
          "(T70, A, I4, F6.2, A)", "(T79, A, I4)", "(A/I4/F6.2/A)", "(A, :, 5X, I4)"}) {
        expect_same_write(format, items);
        expect_same_write(format, items, 200);
    }
}

TEST(IoWriteDifferential, RepeatsAndReversion) {
    std::vector<Item> integers;
    for (int i = 1; i <= 7; ++i) {
        integers.push_back(integer(i * 11));
    }
    for (const char* format :
         {"(I4)", "(3I4)", "(2(I3, 1X))", "('<', 2(I3, ','), '>')", "(I2, 2(I3, :, ','))",
          "(I2, (I3, ','), 2(I4))", "(I3, 2(1X, 2(I2, ':')))", "(10I4)", "(I4, :)", "(:, I4)",
          "(I4/)", "(/I4)", "(2(/), I4)", "(I4, :, 'x')", "(I4, 'x', :)", "(2(I4), 3(:, 'x'))",
          "(('a', I3))", "(3(I3), (2X, I2))"}) {
        for (const std::size_t n :
             {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{7}}) {
            const std::vector<Item> list(integers.begin(), integers.begin() + n);
            expect_same_write(format, list);
            expect_same_write(format, list, 12);
        }
    }
}

TEST(IoWriteDifferential, Errors) {
    const std::vector<Item> items = {integer(5), real(1.5F), character("abc"), logical(true)};
    for (const char* format : {"(I5)",
                               "(F5.1)",
                               "(I5, I5)",
                               "(A, I3)",
                               "(L2, F4.1)",
                               "(I3, F5.1, A, L2, I3)",
                               "('no data')",
                               "(I5, Q)",
                               "(I5",
                               "I5)",
                               "(I5,, F5.1)",
                               "(I)",
                               "(F5)",
                               "(E10)",
                               "(D10.3E2)",
                               "(0P, -3P)",
                               "(3P, E10.2)",
                               "(-2P, E10.2)",
                               "(I5.6, F5.1)",
                               "(A0)",
                               "(T0, I3)",
                               "(TL, I3)",
                               "(5)",
                               "(X, I3)",
                               "(2X3)",
                               "(I3, 'unterminated)",
                               "()",
                               "(DT)",
                               "(BN, BZ, I3, F5.1, A, L2)",
                               "(I5, *(F5.1))",
                               "(I5, *(F5.1, A))",
                               "(0I3)",
                               "(I999999999999)",
                               "(F5.1.2)",
                               "(EN0.3)",
                               "(E0.0)",
                               "(F0.0, F5.1)",
                               "(+X, I3)",
                               "(-, I3)",
                               "('abc'",
                               "(*(Q))",
                               "(*('x'))",
                               "(P, F5.1)",
                               "(Hx, I3)",
                               "(H",
                               "(I3,",
                               "(",
                               "(1PI5)",
                               "(1PA3)",
                               "(9Hab)",
                               "(G0.)",
                               "(G0.x)",
                               "(E10.3E)",
                               "(E10.3Ex)",
                               "(DT'abc')",
                               "(DT(1,2))",
                               "(DT'x'(3))",
                               "(DT(1,)",
                               "(DT(1;2))",
                               "(DT(a))",
                               "(I5.)",
                               "('a'",
                               "(3X",
                               "(2(), I3)",
                               "(I3, ())",
                               "(I3, 2('x'))",
                               "(G, I3)",
                               "(E, I3)",
                               "(D)",
                               "(EN)",
                               "(ES)",
                               "(I3, 2/, I3)",
                               "(1P)",
                               "(2P, 1X, F5.1)"}) {
        expect_same_write(format, items);
        expect_same_write(format, items, 6);
    }
}

// B, O and Z write the bits of any item, as gfortran's default -std=gnu
// allows. Not of a zero-length character, where libgfortran reads the byte
// after it.
TEST(IoWriteDifferential, RadixOfEveryType) {
    const std::vector<Item> items = {
        integer(0),    integer(-1),   integer(std::numeric_limits<std::int32_t>::min()),
        real(1.5F),    real(-0.0F),   real8(-2.5),
        real8(1e300),  logical(true), logical(false),
        character("A")};
    for (const char* format : {"(B0)", "(B40)", "(O0)", "(O25)", "(Z0)", "(Z20)", "(Z8.8)", "(B1)",
                               "(Z0.0)", "(B0.0)", "(O3.0)", "(B33.33)"}) {
        for (const Item& item : items) {
            expect_same_write(format, {item});
        }
    }
    for (const char* format : {"(A)", "(10X, I3)", "(B20)", "(Z0)", "(I3, T20, I3)", "(A, 'x')"}) {
        expect_same_write(format, {character("abcdefghij"), integer(5)}, 6);
        expect_same_write(format, {integer(5), integer(6)}, 6);
    }
}

TEST(IoWriteDifferential, DecimalModesAndRoundingWithoutDigits) {
    const std::vector<Item> items = {real(2.5F), real8(-0.5), real(1234.5F), real8(9.5e-5)};
    for (const char* format :
         {"(DP, F6.2)", "(DC, F6.2, DP, F6.2)", "(DC, E12.3, DP, E12.3)", "(RU, ES10.0)",
          "(RD, E10.0)", "(RZ, D10.0)", "(RU, G10.0)", "(RU, 1PE10.0)", "(RN, E10.0)",
          "(RU, F10.0)", "(RC, EN10.0)", "(RD, -2P, E12.1)", "(RU, -15P, E30.20)"}) {
        for (const Item& item : items) {
            expect_same_write(format, {item});
        }
    }
}

// Writes the values list-directed into one record, and after a difference
// finds the values that differ one at a time, reporting the first few.
void expect_same_list(const std::vector<Item>& values, std::size_t width) {
    if (write_difference("*", values, (values.size() * width) + 1).empty()) {
        return;
    }
    int differences = 0;
    for (const Item& value : values) {
        const std::string diff = write_difference("*", {value}, width + 1);
        if (!diff.empty()) {
            if (differences < 5) {
                ADD_FAILURE() << diff;
            }
            ++differences;
        }
    }
    EXPECT_EQ(differences, 0) << "values differ";
    EXPECT_NE(differences, 0) << "only the whole record differs";
}

TEST(IoListWriteDifferential, Integers) {
    expect_same_list(integer_items(), 12);
}

TEST(IoListWriteDifferential, Reals) {
    expect_same_list(real_items(1000), 17);
}

TEST(IoListWriteDifferential, Doubles) {
    expect_same_list(real8_items(1000), 26);
}

// A blank starts the record and separates the items, except two CHARACTER
// items, which are not delimited.
TEST(IoListWriteDifferential, MixedItems) {
    const std::vector<std::vector<Item>> lists = {
        {},
        {logical(true), logical(false)},
        {character("a"), character("b")},
        {character("")},
        {character(""), character("")},
        {character("x"), character(""), character("y")},
        {integer(1), character("b"), character("c"), integer(2)},
        {character("a"), logical(true), character("b"), real(1.5F), character("c"), real8(2.5),
         character("d")},
        {character("it's"), character("\"quoted\""), character(" blanks ")},
        {real(-0.0F), real8(-0.0), integer(0), logical(false), character("end")}};
    for (const std::vector<Item>& items : lists) {
        expect_same_write("*", items);
    }
}

// An item that does not fit the rest of an internal record is an end of
// record condition, which leaves the record as far as it was written.
TEST(IoListWriteDifferential, RecordOverflow) {
    const std::vector<Item> items = {integer(-1),     real(2.5F),    character("abc"),
                                     character("de"), logical(true), real8(1e-300),
                                     integer(7)};
    for (std::size_t length = 1; length <= 80; ++length) {
        expect_same_write("*", items, length);
    }
}

TEST(IoWriteDifferential, UnhandledErrorsEndTheProgram) {
    for (const char* format : {"(I5)", "(I5, Q)", "(2I4)", "*"}) {
        const std::vector<Item> items = {real(1.5F), integer(1), integer(2), integer(3)};
        const Exit reference = run_child(
            [&] { (void)reference_write_internal(format, items, std::string(10, ' '), false); });
        const Exit port = run_child(
            [&] { (void)port_write_internal(format, items, std::string(10, ' '), false); });
        EXPECT_EQ(port.status, 2);
        EXPECT_EQ(reference.status, 2);
        EXPECT_EQ(port.err, runtime_error_message(reference.err)) << format;
    }
}

}  // namespace
}  // namespace barracuda::differential::io
