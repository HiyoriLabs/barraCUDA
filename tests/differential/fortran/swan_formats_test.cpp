// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Every format SWAN uses, against gfortran's runtime: the formats in its
// switched sources (swan_formats.hpp), and the formats it builds at run time
// in character variables. Each one parses in the modes SWAN uses it in,
// writes items of the types its data edit descriptors take as gfortran
// writes them, and, if a READ uses it, reads them back as gfortran does.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fortran/format.hpp"
#include "fortran/io.hpp"
#include "fortran/io_error.hpp"
#include "fortran/io_flags.hpp"
#include "io_probe.hpp"
#include "swan_formats.hpp"

#ifndef BARRACUDA_SWAN_SOURCES
// Only a build with the reference SWAN has the switched sources.
#define BARRACUDA_SWAN_SOURCES ""
#endif

namespace barracuda::differential::io {
namespace {

namespace fs = std::filesystem;
using fortran::detail::FormatCursor;
using fortran::detail::FormatNode;
using fortran::detail::IoStatus;
using fortran::detail::Mode;
using fortran::detail::ParsedFormat;
using fortran::detail::Token;

constexpr std::string_view kSources = BARRACUDA_SWAN_SOURCES;

const SwanSources& swan_sources() {
    static const SwanSources sources = scan_swan_sources(std::string(kSources));
    return sources;
}

// A format SWAN keeps in a character variable, as long as the variable.
struct VariableFormat {
    std::string variable;
    std::string text;
    bool read = false;
};

// Writes items into a character variable of length characters, as SWAN
// builds a format, and expects fortran::Io to write what gfortran writes.
std::string build(std::string_view format, const std::vector<Item>& items, std::size_t length) {
    const Result reference = reference_write_internal(format, items, std::string(length, ' '));
    const Result port = port_write_internal(format, items, std::string(length, ' '));
    EXPECT_EQ(difference(port, reference), "") << format << " " << describe(items);
    return reference.record;
}

// text assigned to a variable of length characters.
std::string assigned(std::string_view text, std::size_t length) {
    std::string value(text);
    value.resize(length, ' ');
    return value;
}

// The formats SWAN builds in character variables, for each value its
// commands allow, and the ones it assigns to them.
std::vector<VariableFormat> variable_formats() {
    std::vector<VariableFormat> formats;
    const auto add = [&](std::string_view variable, std::string text, bool read = false) {
        formats.push_back(
            {.variable = std::string(variable), .text = std::move(text), .read = read});
    };
    // swmod2.f declares these with LEN=40. swanpre1.f builds them from
    // OUTPUT OPTIONS with FORMAT 232, 242 and 252.
    constexpr std::size_t kLength = 40;
    std::vector<std::string> tables = {assigned("(E11.4)", kLength)};
    for (int field = 8; field <= 16; ++field) {
        tables.push_back(
            build("('(E', I2, '.', I1, ')')", {integer(field), integer(field - 7)}, kLength));
    }
    for (const std::string& table : tables) {
        add("FLT_TABLE", table);
    }
    add("FLT_BLOCK", assigned("(6E12.4)", kLength));
    add("FIX_SPEC", assigned("(200(1X,I4))", kLength));
    add("FLT_BLKP", assigned("(6E17.9)", kLength));
    for (const int length : {1, 6, 200, 9999}) {
        for (int decimals = 0; decimals <= 9; ++decimals) {
            add("FLT_BLOCK",
                build("('(', I4, '(1X,E', I2, '.', I1, '))')",
                      {integer(length), integer(decimals + 7), integer(decimals)}, kLength));
            add("FIX_SPEC", build("('(', I4, '(1X,I', I1, '))')",
                                  {integer(length), integer(decimals)}, kLength));
        }
    }
    // SBLKPT (swanout2.f) writes DEC_BLOCK into one character of WFORM1 to
    // WFORM3, and the table writers of swanout2.f (LEN=15) and swanparll.f
    // (LEN=18) write NUMDEC into FSTR.
    struct Template {
        std::string_view variable;
        std::string_view text;
        std::size_t length;
        std::size_t digit;
    };
    for (const Template& form :
         {Template{"WFORM1", "(A1, 2X, 151(I6))", 20, 15},
          Template{"WFORM2", "(1X,I4,1X, 151(F6.0))", 21, 17},
          Template{"WFORM3", "(5X, 151(F6.0))", 20, 11}, Template{"FSTR", "(F13.X)", 15, 6},
          Template{"FSTR", "(F11.X)", 18, 6}}) {
        for (int decimals = 0; decimals <= 9; ++decimals) {
            std::string text = assigned(form.text, form.length);
            text.replace(form.digit - 1, 1, build("(I1)", {integer(decimals)}, 1));
            add(form.variable, text);
        }
    }
    for (const std::size_t length : {15U, 18U}) {
        add("FSTR", assigned("(A18)", length));
        for (const std::string& table : tables) {
            add("FSTR", assigned(table, length));
        }
    }
    add("CRFORM", "(2F14.4)");
    add("CRFORM", "(2F12.6)");
    // NUMSTR's FORM, a CHARACTER*20.
    add("FORM", assigned("(I6)", 20));
    add("FORM", assigned("(F15.5)", 20));
    // REPARM's formats for READINP's FORMAT number, which INAR2D reads with.
    for (const std::string_view rform : {"(10X,12F5.0)", "(16F5.0)", "(12F6.0)", "(10F8.0)"}) {
        add("RFORM", std::string(rform), true);
    }
    return formats;
}

// The values items cycle through. The wide ones exercise rounding,
// overflow and the special values; the narrow ones fit SWAN's input
// fields, so that what a format writes reads back.
struct Values {
    std::vector<std::int32_t> integers;
    std::vector<double> reals;
    std::vector<std::string> texts;
    bool double_precision = false;
};

Values wide_values(bool double_precision) {
    return {
        .integers = {4151, -27, 0, 1234567, std::numeric_limits<std::int32_t>::min(), 99, -9999, 7},
        .reals = {-1234.5678, 0.012345678, 3.0e10, -0.0, 1.0, 9.99995e-5, 98765.4321, -7.5e-12, 0.5,
                  1.0e-40, 2.5e38, std::numeric_limits<double>::quiet_NaN(),
                  -std::numeric_limits<double>::infinity(), 41.51, 999.95, -0.05},
        .texts = {"SWAN", "significant wave height", "x", "Hs [m]  "},
        .double_precision = double_precision};
}

Values narrow_values() {
    return {.integers = {1, 7, 3, 0, 5, 9, 2},
            .reals = {1.5, -0.25, 3.0, 0.125, 12.0, -7.0},
            .texts = {"SWAN", "TEST"},
            .double_precision = false};
}

// The n-th item, for a data edit descriptor.
Item item_for(Token descriptor, std::size_t n, const Values& values) {
    switch (descriptor) {
        case Token::kA:
            return character(values.texts[n % values.texts.size()]);
        case Token::kL:
            return logical(n % 2 == 0);
        case Token::kI:
        case Token::kB:
        case Token::kO:
        case Token::kZ:
            return integer(values.integers[n % values.integers.size()]);
        default: {
            const double value = values.reals[n % values.reals.size()];
            return values.double_precision ? real8(value) : real(static_cast<float>(value));
        }
    }
}

// The items of a statement with format: one for each data edit descriptor
// that format control reaches, through one format reversion.
std::vector<Item> items_for(std::string_view format, Mode mode, const Values& values) {
    constexpr std::size_t kMaxItems = 256;
    constexpr int kMaxNodes = 10000;
    std::vector<Item> items;
    const auto parsed = std::make_shared<const ParsedFormat>(format, mode);
    if (!parsed->error().empty()) {
        return items;
    }
    FormatCursor cursor(parsed);
    IoStatus status(fortran::kIostat, nullptr);
    int reversions = 0;
    for (int nodes = 0; nodes < kMaxNodes && items.size() < kMaxItems; ++nodes) {
        const FormatNode* node = cursor.next(status);
        if (node == nullptr) {
            break;
        }
        if (cursor.reversion_flag) {
            cursor.reversion_flag = false;
            if (++reversions == 2) {
                break;
            }
        }
        if (fortran::detail::is_data_descriptor(node->format)) {
            items.push_back(item_for(node->format, items.size(), values));
        }
    }
    return items;
}

// The variables a READ of items starts with: blank, zero and false.
std::vector<Item> cleared(std::vector<Item> items) {
    for (Item& item : items) {
        item.text.assign(item.text.size(), ' ');
        item.integer = 0;
        item.real = 0.0F;
        item.real8 = 0.0;
    }
    return items;
}

// How SWAN uses a format, and the first place it does.
struct Use {
    std::string where;
    bool read = false;
};

// Each distinct format of the sources and the variables.
std::map<std::string, Use> distinct_formats() {
    std::map<std::string, Use> formats;
    const auto add = [&](const std::string& text, const std::string& where, bool read) {
        Use& use = formats.try_emplace(text, Use{.where = where, .read = false}).first->second;
        use.read = use.read || read;
    };
    for (const SwanFormat& format : swan_sources().formats) {
        add(format.text, format.where, format.read);
    }
    for (const VariableFormat& format : variable_formats()) {
        add(format.text, format.variable, format.read);
    }
    return formats;
}

// Empty when two files agree, and otherwise their first line that differs,
// after the last line before it that starts with '#', which names the
// format that wrote it.
std::string first_difference(const std::string& port, const std::string& reference) {
    if (port == reference) {
        return {};
    }
    std::istringstream port_lines(port);
    std::istringstream reference_lines(reference);
    std::string heading;
    for (int number = 1;; ++number) {
        std::string port_line;
        std::string reference_line;
        const bool more_port = static_cast<bool>(std::getline(port_lines, port_line));
        const bool more_reference =
            static_cast<bool>(std::getline(reference_lines, reference_line));
        if (!more_port && !more_reference) {
            return "the files differ at their end";
        }
        if (more_port != more_reference || port_line != reference_line) {
            return "line " + std::to_string(number) + " after \"" + heading +
                   "\"\n  port:     " + (more_port ? "\"" + port_line + "\"" : "<end>") +
                   "\n  gfortran: " + (more_reference ? "\"" + reference_line + "\"" : "<end>");
        }
        if (reference_line.starts_with('#')) {
            heading = reference_line;
        }
    }
}

// One statement of a test: a format with its items, after a heading
// record that names it in the file.
struct Statement {
    std::string where;
    std::string format;
    std::vector<Item> items;
    Item heading;
};

class SwanFormatsDifferential : public ::testing::Test {
protected:
    void SetUp() override {
        if (kSources.empty()) {
            GTEST_SKIP() << "This build has no reference SWAN.";
        }
        start_ = fs::current_path();
        root_ = start_ / "swan_formats_test" /
                ::testing::UnitTest::GetInstance()->current_test_info()->name();
        fs::remove_all(root_);
        fs::create_directories(dir(false));
        fs::create_directories(dir(true));
    }
    void TearDown() override {
        if (!start_.empty()) {
            fs::current_path(start_);
        }
    }

    [[nodiscard]] fs::path dir(bool port) const { return root_ / (port ? "port" : "gfortran"); }
    [[nodiscard]] fs::path file(bool port, int unit) const {
        return dir(port) / ("fort." + std::to_string(unit));
    }

    // Writes each statement's heading and items to unit with each runtime,
    // in its own directory, and expects the same results and files.
    void expect_same_writes(int unit, const std::vector<Statement>& statements) {
        fs::current_path(dir(false));
        std::vector<Result> expected;
        expected.reserve(statements.size());
        for (const Statement& statement : statements) {
            (void)reference_write(unit, "(A)", {statement.heading});
            expected.push_back(reference_write(unit, statement.format, statement.items));
        }
        (void)reference_close(unit);
        fs::current_path(dir(true));
        std::vector<Result> actual;
        actual.reserve(statements.size());
        {
            fortran::Io io;
            for (const Statement& statement : statements) {
                (void)port_write(io, unit, "(A)", {statement.heading});
                actual.push_back(port_write(io, unit, statement.format, statement.items));
            }
        }
        fs::current_path(start_);
        for (std::size_t i = 0; i < statements.size(); ++i) {
            EXPECT_EQ(difference(actual[i], expected[i]), "")
                << statements[i].where << ": WRITE " << statements[i].format << " "
                << describe(statements[i].items);
        }
        EXPECT_EQ(first_difference(file_bytes(file(true, unit).string()),
                                   file_bytes(file(false, unit).string())),
                  "");
    }

    fs::path start_;
    fs::path root_;
};

// The statements that write or read each format, with items from values.
std::vector<Statement> statements_for(const std::map<std::string, Use>& formats, Mode mode,
                                      const Values& values) {
    std::vector<Statement> statements;
    statements.reserve(formats.size());
    for (const auto& [format, use] : formats) {
        const std::string name =
            "#" + std::to_string(statements.size() + 1) + " " + use.where + " " + format;
        statements.push_back({.where = use.where,
                              .format = format,
                              .items = items_for(format, mode, values),
                              .heading = character(name)});
    }
    return statements;
}

TEST(SwanFormats, EveryFormatInTheSourcesParses) {
    if (kSources.empty()) {
        GTEST_SKIP() << "This build has no reference SWAN.";
    }
    const SwanSources& sources = swan_sources();
    EXPECT_EQ(sources.problems, std::vector<std::string>{});
    EXPECT_GE(sources.files, 79U);
    EXPECT_GE(sources.formats.size(), 1500U);
    for (const SwanFormat& format : sources.formats) {
        if (format.written) {
            EXPECT_EQ(ParsedFormat(format.text, Mode::kWriting).error(), "")
                << format.where << ": " << format.text;
        }
        if (format.read) {
            EXPECT_EQ(ParsedFormat(format.text, Mode::kReading).error(), "")
                << format.where << ": " << format.text;
        }
    }
}

TEST(SwanFormats, EveryFormatSwanBuildsParses) {
    if (kSources.empty()) {
        GTEST_SKIP() << "This build has no reference SWAN.";
    }
    std::set<std::string> variables;
    for (const VariableFormat& format : variable_formats()) {
        variables.insert(format.variable);
        EXPECT_EQ(ParsedFormat(format.text, format.read ? Mode::kReading : Mode::kWriting).error(),
                  "")
            << format.variable << " = " << format.text;
    }
    for (const std::string& variable : swan_sources().format_variables) {
        EXPECT_TRUE(variables.contains(variable)) << "SWAN takes formats from " << variable;
    }
}

TEST_F(SwanFormatsDifferential, EveryFormatWritesRealsAsGfortranWritesThem) {
    expect_same_writes(41, statements_for(distinct_formats(), Mode::kWriting, wide_values(false)));
}

TEST_F(SwanFormatsDifferential, EveryFormatWritesDoublesAsGfortranWritesThem) {
    expect_same_writes(42, statements_for(distinct_formats(), Mode::kWriting, wide_values(true)));
}

TEST_F(SwanFormatsDifferential, EveryReadFormatReadsAsGfortranReads) {
    std::map<std::string, Use> formats = distinct_formats();
    std::erase_if(formats, [](const auto& format) { return !format.second.read; });
    const std::vector<Statement> statements =
        statements_for(formats, Mode::kReading, narrow_values());
    ASSERT_GE(statements.size(), 30U);
    constexpr int kUnit = 43;
    fortran::Io io;
    for (const Statement& statement : statements) {
        // The input of each READ is a file of its own: what each runtime
        // writes with the format or, as gfortran cannot write (G12.0) on
        // output, one list-directed record for each item.
        fs::current_path(dir(false));
        const Result reference_input = reference_write(kUnit, statement.format, statement.items);
        if (reference_input.iostat != 0) {
            (void)reference_close(kUnit, "DELETE");
            for (const Item& item : statement.items) {
                (void)reference_write(kUnit, "*", {item});
            }
        }
        (void)reference_close(kUnit);
        const Result expected = reference_read(kUnit, statement.format, cleared(statement.items));
        (void)reference_close(kUnit);
        fs::current_path(dir(true));
        const Result port_input = port_write(io, kUnit, statement.format, statement.items);
        if (port_input.iostat != 0) {
            (void)io.close(kUnit, "DELETE");
            for (const Item& item : statement.items) {
                (void)port_write(io, kUnit, "*", {item});
            }
        }
        (void)io.close(kUnit);
        const Result actual = port_read(io, kUnit, statement.format, cleared(statement.items));
        (void)io.close(kUnit);
        fs::current_path(start_);
        const std::string context =
            statement.where + ": " + statement.format + " " + describe(statement.items);
        EXPECT_EQ(difference(port_input, reference_input), "") << "WRITE " << context;
        EXPECT_EQ(file_bytes(file(true, kUnit).string()), file_bytes(file(false, kUnit).string()))
            << "WRITE " << context;
        EXPECT_EQ(difference(actual, expected), "") << "READ " << context;
        // SWAN reads each format without error.
        EXPECT_EQ(expected.iostat, 0) << "READ " << context << ": " << expected.iomsg;
    }
}

}  // namespace
}  // namespace barracuda::differential::io
