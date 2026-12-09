#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs a scenario through SWAN's own routines and through their port, each in
// a forked child that works in its own directory, and compares what the two
// leave behind:
//
//   - the outputs the scenario records, such as arguments and results;
//   - the OCPCOMM module state at the end;
//   - every file the side wrote, such as PRINT (fort.<PRINTF>), and its
//     standard output and exit status.
//
// The parent never calls these routines, so their SAVE variables (entry
// counts, LEESEL's repetition count, the last unit FOR opened) start fresh in
// each child, and the command file is read through the implicit connection
// of unit INPUTF to fort.<INPUTF>.

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::differential::command {

// The outputs of one side, one line each, compared as text. Reals show their
// bits as well as their value; strings are quoted, with control, non-ASCII,
// backslash and bracket bytes in hexadecimal and runs of eight or more equal
// bytes written as [<count>*<byte>].
class Outputs {
public:
    void add(std::string_view name, int value);
    void add(std::string_view name, float value);
    void add(std::string_view name, double value);
    void add(std::string_view name, bool value);
    void add(std::string_view name, std::string_view value);
    void add(std::string_view name, const char* value) { add(name, std::string_view(value)); }
    template <std::size_t N>
    void add(std::string_view name, const fortran::Character<N>& value) {
        add(name, value.view());
    }

    [[nodiscard]] const std::string& text() const { return text_; }

private:
    void line(std::string_view name, std::string_view value);

    std::string text_;
};

inline void append_part(std::string& text, std::string_view part) {
    text += part;
}
inline void append_part(std::string& text, char part) {
    text += part;
}
inline void append_part(std::string& text, int part) {
    text += std::to_string(part);
}

// Joins strings, characters and integers into a scenario's description.
template <typename... Parts>
std::string describe(const Parts&... parts) {
    std::string text;
    (append_part(text, parts), ...);
    return text;
}

// Records the reader's current item: KAR, KARNR, ELTYPE, ELTEXT, ELINT,
// ELREAL, KEYWRD, LENCST and CHGVAL.
void add_item(Outputs& outputs, const model::Modules& m);

// The reference's module variables, copied into a model each call.
const model::Modules& reference_state();

// Changes the reference's module variables between calls, as a port's
// scenario changes m.
void change_reference(const std::function<void(model::Modules&)>& change);

// One scenario: the command file, the module state both sides start from,
// and what each side runs.
struct Scenario {
    // The command file, which unit INPUTF reads.
    std::string input{};
    // Changes to the starting state, which is what OCPINI and RDINIT leave:
    // INPUTF 31, PRINTF and PRTEST 16, SCREEN 6, MAXERR 1, COMID '$', a tab
    // as TABC, and no item read yet.
    std::function<void(model::Modules&)> setup{};
    std::function<void(Outputs&)> swan{};
    std::function<void(model::Modules&, fortran::Io&, Outputs&)> port{};
};

// Each test works in <test binary's directory>/command_test/<suite>.<name>,
// with a directory for each scenario that it removes once it has compared the
// two sides.
class ScenarioTest : public ::testing::Test {
protected:
    void SetUp() override;
    void TearDown() override;

    // Runs the scenario on both sides and expects the same outcome. what
    // names the scenario in failure messages.
    void expect_same(const Scenario& scenario, std::string_view what);

private:
    std::filesystem::path root_;
    int count_ = 0;
};

}  // namespace barracuda::differential::command
