#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Runs a command routine through SWAN and through its port, from the state
// SWAN's SWINIT leaves, and compares everything the two leave behind:
//
//   - the outputs the session records, such as arguments;
//   - the whole module state at the end;
//   - the standard output, the runtime error message and the exit status;
//   - every file and directory in the working directory, such as PRINT
//     (fort.<PRINTF>), byte for byte.
//
// Each side runs in a forked child that works in its own directory. The
// child first sets the error levels and ITRACE as SWMAIN does, then calls
// SWAN's SWINIT in another directory, with a swaninit file that names no
// PRINT file, and takes the module state SWINIT leaves; then
// INPUTF becomes 31, so that the command file is fort.31, PRINTF and PRTEST
// become 16, and SCREEN 6. SWAN's routine runs on SWAN's module variables,
// and the port on a copy of them. For the module state, the port's child
// forks again once the port has returned, and runs SWAN's routine from the
// same start in a third directory, whose files and output are not compared.
//
// SAVE variables start fresh in each child: a session must start with LORQ
// false, as SWREOQ keeps its cursor in one, and with LOBST false for SWREAD.

#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "scenario.hpp"

namespace barracuda::differential::command {

struct Session {
    // The command file, fort.31.
    std::string input{};
    // Other files in the working directory, by path relative to it.
    std::map<std::string, std::string> files{};
    // Changes to the starting state.
    std::function<void(model::Modules&)> setup{};
    std::function<void(Outputs&)> swan{};
    std::function<void(model::Modules&, fortran::Io&, Outputs&)> port{};
};

// A session whose input has one command a line, read as SWREAD reads the
// output commands: for each line, NWLINE, INKEYW ('REQ', ' ') and the
// routine, which may set FOUND. It records FOUND and the item after each.
Session command_lines(std::string input, std::function<void(model::Modules&)> setup,
                      std::function<void(int& found)> swan,
                      std::function<void(model::Modules&, fortran::Io&, bool& found)> port);

// Each test works in <test binary's directory>/session_test/<suite>.<name>,
// with a directory for each session that it removes once it has compared
// the two sides.
class SessionTest : public ::testing::Test {
protected:
    void SetUp() override;
    void TearDown() override;

    // Runs the session on both sides and expects the same outcome. what
    // names the session in failure messages.
    void expect_same(const Session& session, std::string_view what);

    // What extract makes of the starting state of a session without setup.
    std::string initial(const std::function<std::string(const model::Modules&)>& extract);

private:
    std::filesystem::path root_;
    int count_ = 0;
};

}  // namespace barracuda::differential::command
