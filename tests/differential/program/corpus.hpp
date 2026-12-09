#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The corpus, tests/corpus/, for the program tests: its cases, directories
// staged with a case's files, and whole runs of SWAN in a fresh process, as
// swan.exe runs.

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "fortran/io_probe.hpp"

namespace barracuda::differential::program {

// Starts what a child process reports, after what the reference prints.
inline constexpr std::string_view kReport =
    "\x1e"
    "report\n";

// The lines, each ended by a newline.
std::string join(const std::vector<std::string>& lines);

// Every case of every set: each directory in a directory under
// tests/corpus/, named <set>/<case>, such as "upstream/a11refr", in order.
std::vector<std::string> corpus_cases();

// A test name for a case: synthetic/inner becomes synthetic_inner.
std::string test_name(std::string name);

// What a child reports for a corpus case that the reference's SWINIT and
// SWREAD do not read cleanly up to its COMPUTE command, such as an invalid
// input, which a test of the state after that reading skips.
inline constexpr std::string_view kUnread = "SWINIT and SWREAD did not read the case cleanly\n";

// Creates dir afresh, holding the files of the named case. The synthetic
// inner case reads inner.nst, which the outer case writes: it comes from a
// run of the reference on the outer case, in a sibling directory removed
// afterwards.
void stage_case(const std::string& name, const std::filesystem::path& dir);

// PROGRAM SWAN of the reference, in the working directory.
void reference_program();

// Runs PROGRAM SWAN of the reference or the port in dir, in a fresh process:
// this test binary again, running only ProgramProcess.DISABLED_Run. The run
// starts from the initial value of every variable, as swan.exe does, whatever
// the tests before it left in this process. The reference runs with the
// runtime options swan.exe gives libgfortran. Both read the same fixed time
// from their clocks. out and err hold only what the program writes, and
// status is the process exit status.
enum class Side { kReference, kPort };
io::Exit run_program(Side side, const std::filesystem::path& dir);

// Runs the current test again in a fresh process: this test binary again,
// running only that test. There the test starts from the initial value of
// every variable, such as MSGERR's unit for Errfile, whatever the tests
// before it left in this process. Returns true in this process, after
// expecting the fresh one to pass, and false in the fresh process, where the
// test goes on:
//
//     if (rerun_in_fresh_process()) {
//         return;
//     }
bool rerun_in_fresh_process();

}  // namespace barracuda::differential::program
