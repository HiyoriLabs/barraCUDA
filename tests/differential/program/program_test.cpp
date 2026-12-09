// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Whole runs of SWAN against the reference: PROGRAM SWAN of each on each
// corpus case, on variants of them for what the cases leave out, and in two
// directories where SWAN ends during its start-up, each in a fresh process
// and in a directory of its own holding the case's files, as swan.exe runs.
// The exit status, standard output, standard error and every file each run
// leaves in its directory or below must be the same, byte for byte, whether
// the input asked for the file or not (PRINT, swaninit, norm_end, Errfile,
// ERRPTS). Until the port's run of a corpus case gets
// through without reaching a routine that is not ported yet, the case is
// skipped, naming that routine.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "corpus.hpp"
#include "fortran/io_probe.hpp"

namespace barracuda::differential::program {
namespace {

namespace fs = std::filesystem;

// The bytes of each file under dir, by its path relative to dir: those a run
// writes in a directory it makes count too, such as a nonstationary run's VTK
// output.
std::map<std::string, std::string> files_in(const fs::path& dir) {
    std::map<std::string, std::string> found;
    for (const fs::directory_entry& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.is_regular_file()) {
            found[fs::relative(entry.path(), dir).string()] = io::file_bytes(entry.path().string());
        }
    }
    return found;
}

// The routine that fortran::unported names in err, or "" if it names none.
std::string unported_routine(const std::string& err) {
    constexpr std::string_view kBefore = "barracuda: SWAN routine ";
    constexpr std::string_view kAfter = " is not ported yet";
    const std::size_t at = err.find(kBefore);
    if (at == std::string::npos) {
        return "";
    }
    const std::size_t start = at + kBefore.size();
    const std::size_t end = err.find(kAfter, start);
    return end == std::string::npos ? "" : err.substr(start, end - start);
}

// The first line where the bytes differ, numbered from 1, as both have it.
std::string first_difference(const std::string& port, const std::string& reference) {
    std::size_t start = 0;
    int line = 1;
    for (std::size_t i = 0; i < std::min(port.size(), reference.size()); ++i) {
        if (port[i] != reference[i]) {
            break;
        }
        if (port[i] == '\n') {
            start = i + 1;
            ++line;
        }
    }
    const auto line_of = [start](const std::string& text) {
        return text.substr(start, text.find('\n', start) - start);
    };
    return "line " + std::to_string(line) + "\n  port:      " + line_of(port) +
           "\n  reference: " + line_of(reference);
}

// Removes the directory of a case. program_test/ stays: tests in other
// processes may be creating their directories in it.
void remove_case(const fs::path& root) {
    fs::remove_all(root);
}

// What it means when the port's run reaches a routine not ported yet.
enum class Unported : std::uint8_t { kSkips, kFails };

// Runs PROGRAM SWAN of the port in root/port and of the reference in
// root/reference, and expects the same exit status, standard output, standard
// error and files in each directory. Removes root unless they differ.
void expect_same_runs(const fs::path& root, Unported unported_means) {
    const fs::path port = root / "port";
    const fs::path reference = root / "reference";
    const io::Exit port_exit = run_program(Side::kPort, port);
    const std::string unported = unported_routine(port_exit.err);
    if (!unported.empty()) {
        remove_case(root);
        if (unported_means == Unported::kFails) {
            ADD_FAILURE() << "the port reaches " << unported;
            return;
        }
        GTEST_SKIP() << "the port reaches " << unported << ", which is not ported yet";
    }
    const io::Exit reference_exit = run_program(Side::kReference, reference);

    EXPECT_EQ(port_exit.status, reference_exit.status);
    EXPECT_EQ(port_exit.out, reference_exit.out);
    EXPECT_EQ(port_exit.err, reference_exit.err);
    const std::map<std::string, std::string> port_files = files_in(port);
    const std::map<std::string, std::string> reference_files = files_in(reference);
    std::set<std::string> names;
    for (const auto& files : {port_files, reference_files}) {
        for (const auto& [name, bytes] : files) {
            names.insert(name);
        }
    }
    for (const std::string& name : names) {
        SCOPED_TRACE(name);
        const auto port_file = port_files.find(name);
        const auto reference_file = reference_files.find(name);
        if (port_file == port_files.end() || reference_file == reference_files.end()) {
            ADD_FAILURE() << "only the " << (port_file == port_files.end() ? "reference" : "port")
                          << " writes it";
            continue;
        }
        EXPECT_TRUE(port_file->second == reference_file->second)
            << "the files differ at " << first_difference(port_file->second, reference_file->second)
            << "\nThey are in " << root;
    }
    if (!::testing::Test::HasFailure()) {
        remove_case(root);
    }
}

// The directories of a run on each side, under program_test/name: empty, but
// for a swaninit holding swaninit if it is not empty.
fs::path stage_sides(const std::string& name, std::string_view swaninit = "") {
    const fs::path root = fs::current_path() / "program_test" / name;
    fs::remove_all(root);
    for (const char* side : {"port", "reference"}) {
        fs::create_directories(root / side);
        if (!swaninit.empty()) {
            std::ofstream(root / side / "swaninit", std::ios::binary) << swaninit;
        }
    }
    return root;
}

class ProgramDifferential : public ::testing::TestWithParam<std::string> {};

TEST_P(ProgramDifferential, RunsLikeTheReference) {
    const fs::path root = fs::current_path() / "program_test" / test_name(GetParam());
    const fs::path staged = root / "case";
    fs::remove_all(root);
    stage_case(GetParam(), staged);
    fs::copy(staged, root / "port");
    fs::copy(staged, root / "reference");
    fs::remove_all(staged);
    expect_same_runs(root, Unported::kSkips);
}

// A run's files in a directory it makes count as much as those beside its
// input, such as a nonstationary run's VTK output; reading the directory
// itself as a file would throw.
TEST(ProgramFiles, IncludeThoseInSubdirectories) {
    const fs::path root = fs::current_path() / "program_test" / "files_in";
    fs::remove_all(root);
    fs::create_directories(root / "vtk_output");
    std::ofstream(root / "PRINT", std::ios::binary) << "print";
    std::ofstream(root / "vtk_output" / "vtk_000001.vtk", std::ios::binary) << "vtk";
    const std::map<std::string, std::string> expected = {{"PRINT", "print"},
                                                         {"vtk_output/vtk_000001.vtk", "vtk"}};
    EXPECT_EQ(files_in(root), expected);
    remove_case(root);
}

// Without INPUT, OCPINI reports the missing command file, an error that ends
// the run once SWINIT has written its banner, with the date and time of the
// run, to PRINT.
TEST(ProgramRun, EndsWithoutAnInputFile) {
    expect_same_runs(stage_sides("no_input"), Unported::kFails);
}

// OCPINI rejects a swaninit of a later version than its own, 4, with an
// error number, and SWMAIN returns before reading a command.
TEST(ProgramRun, EndsAtASwaninitOfALaterVersion) {
    expect_same_runs(stage_sides("later_swaninit", "    5\n"), Unported::kFails);
}

// A variant of corpus case name on both sides, under program_test/variant:
// its files, with each first text of edits in its INPUT replaced by the
// second.
fs::path stage_variant(const std::string& name, const std::string& variant,
                       const std::vector<std::pair<std::string, std::string>>& edits) {
    const fs::path root = fs::current_path() / "program_test" / variant;
    const fs::path staged = root / "case";
    fs::remove_all(root);
    stage_case(name, staged);
    std::string input = io::file_bytes((staged / "INPUT").string());
    for (const auto& [from, to] : edits) {
        const std::size_t at = input.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        if (at != std::string::npos) {
            input.replace(at, from.size(), to);
        }
    }
    std::ofstream(staged / "INPUT", std::ios::binary) << input;
    fs::copy(staged, root / "port");
    fs::copy(staged, root / "reference");
    fs::remove_all(staged);
    return root;
}

// Three time steps of a nonstationary run from a zero initial state: the
// action densities of the previous step (AC1), and the time of each step.
TEST(ProgramRun, RunsANonstationaryTransect) {
    expect_same_runs(
        stage_variant(
            "synthetic/transect", "transect_nonstationary",
            {{"MODE STATIONARY", "MODE NONSTATIONARY"},
             {"COMPUTE", "INIT ZERO\nCOMPUTE NONSTAT 20240101.000000 5 SEC 20240101.000015"}}),
        Unported::kFails);
}

// An error above the highest level allowed (MAXERR), which SWMAIN reports
// instead of computing.
TEST(ProgramRun, ComputesNothingAtAnErrorLevel) {
    expect_same_runs(stage_variant("synthetic/transect", "transect_error_level",
                                   {{"GEN3 WESTH", "BOTTOM\nGEN3 WESTH"}}),
                     Unported::kFails);
}

INSTANTIATE_TEST_SUITE_P(Corpus, ProgramDifferential, ::testing::ValuesIn(corpus_cases()),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             return test_name(param.param);
                         });

}  // namespace
}  // namespace barracuda::differential::program
