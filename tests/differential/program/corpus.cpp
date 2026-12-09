// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "corpus.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "backend/cpu/cpu_backend.hpp"
#include "command/clock.hpp"
#include "command/reference_clock.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "program/program.hpp"

extern "C" {
void swinitmpi_();
int stpnow_();
void swmain_();
void swexitmpi_();
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp): libgfortran's.
void _gfortran_set_options(int num, int options[]);
}

namespace barracuda::differential::program {
namespace {

namespace fs = std::filesystem;

// The options swan.exe's main gives libgfortran before PROGRAM SWAN starts, as
// gfortran compiles SWAN: warn_std, allow_std, pedantic, backtrace,
// sign_zero, bounds_check and fpe_summary. fpe_summary makes a STOP report
// the floating-point exceptions signalling.
constexpr std::array<int, 7> kSwanOptions = {2116, 4095, 0, 1, 1, 0, 31};

// The time both sides read, once each run, for its date and time.
constexpr swan::LocalTime kRunTime = {2026, 11, 29, 21, 4, 38, 417};

constexpr const char* kSide = "BARRACUDA_PROGRAM_SIDE";
constexpr const char* kDir = "BARRACUDA_PROGRAM_DIR";
// The test that rerun_in_fresh_process runs in a fresh process.
constexpr const char* kFresh = "BARRACUDA_FRESH_TEST";
// Ends what the fresh process prints before the program starts.
constexpr std::string_view kStart =
    "\x1e"
    "program start\n";

// tests/corpus/: the parent of the synthetic cases, which every differential
// test has as BARRACUDA_CORPUS_DIR.
fs::path corpus() {
    return fs::path(BARRACUDA_CORPUS_DIR).parent_path();
}

std::string after_start(const std::string& text) {
    const std::size_t at = text.find(kStart);
    return at == std::string::npos ? text : text.substr(at + kStart.size());
}

// Runs this test binary again in a child process, running only the tests
// filter names, with each variable of env set.
io::Exit exec_self(const std::string& filter,
                   const std::vector<std::pair<const char*, std::string>>& env) {
    return io::run_child([&] {
        for (const auto& [name, value] : env) {
            ::setenv(name, value.c_str(), 1);
        }
        // The fresh process must run its one test, whatever the sharding,
        // and leave the report of this process alone.
        for (const char* name : {"GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX",
                                 "GTEST_SHARD_STATUS_FILE", "GTEST_OUTPUT"}) {
            ::unsetenv(name);
        }
        std::string name = "differential_tests";
        std::string only = "--gtest_filter=" + filter;
        std::string disabled = "--gtest_also_run_disabled_tests";
        std::array<char*, 4> argv = {name.data(), only.data(), disabled.data(), nullptr};
        ::execv("/proc/self/exe", argv.data());
        std::_Exit(127);
    });
}

// Passes on a skip of the fresh process of rerun_in_fresh_process.
void skip_if_skipped(const io::Exit& exit) {
    if (exit.status == 0 && exit.out.find("[  SKIPPED ] 1 test") != std::string::npos) {
        GTEST_SKIP() << "skipped in the fresh process:\n" << exit.out;
    }
}

void copy_case(const std::string& name, const fs::path& dir) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (const fs::directory_entry& entry : fs::directory_iterator(corpus() / name)) {
        fs::copy_file(entry.path(), dir / entry.path().filename());
    }
}

}  // namespace

std::string join(const std::vector<std::string>& lines) {
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

std::vector<std::string> corpus_cases() {
    std::vector<std::string> names;
    for (const fs::directory_entry& set : fs::directory_iterator(corpus())) {
        if (!set.is_directory()) {
            continue;
        }
        for (const fs::directory_entry& entry : fs::directory_iterator(set.path())) {
            if (entry.is_directory()) {
                names.push_back(set.path().filename().string() + "/" +
                                entry.path().filename().string());
            }
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::string test_name(std::string name) {
    for (char& c : name) {
        if (c == '/' || c == '-') {
            c = '_';
        }
    }
    return name;
}

void stage_case(const std::string& name, const fs::path& dir) {
    copy_case(name, dir);
    if (name == "synthetic/inner") {
        const fs::path outer = dir.parent_path() / (dir.filename().string() + "-outer");
        copy_case("synthetic/outer", outer);
        const io::Exit exit = run_program(Side::kReference, outer);
        if (exit.status != 0) {
            ADD_FAILURE() << "the reference run of the outer case failed:\n" << exit.err;
        }
        fs::copy_file(outer / "inner.nst", dir / "inner.nst");
        fs::remove_all(outer);
    }
}

void reference_program() {
    swinitmpi_();
    if (stpnow_() == 0) {
        swmain_();
    }
    swexitmpi_();
}

io::Exit run_program(Side side, const fs::path& dir) {
    io::Exit exit =
        exec_self("ProgramProcess.DISABLED_Run",
                  {{kSide, side == Side::kReference ? "reference" : "port"}, {kDir, dir.string()}});
    exit.out = after_start(exit.out);
    exit.err = after_start(exit.err);
    return exit;
}

bool rerun_in_fresh_process() {
    const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string name = std::string(test->test_suite_name()) + "." + test->name();
    const char* fresh = std::getenv(kFresh);
    if (fresh != nullptr && name == fresh) {
        return false;
    }
    const io::Exit exit = exec_self(name, {{kFresh, name}});
    skip_if_skipped(exit);
    if (!::testing::Test::IsSkipped()) {
        EXPECT_EQ(exit.status, 0) << exit.out << exit.err;
        EXPECT_NE(exit.out.find("[  PASSED  ] 1 test."), std::string::npos) << exit.out;
    }
    return true;
}

namespace {

// The fresh process of run_program, which no ordinary run of the tests runs.
TEST(ProgramProcess, DISABLED_Run) {
    const char* side = std::getenv(kSide);
    const char* dir = std::getenv(kDir);
    if (side == nullptr || dir == nullptr) {
        GTEST_SKIP() << "runs only in the processes of run_program";
    }
    std::cout << kStart << std::flush;
    std::cerr << kStart << std::flush;
    fs::current_path(dir);
    if (std::string_view(side) == "reference") {
        std::array<int, 7> options = kSwanOptions;
        _gfortran_set_options(static_cast<int>(options.size()), options.data());
        command::set_reference_time(kRunTime);
        reference_program();
        std::exit(0);
    }
    int status = 0;
    {
        const auto m = std::make_unique<model::Modules>();
        fortran::Io io;
        const command::FixedClock clock(kRunTime);
        backend::cpu::CpuBackend backend;
        status = swan::program(*m, io, clock, {.backend = &backend});
    }
    std::exit(status);
}

}  // namespace

}  // namespace barracuda::differential::program
