// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The reference against what its stack held. SWAN reads some local variables
// before it sets them: with breaking off, SINTGRL leaves SWOMPU's KTETA unset
// and FRABRE derives the fraction of breakers QB from it, and QB decides
// whether the limiter acts. cmake/SwanReference.cmake builds the reference
// with -finit-local-zero, so such a variable starts at zero whatever the
// stack held, and QB is 1 at every wet point.
//
// SWOMPU takes some seventy arguments and most of SWAN's module state, so
// each run is a whole PROGRAM SWAN, in a fresh process, on outer-wind with
// breaking off. SWAN's last call before each sweep's first SWOMPU is the
// WRITE of its progress line, so the test links with
// --wrap=_gfortran_st_write_done: after each WRITE, the stack where SWAN's
// next call puts its frame is filled with a pattern, which is what an unset
// local variable of SWOMPU then holds.

#include <gtest/gtest.h>

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>

#include "fortran/io_probe.hpp"

extern "C" {
void swinitmpi_();
int stpnow_();
void swmain_();
void swexitmpi_();
// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp): libgfortran's.
void _gfortran_set_options(int num, int options[]);
}

namespace barracuda::differential {
namespace {

namespace fs = std::filesystem;

constexpr const char* kDir = "BARRACUDA_STACK_DIR";
constexpr const char* kPattern = "BARRACUDA_STACK_PATTERN";

// What the stack holds after each WRITE: zero bytes, 1.0F, and all ones, a NaN.
constexpr std::array<std::uint32_t, 3> kPatterns = {0x00000000U, 0x3f800000U, 0xffffffffU};

// The options swan.exe's main gives libgfortran: warn_std, allow_std,
// pedantic, backtrace, sign_zero, bounds_check and fpe_summary.
constexpr std::array<int, 7> kSwanOptions = {2116, 4095, 0, 1, 1, 0, 31};

// The pattern each WRITE leaves on the stack, once a run sets it.
std::optional<std::uint32_t> fill;

// Fills 64 KiB of stack below the caller's frame, more than SWOMPU's frame.
[[gnu::noinline]] void fill_stack(std::uint32_t pattern) {
    std::array<volatile std::uint32_t, std::size_t{1} << 14U> words;
    for (volatile std::uint32_t& word : words) {
        word = pattern;
    }
}

// outer-wind with breaking off, writing QB at every grid point.
void stage(const fs::path& dir) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path corpus = fs::path(BARRACUDA_CORPUS_DIR) / "outer-wind";
    for (const fs::directory_entry& entry : fs::directory_iterator(corpus)) {
        fs::copy_file(entry.path(), dir / entry.path().filename());
    }
    std::string input = io::file_bytes((dir / "INPUT").string());
    const auto replace = [&input](std::string_view from, std::string_view to) {
        const std::size_t at = input.find(from);
        ASSERT_NE(at, std::string::npos) << from;
        input.replace(at, from.size(), to);
    };
    replace("\nBREAKING\n", "\nOFF BREAKING\n");
    replace("\nCOMPUTE\n", "\nBLOCK 'COMPGRID' NOHEAD 'qb.dat' QB\nCOMPUTE\n");
    std::ofstream(dir / "INPUT", std::ios::binary) << input;
}

// Runs PROGRAM SWAN in dir with the stack filled with pattern after each
// WRITE, in a fresh process: this test binary again, running only
// ReferenceStack.DISABLED_Run. The run starts from the initial value of every
// variable, as swan.exe does, whatever the tests before it left in this
// process.
io::Exit run(const fs::path& dir, std::uint32_t pattern) {
    return io::run_child([&] {
        ::setenv(kDir, dir.c_str(), 1);
        ::setenv(kPattern, std::to_string(pattern).c_str(), 1);
        // The fresh process runs its one test, whatever the sharding, and
        // leaves the report of this process alone.
        for (const char* name : {"GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX",
                                 "GTEST_SHARD_STATUS_FILE", "GTEST_OUTPUT"}) {
            ::unsetenv(name);
        }
        std::string name = "differential_tests";
        std::string only = "--gtest_filter=ReferenceStack.DISABLED_Run";
        std::string disabled = "--gtest_also_run_disabled_tests";
        std::array<char*, 4> argv = {name.data(), only.data(), disabled.data(), nullptr};
        ::execv("/proc/self/exe", argv.data());
        std::_Exit(127);
    });
}

// Every file the run left but PRINT, which holds the time it started.
std::map<std::string, std::string> results(const fs::path& dir) {
    std::map<std::string, std::string> files;
    for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name != "PRINT") {
            files[name] = io::file_bytes(entry.path().string());
        }
    }
    return files;
}

int iterations(const fs::path& dir) {
    const std::string print = io::file_bytes((dir / "PRINT").string());
    const std::regex line(R"(\n iteration +(\d+); sweep 1)");
    int last = 0;
    for (std::sregex_iterator it(print.begin(), print.end(), line), end; it != end; ++it) {
        last = std::stoi((*it)[1].str());
    }
    return last;
}

TEST(ReferenceStack, ResultsIgnoreWhatTheStackHeld) {
    const fs::path root = fs::current_path() / "reference_stack_test";
    std::map<std::string, std::string> first;
    int first_iterations = 0;
    for (const std::uint32_t pattern : kPatterns) {
        const fs::path dir = root / std::to_string(pattern);
        stage(dir);
        const io::Exit exit = run(dir, pattern);
        ASSERT_EQ(exit.status, 0) << exit.out << exit.err;
        const std::map<std::string, std::string> files = results(dir);
        ASSERT_TRUE(files.contains("qb.dat")) << exit.out;
        if (pattern == kPatterns.front()) {
            first = files;
            first_iterations = iterations(dir);
            continue;
        }
        EXPECT_EQ(iterations(dir), first_iterations) << "stack filled with " << pattern;
        EXPECT_EQ(files.size(), first.size()) << "stack filled with " << pattern;
        for (const auto& [name, bytes] : first) {
            const auto same = files.find(name);
            EXPECT_TRUE(same != files.end() && same->second == bytes)
                << name << " differs with the stack filled with " << pattern;
        }
    }
    // KTETA starts at zero, so FRABRE's B is infinite: QB is 1 at every wet
    // point, and the exception value -1 at the dry ones.
    std::istringstream values(first.at("qb.dat"));
    int wet = 0;
    for (float qb = 0.0F; values >> qb;) {
        EXPECT_TRUE(qb == 1.0F || qb == -1.0F) << qb;
        wet += qb == 1.0F ? 1 : 0;
    }
    EXPECT_GT(wet, 0);
}

// The fresh process of run, which no ordinary run of the tests runs.
TEST(ReferenceStack, DISABLED_Run) {
    const char* dir = std::getenv(kDir);
    const char* pattern = std::getenv(kPattern);
    if (dir == nullptr || pattern == nullptr) {
        GTEST_SKIP() << "runs only in the processes of run";
    }
    fs::current_path(dir);
    std::array<int, 7> options = kSwanOptions;
    _gfortran_set_options(static_cast<int>(options.size()), options.data());
    fill = static_cast<std::uint32_t>(std::stoul(pattern));
    swinitmpi_();
    if (stpnow_() == 0) {
        swmain_();
    }
    swexitmpi_();
    std::exit(0);
}

}  // namespace
}  // namespace barracuda::differential

// libgfortran's end of a WRITE statement, through --wrap.
extern "C" void
__real__gfortran_st_write_done(  // NOLINT(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
    void* dtp);

extern "C" void
__wrap__gfortran_st_write_done(  // NOLINT(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
    void* dtp) {
    __real__gfortran_st_write_done(dtp);
    if (const auto& pattern = barracuda::differential::fill) {
        barracuda::differential::fill_stack(*pattern);
    }
}
