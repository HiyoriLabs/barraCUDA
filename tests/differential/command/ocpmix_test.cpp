// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// MSGERR and STRACE against the reference: what each writes to its units,
// byte for byte. gfortran's runtime and fortran::Io keep unit tables of
// their own, so each side runs in a child process with a directory of its
// own, where a file named after each unit stands for it. A child process
// also starts MSGERR without the error file that it opens on its first call
// above MAXERR and keeps open until the program ends.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "support/modules_bridge.hpp"

extern "C" {
void msgerr_(const int* lev, const char* string, std::size_t string_len);
void strace_(int* ient, const char* subnam, std::size_t subnam_len);
}

namespace barracuda::swan {
namespace {

namespace fs = std::filesystem;
namespace probe = differential::io;

constexpr int kPrint = 61;
constexpr int kTest = 62;
constexpr int kScreen = 63;
constexpr int kStandardOutput = 6;

// What MSGERR and STRACE read from OCPCOMM4 and M_PARALL.
struct Settings {
    int printf = kPrint;
    int prtest = kPrint;
    int screen = kStandardOutput;
    int itrace = 0;
    int leverr = 0;
    int maxerr = 1;
    bool parll = false;
    int inode = 0;
    bool iammaster = true;
};

model::Modules modules(const Settings& settings) {
    model::Modules m{};
    m.ocpcomm4.printf = settings.printf;
    m.ocpcomm4.prtest = settings.prtest;
    m.ocpcomm4.screen = settings.screen;
    m.ocpcomm4.itrace = settings.itrace;
    m.ocpcomm4.leverr = settings.leverr;
    m.ocpcomm4.maxerr = settings.maxerr;
    m.m_parall.parll = settings.parll;
    m.m_parall.inode = settings.inode;
    m.m_parall.iammaster = settings.iammaster;
    return m;
}

// The units of settings that a file stands for.
std::set<int> file_units(const Settings& settings) {
    std::set<int> units = {settings.printf, settings.prtest, settings.screen};
    units.erase(kStandardOutput);
    return units;
}

std::string file_name(int unit) {
    return "unit" + std::to_string(unit);
}

// A call of MSGERR (LEV, STRING), or of STRACE (IENT, SUBNAM) with the
// IENT of caller.
struct Call {
    bool trace = false;
    int lev = 0;
    std::size_t caller = 0;
    std::string text;
};

Call message(int lev, std::string string) {
    return {.trace = false, .lev = lev, .caller = 0, .text = std::move(string)};
}

Call trace(std::size_t caller, std::string subnam) {
    return {.trace = true, .lev = 0, .caller = caller, .text = std::move(subnam)};
}

// Makes calls in a child process working in dir, through the port or the
// reference. The child's standard output is unit 6, and its standard error
// holds LEVERR and the IENT of each caller after the calls.
probe::Exit run(bool port, const Settings& settings, const std::vector<Call>& calls,
                const fs::path& dir) {
    return probe::run_child([&] {
        fs::current_path(dir);
        model::Modules m = modules(settings);
        std::vector<int> ient(calls.size(), 0);
        if (port) {
            fortran::Io io;
            for (const int unit : file_units(settings)) {
                const std::string file = file_name(unit);
                (void)io.open({.unit = unit, .file = file});
            }
            for (const Call& call : calls) {
                if (call.trace) {
                    strace(m, io, ient[call.caller], call.text.c_str());
                } else {
                    msgerr(m, io, call.lev, call.text);
                }
            }
        } else {
            differential::store(m);
            for (const int unit : file_units(settings)) {
                const std::string file = file_name(unit);
                (void)probe::reference_open({.unit = unit, .file = file});
            }
            for (const Call& call : calls) {
                if (call.trace) {
                    strace_(&ient[call.caller], call.text.data(), call.text.size());
                } else {
                    msgerr_(&call.lev, call.text.data(), call.text.size());
                }
            }
            differential::load(m);
        }
        (void)std::fprintf(stderr, "LEVERR %d, IENT", m.ocpcomm4.leverr);
        for (const int count : ient) {
            (void)std::fprintf(stderr, " %d", count);
        }
        (void)std::fprintf(stderr, "\n");
    });
}

class OcpmixDifferential : public ::testing::Test {
protected:
    void SetUp() override {
        root_ = fs::current_path() / "ocpmix_test" /
                ::testing::UnitTest::GetInstance()->current_test_info()->name();
        fs::remove_all(root_);
    }

    // Expects the port to write what the reference writes, and to leave
    // LEVERR and each IENT as it does. Returns the names of the files they
    // write, and puts what they write to unit 6 in out.
    std::set<std::string> expect_same(const Settings& settings, const std::vector<Call>& calls,
                                      std::string* out = nullptr) {
        const fs::path dir = root_ / std::to_string(++runs_);
        const fs::path port_dir = dir / "port";
        const fs::path reference_dir = dir / "gfortran";
        fs::create_directories(port_dir);
        fs::create_directories(reference_dir);
        const probe::Exit port = run(true, settings, calls, port_dir);
        const probe::Exit reference = run(false, settings, calls, reference_dir);
        EXPECT_EQ(port.status, 0) << port.err;
        EXPECT_EQ(reference.status, 0) << reference.err;
        EXPECT_EQ(port.out, reference.out) << "unit 6";
        EXPECT_EQ(port.err, reference.err);
        std::set<std::string> names;
        for (const fs::path& side : {port_dir, reference_dir}) {
            for (const fs::directory_entry& entry : fs::directory_iterator(side)) {
                names.insert(entry.path().filename().string());
            }
        }
        for (const std::string& name : names) {
            EXPECT_EQ(probe::file_bytes((port_dir / name).string()),
                      probe::file_bytes((reference_dir / name).string()))
                << name;
        }
        if (out != nullptr) {
            *out = reference.out;
        }
        return names;
    }

    fs::path root_;
    int runs_ = 0;
};

// Messages of every level, with strings that the A edit descriptor writes
// as they are.
std::vector<Call> messages() {
    std::string wide;
    for (int i = 0; i < 300; ++i) {
        wide += static_cast<char>('a' + i % 26);
    }
    const std::vector<std::string> strings = {"",
                                              "x",
                                              "trailing blanks   ",
                                              "   leading blanks",
                                              "quotes ' and \" and a\ttab",
                                              "bytes \xC3\xA9 and \x7F",
                                              wide};
    std::vector<Call> calls;
    for (int lev = -1; lev <= 5; ++lev) {
        calls.push_back(message(lev, strings[static_cast<std::size_t>(lev + 1) % strings.size()]));
    }
    calls.push_back(message(1, "after a terminating error"));
    return calls;
}

TEST_F(OcpmixDifferential, MsgerrWritesEveryLevel) {
    const std::set<std::string> files = expect_same({.maxerr = 1}, messages());
    EXPECT_EQ(files, (std::set<std::string>{"Errfile", "unit61"}));
}

TEST_F(OcpmixDifferential, MsgerrKeepsTheHighestLevel) {
    const std::set<std::string> files =
        expect_same({.leverr = 3, .maxerr = 5}, {message(1, "a warning"), message(2, "an error")});
    EXPECT_EQ(files, (std::set<std::string>{"unit61"}));
}

TEST_F(OcpmixDifferential, MsgerrNamesTheErrorFileOfANode) {
    const std::set<std::string> files =
        expect_same({.maxerr = 2, .parll = true, .inode = 7},
                    {message(3, "severe"), message(1, "only printed"), message(4, "")});
    EXPECT_EQ(files, (std::set<std::string>{"Errfile-007", "unit61"}));
}

TEST_F(OcpmixDifferential, MsgerrWritesAWideNodeNumberAsAsterisks) {
    const std::set<std::string> files =
        expect_same({.maxerr = 0, .parll = true, .inode = 1234}, {message(1, "a warning")});
    EXPECT_EQ(files, (std::set<std::string>{"Errfile-***", "unit61"}));
}

TEST_F(OcpmixDifferential, StraceWritesToTestAndScreenUnits) {
    const std::set<std::string> files = expect_same(
        {.prtest = kTest, .screen = kScreen, .itrace = 2},
        {trace(0, "SWCOMP"), trace(1, "SWREAD"), trace(0, "SWCOMP"), message(0, "between traces"),
         trace(0, "SWCOMP"), trace(0, "SWCOMP"), trace(1, ""), trace(0, "SWCOMP")});
    EXPECT_EQ(files, (std::set<std::string>{"unit61", "unit62", "unit63"}));
}

TEST_F(OcpmixDifferential, StraceWritesToStandardOutput) {
    std::string out;
    (void)expect_same({.itrace = 1}, {trace(0, "SWMAIN"), trace(0, "SWMAIN"), trace(0, "SWMAIN")},
                      &out);
    EXPECT_EQ(out, " ++ trace subr: SWMAIN\n ++ trace subr: SWMAIN\n");
}

TEST_F(OcpmixDifferential, StraceWritesOnceWhenTheScreenIsPrintOrNotMaster) {
    const std::vector<Call> calls = {trace(0, "SANDL"), trace(1, "SWAPAR")};
    (void)expect_same({.screen = kPrint, .itrace = 1}, calls);
    (void)expect_same({.screen = kScreen, .itrace = 1, .iammaster = false}, calls);
}

TEST_F(OcpmixDifferential, StraceWritesNothingWithoutItrace) {
    std::string out;
    (void)expect_same({.itrace = 0}, {trace(0, "SWMAIN")}, &out);
    EXPECT_EQ(out, "");
}

}  // namespace
}  // namespace barracuda::swan
