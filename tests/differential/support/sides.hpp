#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Routines compared by everything they leave behind. A forked child sets
// SWAN's state up in sides_test/<suite>.<test>/<case>/init, then runs the
// reference in .../gfortran and the port in .../port, both from that state,
// so that the SAVE variables, units and files of one case never reach
// another case or the test process. Both directories start with the case's
// data files. The case compares its arguments and module state in the
// child and reports through standard output, so neither side may write
// there: tests leave the units unconnected, so that each side writes them to
// fort.<unit> in its own directory, and every file the sides leave behind is
// compared byte for byte.

#include <gtest/gtest.h>
#include <sys/resource.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "model/modules.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swinit_(int* inerr);

namespace barracuda::differential::sides {

// The units of the command file, the print file and the screen. No file is
// connected to them, so each side reads fort.31 and writes fort.32 and
// fort.33 in its own directory.
inline constexpr int kInputUnit = 31;
inline constexpr int kPrintUnit = 32;
inline constexpr int kScreenUnit = 33;

// SWAN's state as the main program leaves it before reading commands,
// after SWINITMPI and SWINIT, which the reference runs in the current
// directory (leaving swaninit, INPUT and PRINT there). The command file,
// the print file and the screen then move to the units above, and MAXERR to
// 4, so that no message reaches Errfile, whose unit MSGERR keeps in a SAVE
// variable that the test process may have set.
inline model::Modules swan_defaults() {
    {
        std::ofstream input("INPUT");
    }
    model::Modules m{};
    // SWINITMPI, but for IAMMASTER, with which SWINIT writes to the screen.
    m.ocpcomm4.leverr = 0;
    m.ocpcomm4.maxerr = 1;
    m.ocpcomm4.itrace = 0;
    m.m_parall.inode = 1;
    m.m_parall.nproc = 1;
    m.m_parall.parll = false;
    differential::store(m);
    int inerr = 0;
    swinit_(&inerr);
    differential::load(m);
    m.m_parall.iammaster = true;
    m.ocpcomm4.inputf = kInputUnit;
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = kPrintUnit;
    m.ocpcomm4.screen = kScreenUnit;
    m.ocpcomm4.maxerr = 4;
    return m;
}

// The files of a directory, by name, with their contents.
inline std::map<std::string, std::string> directory_files(const std::filesystem::path& dir) {
    std::map<std::string, std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        files[entry.path().filename().string()] = io::file_bytes(entry.path().string());
    }
    return files;
}

// One line per difference that differential::differences found.
inline std::string joined(const std::vector<std::string>& lines) {
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

struct Case {
    // The files both sides' directories start with, by name.
    std::map<std::string, std::string> files;
    // Sets up, in the init directory, the state both sides start from.
    std::function<void()> setup = [] {};
    std::function<void()> reference;
    std::function<void(fortran::Io&)> port;
    // What differs between the sides after both ran, empty when they agree.
    std::function<std::string()> differences = [] { return std::string(); };
    // The CPU time and the size of a file at which the child stops.
    rlim_t cpu_seconds = 60;
    rlim_t file_bytes = rlim_t{16} << 20U;
};

// Runs the case in a child process and reports what differs: the text
// differences() returned, the child's exit status and standard error, and
// every file one side left behind and the other did not, or left otherwise.
// The directories are removed when the sides agree. A runaway side ends
// the child, after a minute of CPU time or at a file of 16 MiB by default.
inline std::string compare(const std::string& name, const Case& c) {
    namespace fs = std::filesystem;
    const fs::path start = fs::current_path();
    const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const fs::path root =
        start / "sides_test" / (std::string(test->test_suite_name()) + "." + test->name()) / name;
    fs::remove_all(root);
    for (const char* dir : {"init", "gfortran", "port"}) {
        fs::create_directories(root / dir);
    }
    for (const auto& [file, bytes] : c.files) {
        for (const char* dir : {"gfortran", "port"}) {
            std::ofstream out(root / dir / file, std::ios::binary);
            out << bytes;
        }
    }
    const io::Exit exit = io::run_child([&] {
        const rlimit cpu{.rlim_cur = c.cpu_seconds, .rlim_max = c.cpu_seconds};
        const rlimit size{.rlim_cur = c.file_bytes, .rlim_max = c.file_bytes};
        (void)::setrlimit(RLIMIT_CPU, &cpu);
        (void)::setrlimit(RLIMIT_FSIZE, &size);
        fs::current_path(root / "init");
        c.setup();
        fs::current_path(root / "gfortran");
        c.reference();
        fs::current_path(root / "port");
        {
            fortran::Io io;
            c.port(io);
        }
        fs::current_path(start);
        // gfortran closes its units, and so writes its files out, when the
        // child exits.
        (void)std::fputs(c.differences().c_str(), stdout);
    });
    std::string report = exit.out;
    if (exit.status != 0 || !exit.err.empty()) {
        report += "exit status " + std::to_string(exit.status) + ", standard error:\n" + exit.err;
    }
    const auto expected = directory_files(root / "gfortran");
    const auto actual = directory_files(root / "port");
    for (const auto& [file, bytes] : expected) {
        const auto found = actual.find(file);
        if (found == actual.end()) {
            report += file + ": not left by the port\n";
        } else if (found->second != bytes) {
            report += file + " differs\n--- gfortran:\n" + bytes + "--- port:\n" + found->second;
        }
    }
    for (const auto& entry : actual) {
        if (!expected.contains(entry.first)) {
            report += entry.first + ": left by the port only\n";
        }
    }
    if (report.empty()) {
        fs::remove_all(root);
        // And the test's directory, once empty. sides_test/ stays: tests in
        // other processes may be creating their directories in it.
        std::error_code error;
        fs::remove(root.parent_path(), error);
    }
    return report;
}

}  // namespace barracuda::differential::sides
