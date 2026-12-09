#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Writers compared by the files they write. A forked child runs the
// reference in writers_test/<suite>.<test>/<case>/gfortran and then the
// port in .../port, both from the parent's state, so that the SAVE
// variables and units one case leaves behind never reach another. Tests
// leave the output units unconnected, so that both runtimes write them to
// fort.<unit> in their own directory; neither side may write to standard
// output.

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"

namespace barracuda::swan::testing {

// The files of a directory, by name, with their contents.
inline std::map<std::string, std::string> directory_files(const std::filesystem::path& dir) {
    std::map<std::string, std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        files[entry.path().filename().string()] =
            differential::io::file_bytes(entry.path().string());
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

// What a case wrote: the differences between the sides, empty when they
// agree, and the files of the reference's directory, by name.
struct Written {
    std::string differences;
    std::map<std::string, std::string> files;
};

// Runs reference() in the gfortran directory and port(io) in the port's,
// then differences(), all in a child process, and reports what differs: the
// text differences() returned, the child's exit status and standard error,
// and every file one side wrote and the other did not, or wrote otherwise.
// The directories are removed when both sides agree.
inline Written compare_writers(const std::string& name, const std::function<void()>& reference,
                               const std::function<void(fortran::Io&)>& port,
                               const std::function<std::string()>& differences) {
    namespace fs = std::filesystem;
    const fs::path start = fs::current_path();
    const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
    const fs::path root =
        start / "writers_test" / (std::string(test->test_suite_name()) + "." + test->name()) / name;
    fs::remove_all(root);
    fs::create_directories(root / "gfortran");
    fs::create_directories(root / "port");
    const differential::io::Exit exit = differential::io::run_child([&] {
        fs::current_path(root / "gfortran");
        reference();
        fs::current_path(root / "port");
        {
            fortran::Io io;
            port(io);
        }
        fs::current_path(start);
        // gfortran closes its units, and so writes its files out, when the
        // child exits.
        (void)std::fputs(differences().c_str(), stdout);
    });
    Written written{.differences = exit.out, .files = directory_files(root / "gfortran")};
    std::string& report = written.differences;
    if (exit.status != 0 || !exit.err.empty()) {
        report += "exit status " + std::to_string(exit.status) + ", standard error:\n" + exit.err;
    }
    const auto actual = directory_files(root / "port");
    for (const auto& [file, bytes] : written.files) {
        const auto found = actual.find(file);
        if (found == actual.end()) {
            report += file + ": not written by the port\n";
        } else if (found->second != bytes) {
            report += file + " differs\n--- gfortran:\n" + bytes + "--- port:\n" + found->second;
        }
    }
    for (const auto& entry : actual) {
        if (!written.files.contains(entry.first)) {
            report += entry.first + ": written by the port only\n";
        }
    }
    if (report.empty()) {
        fs::remove_all(root);
        // And the test's directory, once empty. writers_test/ stays: tests in
        // other processes may be creating their directories in it.
        std::error_code error;
        fs::remove(root.parent_path(), error);
    }
    return written;
}

}  // namespace barracuda::swan::testing
