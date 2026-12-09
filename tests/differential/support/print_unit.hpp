#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The PRINT unit of both sides of a differential test: a file each, in a
// directory of the test's own under the working directory, and what each
// side has written to it since the last look.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"

namespace barracuda::differential {

class PrintUnit {
public:
    // Connects unit on both sides to files in directory/name, which the
    // destructor removes. directory stays: tests in other processes may be
    // using it.
    PrintUnit(int unit, const std::string& directory, const std::string& name)
        : unit_(unit),
          dir_(std::filesystem::current_path() / directory / name),
          port_file_((dir_ / "port.txt").string()),
          reference_file_((dir_ / "reference.txt").string()) {
        std::error_code error;
        std::filesystem::remove_all(dir_, error);
        std::filesystem::create_directories(dir_, error);
        EXPECT_EQ(io_.open({.unit = unit_, .file = port_file_}), 0);
        EXPECT_EQ(io::reference_open({.unit = unit_, .file = reference_file_}).iostat, 0);
    }
    PrintUnit(const PrintUnit&) = delete;
    PrintUnit& operator=(const PrintUnit&) = delete;
    PrintUnit(PrintUnit&&) = delete;
    PrintUnit& operator=(PrintUnit&&) = delete;
    ~PrintUnit() {
        (void)io_.close(unit_);
        (void)io::reference_close(unit_);
        std::error_code error;
        std::filesystem::remove_all(dir_, error);
    }

    // The port's units.
    fortran::Io& io() { return io_; }

    // What the port and the reference have written since the last call.
    std::pair<std::string, std::string> appended() {
        (void)io_.flush(unit_);
        (void)io::reference_flush(unit_);
        return {read_from(port_file_, port_offset_), read_from(reference_file_, reference_offset_)};
    }

private:
    // The bytes of a file from offset on, which then moves to its end.
    static std::string read_from(const std::string& path, std::streamoff& offset) {
        std::ifstream file(path, std::ios::binary);
        file.seekg(offset);
        std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        offset += static_cast<std::streamoff>(bytes.size());
        return bytes;
    }

    int unit_;
    std::filesystem::path dir_;
    std::string port_file_;
    std::string reference_file_;
    fortran::Io io_;
    std::streamoff port_offset_ = 0;
    std::streamoff reference_offset_ = 0;
};

}  // namespace barracuda::differential
