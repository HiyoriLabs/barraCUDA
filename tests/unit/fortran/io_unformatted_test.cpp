// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include "fortran/io.hpp"

namespace barracuda::fortran {
namespace {

namespace fs = std::filesystem;
using std::string_view_literals::operator""sv;

// OPEN with FORM='UNFORMATTED'.
OpenSpec unformatted(int unit, std::string_view file, std::string_view status,
                     std::string_view access = {}, int recl = 0) {
    OpenSpec spec;
    spec.unit = unit;
    spec.file = file;
    spec.status = status;
    spec.form = "UNFORMATTED";
    spec.access = access;
    spec.recl = recl;
    return spec;
}

// A file of the test's own, in a directory under the working directory.
class IoUnformatted : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::current_path() / "io_unformatted_test" /
               ::testing::UnitTest::GetInstance()->current_test_info()->name();
        fs::remove_all(dir_);
        fs::create_directories(dir_);
        file_ = (dir_ / "data.bin").string();
    }
    void TearDown() override {
        // io_unformatted_test/ stays: tests in other processes may be
        // creating their directories in it.
        fs::remove_all(dir_);
    }

    [[nodiscard]] std::string bytes() const {
        std::ifstream in(file_, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    fs::path dir_;
    std::string file_;
};

TEST_F(IoUnformatted, SequentialRecordsHaveALengthBeforeAndAfter) {
    Io io;
    ASSERT_EQ(io.open(unformatted(10, file_, "NEW")), 0);
    EXPECT_EQ((io.write_unformatted(10) << 7 << "ab").finish(), 0);
    EXPECT_EQ(io.write_unformatted(10).finish(), 0);
    EXPECT_EQ(io.close(10), 0);
    EXPECT_EQ(bytes(), "\x06\0\0\0\x07\0\0\0ab\x06\0\0\0\0\0\0\0\0\0\0\0"sv);

    ASSERT_EQ(io.open(unformatted(10, file_, "OLD")), 0);
    int value = 0;
    std::array<char, 3> text{'?', '?', '?'};
    auto read = io.read_unformatted(10, kIostat);
    read >> value >> text;
    EXPECT_EQ(read.finish(), 5016);
    EXPECT_EQ(read.iomsg(), "I/O past end of record on unformatted file");
    EXPECT_EQ(value, 7);
    EXPECT_EQ(std::string_view(text.data(), text.size()), "ab?");
    EXPECT_EQ(io.read_unformatted(10, kIostat).finish(), 0);
    EXPECT_EQ(io.read_unformatted(10, kIostat).finish(), kIostatEnd);
}

TEST_F(IoUnformatted, DirectAccessRecordsAreNumberedFromOne) {
    Io io;
    ASSERT_EQ(io.open(unformatted(11, file_, "REPLACE", "DIRECT", 4)), 0);
    EXPECT_EQ((io.write_unformatted(11, kIostat, 2) << "x").finish(), 0);
    EXPECT_EQ((io.write_unformatted(11, kIostat, 1) << 1.5).finish(), 5015);
    EXPECT_EQ(io.close(11), 0);
    EXPECT_EQ(bytes(), "\0\0\0\0x\0\0\0"sv);
}

TEST_F(IoUnformatted, StreamAccessHasNoRecords) {
    Io io;
    ASSERT_EQ(io.open(unformatted(12, file_, "REPLACE", "STREAM")), 0);
    EXPECT_EQ((io.write_unformatted(12) << 1 << "ab").finish(), 0);
    EXPECT_EQ((io.write_unformatted(12) << true).finish(), 0);
    EXPECT_EQ(io.close(12), 0);
    EXPECT_EQ(bytes(), "\x01\0\0\0ab\x01\0\0\0"sv);
}

}  // namespace
}  // namespace barracuda::fortran
