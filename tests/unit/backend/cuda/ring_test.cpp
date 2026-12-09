// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// replay (backend/cuda/ring.hpp), which makes the host's calls that the
// diagnostic image's device code recorded in the ring. The records here are
// laid out as the device's append lays them out (ring.cu): a write statement
// with an item of each kind, and traces, which count with the host's counts
// of their routines' entries.

#include "backend/cuda/ring.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "grid/svalqi.hpp"
#include "grid/swancrossobstacle.hpp"
#include "model/modules.hpp"

namespace barracuda::backend::cuda {
namespace {

namespace fs = std::filesystem;

constexpr int kUnit = 10;

// The bytes of value, as the device copies them into a record.
template <typename T>
std::string bytes_of(const T& value) {
    std::string bytes(sizeof value, '\0');
    std::memcpy(bytes.data(), &value, sizeof value);
    return bytes;
}

// Appends a record of kind to records, as the device does: its header, the
// payload, and zeros up to a multiple of 8 bytes.
void append(std::vector<unsigned char>& records, RecordKind kind, std::string_view payload = {}) {
    const RecordHeader header{.kind = static_cast<std::uint32_t>(kind),
                              .length = static_cast<std::uint32_t>(payload.size())};
    const std::size_t at = records.size();
    records.resize(at + record_size(payload.size()));
    std::memcpy(&records[at], &header, sizeof header);
    if (!payload.empty()) {
        std::memcpy(&records[at + sizeof header], payload.data(), payload.size());
    }
}

// Module state, and a file of the test's own on kUnit, in a directory under
// the working directory.
class Replay : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::current_path() / "ring_test" /
               ::testing::UnitTest::GetInstance()->current_test_info()->name();
        fs::remove_all(dir_);
        fs::create_directories(dir_);
        file_ = (dir_ / "unit.txt").string();
        fortran::OpenSpec spec;
        spec.unit = kUnit;
        spec.file = file_;
        spec.status = "REPLACE";
        ASSERT_EQ(io_.open(spec), 0);
    }
    void TearDown() override {
        // ring_test/ stays: tests in other processes may be creating their
        // directories in it.
        fs::remove_all(dir_);
    }

    // The records written on kUnit, which this closes.
    std::vector<std::string> lines() {
        EXPECT_EQ(io_.close(kUnit), 0);
        std::ifstream in(file_);
        std::vector<std::string> result;
        for (std::string line; std::getline(in, line);) {
            result.push_back(line);
        }
        return result;
    }

    std::unique_ptr<model::Modules> m_ = std::make_unique<model::Modules>();
    fortran::Io io_;
    fs::path dir_;
    std::string file_;
};

// Replayed, a write statement with an item of each kind that the device
// records writes what the host's own statement writes with those items.
TEST_F(Replay, WritesEachKindOfItemAsTheHostDoes) {
    constexpr std::string_view kFormat = "(I3,F6.2,F12.9,2L2,2I5,1X,A)";
    const double third = 1.0 / 3.0;
    std::vector<unsigned char> records;
    append(records, RecordKind::kWrite,
           bytes_of(WriteRecord{.unit = kUnit}) + std::string(kFormat));
    append(records, RecordKind::kInt, bytes_of(42));
    append(records, RecordKind::kFloat, bytes_of(2.5F));
    append(records, RecordKind::kDouble, bytes_of(third));
    append(records, RecordKind::kBool, bytes_of(std::uint8_t{1}));
    append(records, RecordKind::kBool, bytes_of(std::uint8_t{0}));
    append(records, RecordKind::kInt8, bytes_of(std::int8_t{-128}));
    append(records, RecordKind::kInt8, bytes_of(std::int8_t{127}));
    append(records, RecordKind::kText, "end");
    append(records, RecordKind::kEnd);
    replay(records, *m_, io_);
    io_.write(kUnit, kFormat) << 42 << 2.5F << third << true << false << std::int8_t{-128}
                              << std::int8_t{127} << "end";
    const std::vector<std::string> written = lines();
    ASSERT_EQ(written.size(), 2U);
    EXPECT_EQ(written[0], " 42  2.50 0.333333333 T F -128  127 end");
    EXPECT_EQ(written[0], written[1]);
}

// Trace records trace their routines with the host's counts of the
// routines' entries: SVALQI's, which the host has already run past ITRACE,
// traces no more.
TEST_F(Replay, TracesWithTheHostsCountsOfTheRoutinesEntries) {
    auto& c4 = m_->ocpcomm4;
    c4.itrace = 1;
    c4.printf = kUnit;
    c4.prtest = kUnit;
    c4.screen = kUnit;
    swan::detail::swancrossobstacle_entries() = 0;
    swan::detail::svalqi_entries() = 2;
    swan::detail::stpnow_entries() = 0;
    std::vector<unsigned char> records;
    for (const std::string_view routine : {"SwanCrossObstacle", "SVALQI", "STPNOW"}) {
        append(records, RecordKind::kTrace, routine);
    }
    replay(records, *m_, io_);
    EXPECT_EQ(lines(), (std::vector<std::string>{" ++ trace subr: SwanCrossObstacle",
                                                 " ++ trace subr: STPNOW"}));
    EXPECT_EQ(swan::detail::swancrossobstacle_entries(), 1);
    EXPECT_EQ(swan::detail::svalqi_entries(), 2);
    EXPECT_EQ(swan::detail::stpnow_entries(), 1);
}

}  // namespace
}  // namespace barracuda::backend::cuda
