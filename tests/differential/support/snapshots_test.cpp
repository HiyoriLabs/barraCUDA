// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The localiser's comparison of recordings, on recordings made here.

#include "support/snapshots.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace barracuda::differential {
namespace {

// AC2 and COMPDA of 2 directions, 3 frequencies, 2 points and 4 columns,
// each element its own index.
struct Arrays {
    std::array<float, 12> ac2{};
    std::array<float, 8> compda{};

    Arrays() {
        for (std::size_t j = 0; j < ac2.size(); ++j) {
            ac2[j] = static_cast<float>(j);
        }
        for (std::size_t j = 0; j < compda.size(); ++j) {
            compda[j] = static_cast<float>(j);
        }
    }

    [[nodiscard]] swan::Fields fields() const {
        return {.mdc = 2,
                .msc = 3,
                .mcgrd = 2,
                .mcmvar = 4,
                .ac2 = ac2.data(),
                .compda = compda.data()};
    }
};

constexpr swan::GridPoint kPoint{.ix = 4, .iy = 5, .kc = 2};

// One sweep visiting kPoint, then the end of the iteration.
std::vector<Record> record(const Arrays& arrays, std::optional<Key> capture = std::nullopt) {
    Recorder recorder = capture ? Recorder(*capture) : Recorder();
    const std::array<swan::GridPoint, 1> points{kPoint};
    recorder.sweep(3, 2, points, arrays.fields());
    recorder.iteration(3, 97.5F, arrays.fields());
    return recorder.records();
}

TEST(Snapshots, RecordsEachPointsSpectrumAndQuantitiesThenTheIteration) {
    const std::vector<Record> records = record(Arrays());
    ASSERT_EQ(records.size(), 5U);
    EXPECT_EQ(describe(records[0].key),
              "iteration 3, sweep 2, point (4, 5) [KC 2], action density");
    EXPECT_EQ(describe(records[1].key),
              "iteration 3, sweep 2, point (4, 5) [KC 2], computed quantities");
    EXPECT_EQ(describe(records[2].key), "iteration 3, accuracy");
    EXPECT_EQ(describe(records[3].key), "iteration 3, action density");
    EXPECT_EQ(describe(records[4].key), "iteration 3, computed quantities");
    for (const Record& r : records) {
        EXPECT_TRUE(r.values.empty());
    }
}

TEST(Snapshots, AgreeingRecordingsDoNotPart) {
    EXPECT_EQ(parting(record(Arrays()), record(Arrays())), std::nullopt);
}

// The point's spectrum is AC2(:,:,2): its second element is AC2(2,1,2).
TEST(Snapshots, NamesTheBinOfASpectrum) {
    Arrays changed;
    changed.ac2[7] = 0.5F;
    const std::vector<Record> a = record(Arrays());
    const std::vector<Record> b = record(changed);
    ASSERT_EQ(parting(a, b), 0U);
    EXPECT_EQ(describe_parting(a, b, 0, "port", "oracle"),
              "iteration 3, sweep 2, point (4, 5) [KC 2], action density");
    const Key key = a[0].key;
    EXPECT_EQ(describe_values(record(Arrays(), key)[0], record(changed, key)[0], changed.fields(),
                              "port", "oracle"),
              "1 of 6 values differ, first bin (ID 2, IS 1): port 0x1.cp+2, oracle 0x1p-1");
}

// The point's quantities are COMPDA(2,:): its third is COMPDA(2,3).
TEST(Snapshots, NamesTheColumnOfAPointsQuantities) {
    Arrays changed;
    changed.compda[5] = 0.5F;
    const Key key = record(Arrays())[1].key;
    EXPECT_EQ(parting(record(Arrays()), record(changed)), 1U);
    EXPECT_EQ(describe_values(record(Arrays(), key)[1], record(changed, key)[1], changed.fields(),
                              "port", "oracle"),
              "1 of 4 values differ, first COMPDA column 3: port 0x1.4p+2, oracle 0x1p-1");
}

TEST(Snapshots, NamesTheElementsOfAnIteration) {
    Arrays changed;
    changed.ac2[1] = 0.5F;
    changed.ac2[11] = 0.25F;
    changed.compda[2] = 0.5F;
    const std::vector<Record> a = record(Arrays(), record(Arrays())[3].key);
    const std::vector<Record> b = record(changed, record(Arrays())[3].key);
    EXPECT_EQ(describe_values(a[3], b[3], changed.fields(), "port", "oracle"),
              "2 of 12 values differ, first bin (ID 2, IS 1) at KC 1: port 0x1p+0, oracle 0x1p-1");
    const std::vector<Record> c = record(Arrays(), record(Arrays())[4].key);
    const std::vector<Record> d = record(changed, record(Arrays())[4].key);
    EXPECT_EQ(describe_values(c[4], d[4], changed.fields(), "port", "oracle"),
              "1 of 8 values differ, first COMPDA(1, 2): port 0x1p+1, oracle 0x1p-1");
    const std::vector<Record> e = record(Arrays(), record(Arrays())[2].key);
    EXPECT_EQ(describe_values(e[2], e[2], changed.fields(), "port", "oracle"), "");
}

TEST(Snapshots, NamesWhereOneRecordingEndsOrMovesOn) {
    const std::vector<Record> full = record(Arrays());
    const std::vector<Record> shorter(full.begin(), full.begin() + 2);
    ASSERT_EQ(parting(full, shorter), 2U);
    EXPECT_EQ(describe_parting(full, shorter, 2, "port", "oracle"),
              "oracle ends where port reports iteration 3, accuracy");
    EXPECT_EQ(describe_parting(shorter, full, 2, "port", "oracle"),
              "port ends where oracle reports iteration 3, accuracy");
    std::vector<Record> moved = full;
    moved[1].key.swpdir = 4;
    ASSERT_EQ(parting(full, moved), 1U);
    EXPECT_EQ(describe_parting(full, moved, 1, "port", "oracle"),
              "port reports iteration 3, sweep 2, point (4, 5) [KC 2], computed quantities where "
              "oracle reports iteration 3, sweep 4, point (4, 5) [KC 2], computed quantities");
}

}  // namespace
}  // namespace barracuda::differential
