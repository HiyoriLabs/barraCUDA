#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Recordings of what a computation reports to SWCOMP's Snapshots port, and
// where two recordings first part: the iteration, sweep, point and quantity
// of the first record that differs, and its first element that differs.
//
// A recording keeps a digest of each quantity it is given, and the values of
// only the one record it is asked to capture, so that it stays small on any
// grid. Two passes localise a difference: the first compares digests and
// finds the first record that differs; the second runs both computations
// again, deterministically, capturing that record, and compares its values.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "solver/snapshots.hpp"

namespace barracuda::differential {

// What a record holds.
enum class Quantity : std::uint8_t {
    // After a sweep, at one of its points: AC2(:,:,KC) and COMPDA(KC,:).
    kSpectrum,
    kQuantities,
    // After an iteration: ACCUR, the whole of AC2 and the whole of COMPDA.
    kAccuracy,
    kActionDensity,
    kComputed,
};

// The moment and quantity of a record. A record of an iteration's end has
// sweep 0 and no point.
struct Key {
    int iter = 0;
    int swpdir = 0;
    swan::GridPoint point{};
    Quantity quantity = Quantity::kSpectrum;

    bool operator==(const Key&) const = default;
};

struct Record {
    Key key;
    std::uint64_t digest = 0;
    // The values, if this is the record the recording captures.
    std::vector<float> values;
};

class Recorder final : public swan::Snapshots {
public:
    Recorder() = default;
    // Captures the values of the record with this key.
    explicit Recorder(const Key& capture) : capture_(capture) {}

    void sweep(int iter, int swpdir, std::span<const swan::GridPoint> points,
               const swan::Fields& fields) override;
    void iteration(int iter, float accur, const swan::Fields& fields) override;

    [[nodiscard]] const std::vector<Record>& records() const { return records_; }
    // The shape of the arrays of the last report.
    [[nodiscard]] const swan::Fields& shape() const { return shape_; }

private:
    void add(const Key& key, std::span<const float> values);

    std::optional<Key> capture_;
    std::vector<Record> records_;
    swan::Fields shape_;
    std::vector<float> row_;
};

// The index of the first record at which a and b differ, in key or in
// digest, or at which one of them ends; none if they agree.
std::optional<std::size_t> parting(const std::vector<Record>& a, const std::vector<Record>& b);

// Where a and b part at index at: the record's moment and quantity, or which
// recording ends there. The recordings are named a_name and b_name.
std::string describe_parting(const std::vector<Record>& a, const std::vector<Record>& b,
                             std::size_t at, std::string_view a_name, std::string_view b_name);

// The moment and quantity of a key, such as "iteration 2, sweep 3, point
// (12, 7) [KC 145], action density".
std::string describe(const Key& key);

// How two captured records of one key differ: the number of elements that
// differ and the first of them, by its bin, COMPDA column or point, with both
// values in hexadecimal. Empty when they agree.
std::string describe_values(const Record& a, const Record& b, const swan::Fields& shape,
                            std::string_view a_name, std::string_view b_name);

}  // namespace barracuda::differential
