// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "support/snapshots.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <ios>
#include <sstream>
#include <utility>

namespace barracuda::differential {

namespace {

// FNV-1a over the bits of the values, a value at a time.
std::uint64_t digest(std::span<const float> values) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const float value : values) {
        hash ^= std::bit_cast<std::uint32_t>(value);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string_view name(Quantity quantity) {
    switch (quantity) {
        case Quantity::kSpectrum:
        case Quantity::kActionDensity:
            return "action density";
        case Quantity::kQuantities:
        case Quantity::kComputed:
            return "computed quantities";
        case Quantity::kAccuracy:
            return "accuracy";
    }
    return "?";
}

// The element at index j of a record of quantity, by its place in SWAN's
// arrays.
std::string element(Quantity quantity, std::size_t j, const swan::Fields& shape) {
    const auto mdc = static_cast<std::size_t>(shape.mdc);
    const std::size_t bins = mdc * static_cast<std::size_t>(shape.msc);
    const auto mcgrd = static_cast<std::size_t>(shape.mcgrd);
    const auto bin = [&](std::size_t k) {
        return "bin (ID " + std::to_string(k % mdc + 1) + ", IS " + std::to_string(k / mdc + 1) +
               ")";
    };
    switch (quantity) {
        case Quantity::kSpectrum:
            return bin(j);
        case Quantity::kQuantities:
            return "COMPDA column " + std::to_string(j + 1);
        case Quantity::kAccuracy:
            return "ACCUR";
        case Quantity::kActionDensity:
            return bin(j % bins) + " at KC " + std::to_string(j / bins + 1);
        case Quantity::kComputed:
            return "COMPDA(" + std::to_string(j % mcgrd + 1) + ", " +
                   std::to_string(j / mcgrd + 1) + ")";
    }
    return "?";
}

swan::Fields shape_of(const swan::Fields& fields) {
    return {.mdc = fields.mdc, .msc = fields.msc, .mcgrd = fields.mcgrd, .mcmvar = fields.mcmvar};
}

}  // namespace

void Recorder::add(const Key& key, std::span<const float> values) {
    Record record{.key = key, .digest = digest(values), .values = {}};
    if (capture_ && *capture_ == key) {
        record.values.assign(values.begin(), values.end());
    }
    records_.push_back(std::move(record));
}

void Recorder::sweep(int iter, int swpdir, std::span<const swan::GridPoint> points,
                     const swan::Fields& fields) {
    shape_ = shape_of(fields);
    const std::size_t bins =
        static_cast<std::size_t>(fields.mdc) * static_cast<std::size_t>(fields.msc);
    const auto mcgrd = static_cast<std::size_t>(fields.mcgrd);
    row_.resize(static_cast<std::size_t>(fields.mcmvar));
    for (const swan::GridPoint& point : points) {
        const auto kc = static_cast<std::size_t>(point.kc);
        add({.iter = iter, .swpdir = swpdir, .point = point, .quantity = Quantity::kSpectrum},
            {fields.ac2 + (kc - 1) * bins, bins});
        for (std::size_t j = 0; j < row_.size(); ++j) {
            row_[j] = fields.compda[(kc - 1) + j * mcgrd];
        }
        add({.iter = iter, .swpdir = swpdir, .point = point, .quantity = Quantity::kQuantities},
            row_);
    }
}

void Recorder::iteration(int iter, float accur, const swan::Fields& fields) {
    shape_ = shape_of(fields);
    const std::size_t bins =
        static_cast<std::size_t>(fields.mdc) * static_cast<std::size_t>(fields.msc);
    const auto mcgrd = static_cast<std::size_t>(fields.mcgrd);
    const std::array<float, 1> accuracy{accur};
    add({.iter = iter, .quantity = Quantity::kAccuracy}, accuracy);
    add({.iter = iter, .quantity = Quantity::kActionDensity}, {fields.ac2, bins * mcgrd});
    add({.iter = iter, .quantity = Quantity::kComputed},
        {fields.compda, mcgrd * static_cast<std::size_t>(fields.mcmvar)});
}

std::optional<std::size_t> parting(const std::vector<Record>& a, const std::vector<Record>& b) {
    const std::size_t common = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < common; ++i) {
        if (a[i].key != b[i].key || a[i].digest != b[i].digest) {
            return i;
        }
    }
    if (a.size() != b.size()) {
        return common;
    }
    return std::nullopt;
}

std::string describe(const Key& key) {
    std::ostringstream text;
    text << "iteration " << key.iter;
    if (key.swpdir != 0) {
        text << ", sweep " << key.swpdir << ", point (" << key.point.ix << ", " << key.point.iy
             << ") [KC " << key.point.kc << "]";
    }
    text << ", " << name(key.quantity);
    return text.str();
}

std::string describe_parting(const std::vector<Record>& a, const std::vector<Record>& b,
                             std::size_t at, std::string_view a_name, std::string_view b_name) {
    const std::string first(a_name);
    const std::string second(b_name);
    if (at >= a.size()) {
        return first + " ends where " + second + " reports " + describe(b[at].key);
    }
    if (at >= b.size()) {
        return second + " ends where " + first + " reports " + describe(a[at].key);
    }
    if (a[at].key != b[at].key) {
        return first + " reports " + describe(a[at].key) + " where " + second + " reports " +
               describe(b[at].key);
    }
    return describe(a[at].key);
}

std::string describe_values(const Record& a, const Record& b, const swan::Fields& shape,
                            std::string_view a_name, std::string_view b_name) {
    if (a.values.size() != b.values.size()) {
        return "sizes differ: " + std::to_string(a.values.size()) + " and " +
               std::to_string(b.values.size());
    }
    std::size_t count = 0;
    std::size_t first = 0;
    for (std::size_t j = 0; j < a.values.size(); ++j) {
        if (std::bit_cast<std::uint32_t>(a.values[j]) !=
            std::bit_cast<std::uint32_t>(b.values[j])) {
            first = count == 0 ? j : first;
            ++count;
        }
    }
    if (count == 0) {
        return {};
    }
    std::ostringstream text;
    text << count << " of " << a.values.size() << " values differ, first "
         << element(a.key.quantity, first, shape) << ": " << a_name << ' ' << std::hexfloat
         << a.values[first] << ", " << b_name << ' ' << b.values[first];
    return text.str();
}

}  // namespace barracuda::differential
