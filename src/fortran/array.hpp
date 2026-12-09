#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Fortran arrays for ported SWAN code: column-major, with a lower bound per
// dimension (1 unless given), so ported code indexes exactly as SWAN does.
//
// Array owns its elements, like an ALLOCATABLE or a fixed-size array.
// ArrayView reinterprets memory with a shape, like an explicit-shape or
// assumed-size dummy argument receiving AC2(1,1,KCGRD(1)).
//
// Debug builds check every index against the bounds. An assumed-size last
// dimension (upper bound kAssumedSize) is not checked, as in Fortran.
//
// ArrayView and Fixed work in code that both backends run (BARRACUDA_HD);
// Array owns host memory. Automatic (automatic.hpp) is the local array of
// such code.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <vector>

#include "mathlib/hd.hpp"

namespace barracuda::fortran {

using Index = std::ptrdiff_t;

inline constexpr Index kAssumedSize = -1;

// One dimension's bounds, lower:upper. An extent alone means 1:extent.
struct Bounds {
    Index lower = 1;
    Index upper = 0;

    constexpr Bounds() = default;
    BARRACUDA_HD constexpr Bounds(Index extent)  // NOLINT(google-explicit-constructor)
        : upper(extent) {}
    BARRACUDA_HD constexpr Bounds(Index lower_bound, Index upper_bound)
        : lower(lower_bound), upper(upper_bound) {}

    [[nodiscard]] BARRACUDA_HD constexpr Index extent() const {
        return upper < lower ? 0 : upper - lower + 1;
    }
};

namespace detail {

// Column-major layout shared by Array and ArrayView.
template <std::size_t Rank>
class Layout {
public:
    Layout() = default;

    BARRACUDA_HD explicit Layout(const std::array<Bounds, Rank>& bounds) : bounds_(bounds) {
        Index stride = 1;
        for (std::size_t d = 0; d < Rank; ++d) {
            strides_[d] = stride;
            stride *= d + 1 == Rank && bounds_[d].upper == kAssumedSize ? 1 : bounds_[d].extent();
        }
    }

    [[nodiscard]] BARRACUDA_HD Index size() const {
        Index n = 1;
        for (const Bounds& b : bounds_) {
            n *= b.extent();
        }
        return n;
    }

    [[nodiscard]] BARRACUDA_HD const Bounds& bounds(std::size_t dim) const { return bounds_[dim]; }

    template <typename... I>
    [[nodiscard]] BARRACUDA_HD Index offset(I... index) const {
        static_assert(sizeof...(I) == Rank, "wrong number of subscripts");
        const std::array<Index, Rank> subscripts{static_cast<Index>(index)...};
        Index result = 0;
        for (std::size_t d = 0; d < Rank; ++d) {
            assert(subscripts[d] >= bounds_[d].lower);
            assert((d + 1 == Rank && bounds_[d].upper == kAssumedSize) ||
                   subscripts[d] <= bounds_[d].upper);
            result += (subscripts[d] - bounds_[d].lower) * strides_[d];
        }
        return result;
    }

private:
    std::array<Bounds, Rank> bounds_{};
    std::array<Index, Rank> strides_{};
};

}  // namespace detail

template <typename T, std::size_t Rank>
class ArrayView {
public:
    ArrayView() = default;
    BARRACUDA_HD ArrayView(T* data, const std::array<Bounds, Rank>& bounds)
        : data_(data), layout_(bounds) {}

    template <typename... I>
    BARRACUDA_HD T& operator()(I... index) const {
        return data_[layout_.offset(index...)];
    }

    [[nodiscard]] BARRACUDA_HD T* data() const { return data_; }
    [[nodiscard]] BARRACUDA_HD Index lbound(std::size_t dim = 0) const {
        return layout_.bounds(dim).lower;
    }
    [[nodiscard]] BARRACUDA_HD Index ubound(std::size_t dim = 0) const {
        return layout_.bounds(dim).upper;
    }
    [[nodiscard]] BARRACUDA_HD Index size() const { return layout_.size(); }

    // The address of one element, as when Fortran passes A(i,j) to a dummy
    // array. The caller reshapes it with a new ArrayView.
    template <typename... I>
    [[nodiscard]] BARRACUDA_HD T* at(I... index) const {
        return &(*this)(index...);
    }

private:
    T* data_ = nullptr;
    detail::Layout<Rank> layout_;
};

template <typename T, std::size_t Rank>
class Array {
public:
    Array() = default;
    explicit Array(const std::array<Bounds, Rank>& bounds, T value = T{}) {
        allocate(bounds, value);
    }

    // ALLOCATE. Elements start as value, zero by default. SWAN's code must not
    // read elements it has not set, so the value is never observable.
    void allocate(const std::array<Bounds, Rank>& bounds, T value = T{}) {
        layout_ = detail::Layout<Rank>(bounds);
        data_.assign(static_cast<std::size_t>(layout_.size()), value);
        allocated_ = true;
    }

    void deallocate() {
        data_.clear();
        data_.shrink_to_fit();
        layout_ = {};
        allocated_ = false;
    }

    [[nodiscard]] bool allocated() const { return allocated_; }

    template <typename... I>
    T& operator()(I... index) {
        return data_[static_cast<std::size_t>(layout_.offset(index...))];
    }
    template <typename... I>
    const T& operator()(I... index) const {
        return data_[static_cast<std::size_t>(layout_.offset(index...))];
    }

    [[nodiscard]] T* data() { return data_.data(); }
    [[nodiscard]] const T* data() const { return data_.data(); }
    [[nodiscard]] Index lbound(std::size_t dim = 0) const { return layout_.bounds(dim).lower; }
    [[nodiscard]] Index ubound(std::size_t dim = 0) const { return layout_.bounds(dim).upper; }
    [[nodiscard]] Index size() const { return layout_.size(); }

    template <typename... I>
    [[nodiscard]] T* at(I... index) {
        return &(*this)(index...);
    }

    // Whole-array assignment, A = value.
    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }

    [[nodiscard]] ArrayView<T, Rank> view() {
        std::array<Bounds, Rank> bounds;
        for (std::size_t d = 0; d < Rank; ++d) {
            bounds[d] = layout_.bounds(d);
        }
        return ArrayView<T, Rank>(data_.data(), bounds);
    }

private:
    std::vector<T> data_;
    detail::Layout<Rank> layout_;
    bool allocated_ = false;
};

// A view of a module array, for the templates on the module type in code that
// both backends run (docs/DEVELOPING.md, "The sweep on both backends"): DO
// CONCURRENT's bodies are code of the host and the device, which can subscript
// a view but not an Array, host code only. A view gives itself.
template <typename T, std::size_t Rank>
ArrayView<T, Rank> view(Array<T, Rank>& array) {
    return array.view();
}
template <typename T, std::size_t Rank>
BARRACUDA_HD ArrayView<T, Rank> view(const ArrayView<T, Rank>& v) {
    return v;
}

// A fixed-size module array such as PNUMS(MNUMS): 1-based in every dimension.
template <typename T, Index... Extents>
class Fixed {
public:
    static constexpr std::size_t kRank = sizeof...(Extents);
    static constexpr Index kSize = (Extents * ...);

    template <typename... I>
    BARRACUDA_HD T& operator()(I... index) {
        return data_[offset(index...)];
    }
    template <typename... I>
    BARRACUDA_HD const T& operator()(I... index) const {
        return data_[offset(index...)];
    }

    [[nodiscard]] BARRACUDA_HD T* data() { return data_.data(); }
    [[nodiscard]] BARRACUDA_HD const T* data() const { return data_.data(); }
    BARRACUDA_HD void fill(T value) { data_.fill(value); }

    bool operator==(const Fixed&) const = default;

private:
    template <typename... I>
    BARRACUDA_HD static std::size_t offset(I... index) {
        static_assert(sizeof...(I) == kRank, "wrong number of subscripts");
        constexpr std::array<Index, kRank> extents{Extents...};
        const std::array<Index, kRank> subscripts{static_cast<Index>(index)...};
        Index result = 0;
        Index stride = 1;
        for (std::size_t d = 0; d < kRank; ++d) {
            assert(subscripts[d] >= 1 && subscripts[d] <= extents[d]);
            result += (subscripts[d] - 1) * stride;
            stride *= extents[d];
        }
        return static_cast<std::size_t>(result);
    }

    std::array<T, static_cast<std::size_t>(kSize)> data_{};
};

// A fixed-size array with every element set, for initial values such as
// INTEGER :: NTVTK(1:MAX_OUTP_REQ) = -1.
template <typename T, Index... Extents>
Fixed<T, Extents...> filled(T value) {
    Fixed<T, Extents...> result;
    result.fill(value);
    return result;
}

}  // namespace barracuda::fortran
