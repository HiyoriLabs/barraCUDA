#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The local arrays of code that both backends run: SWAN's automatic arrays,
// such as REAL ETOT_DSIG(MSC), which a routine sizes by its arguments. An
// Automatic is column-major and indexed as in SWAN, like Array, and starts at
// one value, zero by default.
//
// On the host it owns heap memory. On a device it takes memory from the
// scratch of the warp that runs it, which the CUDA backend provides, and
// gives it back when it ends. Local variables end in the reverse order of
// their start, so the scratch works as a stack. Every lane of the warp
// (fortran/concurrent.hpp) starts and ends the same Automatic together, and
// they fill it together, so code starts one outside DO CONCURRENT loops.

#include <array>
#include <cstddef>

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "mathlib/hd.hpp"

namespace barracuda::fortran {

#if defined(__CUDACC__)
// The CUDA backend's scratch of the calling warp: bytes from its top, and
// back to it. Every lane takes the same bytes. take stops the kernel if the
// scratch is full.
__device__ void* device_scratch_take(std::size_t bytes);
__device__ void device_scratch_give(std::size_t bytes);
#endif

template <typename T, std::size_t Rank>
class Automatic {
public:
    BARRACUDA_HD explicit Automatic(const std::array<Bounds, Rank>& bounds, T value = T{})
        : layout_(bounds) {
        const auto n = static_cast<std::size_t>(layout_.size());
#ifdef __CUDA_ARCH__
        data_ = static_cast<T*>(device_scratch_take(n * sizeof(T)));
#else
        data_ = new T[n];
#endif
        fill(value);
    }

    Automatic(const Automatic&) = delete;
    Automatic& operator=(const Automatic&) = delete;
    Automatic(Automatic&&) = delete;
    Automatic& operator=(Automatic&&) = delete;

    BARRACUDA_HD ~Automatic() {
#ifdef __CUDA_ARCH__
        device_scratch_give(static_cast<std::size_t>(layout_.size()) * sizeof(T));
#else
        delete[] data_;
#endif
    }

    template <typename... I>
    BARRACUDA_HD T& operator()(I... index) {
        return data_[layout_.offset(index...)];
    }
    template <typename... I>
    BARRACUDA_HD const T& operator()(I... index) const {
        return data_[layout_.offset(index...)];
    }

    [[nodiscard]] BARRACUDA_HD T* data() { return data_; }
    [[nodiscard]] BARRACUDA_HD const T* data() const { return data_; }
    [[nodiscard]] BARRACUDA_HD Index lbound(std::size_t dim = 0) const {
        return layout_.bounds(dim).lower;
    }
    [[nodiscard]] BARRACUDA_HD Index ubound(std::size_t dim = 0) const {
        return layout_.bounds(dim).upper;
    }
    [[nodiscard]] BARRACUDA_HD Index size() const { return layout_.size(); }

    template <typename... I>
    [[nodiscard]] BARRACUDA_HD T* at(I... index) {
        return &(*this)(index...);
    }

    // Whole-array assignment, A = value.
    BARRACUDA_HD void fill(T value) {
        do_concurrent(0, static_cast<int>(layout_.size()) - 1, [&](int i) { data_[i] = value; });
    }

private:
    T* data_ = nullptr;
    detail::Layout<Rank> layout_;
};

}  // namespace barracuda::fortran
