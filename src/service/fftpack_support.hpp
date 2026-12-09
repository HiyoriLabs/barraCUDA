#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What FFTPACK 5.1's routines (fftpack51.ftn90) share in the port.
//
// FftArray: the arrays of its auxiliary routines. Each declares its dummy
// arrays with the shape of one pass, such as CC(2,IN1,L1,IDO,2), and
// subscripts the second dimension up to (LOT-1)*IM1+1, beyond its extent
// IN1, as FORTRAN 77's sequence association allows: only the actual array
// has to hold the elements reached. fortran::ArrayView checks each subscript
// against its extent, so these routines index through FftArray instead,
// which computes the same column-major offset of the declared shape, with
// lower bounds of 1, and checks nothing.
//
// fft_int: INT of a DOUBLE PRECISION value, as FFTPACK sizes its work arrays
// with INT(LOG(REAL(N,KIND=8))/LOG(2.0D+00)). gfortran converts with
// cvttsd2si, which truncates, and gives INT_MIN for a NaN, an infinity or a
// value outside int's range, such as the -Infinity of N = 0.
//
// Both work in code that both backends run (BARRACUDA_HD), as the transforms
// do.

#include <array>
#include <cstddef>
#include <limits>

#include "mathlib/hd.hpp"

namespace barracuda::swan {

template <typename T, std::size_t Rank>
class FftArray {
public:
    BARRACUDA_HD FftArray(T* data, const std::array<std::ptrdiff_t, Rank>& extents) : data_(data) {
        std::ptrdiff_t stride = 1;
        for (std::size_t d = 0; d < Rank; ++d) {
            strides_[d] = stride;
            stride *= extents[d];
        }
    }

    template <typename... I>
    BARRACUDA_HD T& operator()(I... index) const {
        static_assert(sizeof...(I) == Rank, "wrong number of subscripts");
        const std::array<std::ptrdiff_t, Rank> subscripts{static_cast<std::ptrdiff_t>(index)...};
        std::ptrdiff_t offset = 0;
        for (std::size_t d = 0; d < Rank; ++d) {
            offset += (subscripts[d] - 1) * strides_[d];
        }
        return data_[offset];
    }

    // The address of one element, as when Fortran passes WA(IW) to a dummy
    // array.
    template <typename... I>
    [[nodiscard]] BARRACUDA_HD T* at(I... index) const {
        return &(*this)(index...);
    }

private:
    T* data_;
    std::array<std::ptrdiff_t, Rank> strides_{};
};

BARRACUDA_HD inline int fft_int(double x) {
    return x >= -2147483648.0 && x < 2147483648.0 ? static_cast<int>(x)
                                                  : std::numeric_limits<int>::min();
}

}  // namespace barracuda::swan
