#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The coefficients of the multiple DIA (QUAD 4, MDIA) for each of its
// lambdas. SOURCE's FAC4WW computes them at every point that runs MDIA, but
// they depend only on the lambda, the frequencies and gravity, so the CUDA
// backend computes them once per SWCOMP, on the host, and a device loads them
// in place of FAC4WW (swan::load_dia_set).

#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "model/modules.hpp"

namespace barracuda::backend::cuda {

// What FAC4WW gives for one lambda: its results, the bounds MSC4MI to MDC4MA
// that it sets in SWCOMM3, and AF11 over MSC4MI:MSC4MA.
struct DiaCoefficients {
    float xis = 0.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    fortran::Fixed<int, 24> wwint;
    fortran::Fixed<float, 8> wwawg;
    fortran::Fixed<float, 8> wwswg;
    int msc4mi = 0;
    int msc4ma = 0;
    int mdc4mi = 0;
    int mdc4ma = 0;
    std::vector<float> af11;
};

// FAC4WW's results for LAMBDA(1) to LAMBDA(MDIA) on m's frequencies, from
// SWAN's FAC4WW on a copy of m's SWCOMM3 with PQUAD(1) each lambda in turn, as
// SOURCE sets it, the copy writing neither TRACE nor TEST, which the CUDA
// backend refuses with MDIA (unsupported.hpp). Or none, and why the CUDA
// backend cannot run them, where SWAN is undefined: where FAC4WW would take
// its formulas outside their domain, which is checked for every lambda before
// FAC4WW runs for any, or where SWSNL4 would read outside AC2's directions or
// outside its work arrays' frequencies.
struct MdiaCoefficients {
    std::vector<DiaCoefficients> sets;
    std::string refusal;
};
MdiaCoefficients mdia_coefficients(const model::Modules& m);

}  // namespace barracuda::backend::cuda
