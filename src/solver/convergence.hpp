#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The stopping criteria's values at each grid point, which carry over from
// one iteration to the next (SWCOMP's HSAC0 to TMDIFC): the significant wave
// height and mean frequency of the last three iterations, HSACC and SACC, and
// SWSTPC's last changes of them. SACCUR uses only HSACC1, HSACC2, SACC1 and
// SACC2.

#include "model/modules.hpp"

namespace barracuda::swan {

struct Convergence {
    float* hsacc0 = nullptr;
    float* hsacc1 = nullptr;
    float* hsacc2 = nullptr;
    float* sacc0 = nullptr;
    float* sacc1 = nullptr;
    float* sacc2 = nullptr;
    float* hsdifc = nullptr;
    float* tmdifc = nullptr;
};

// The grid points the stopping criteria visit, IX1..IX2 by IY1..IY2: the
// subdomain's, rows i1myc..i2myc, without its halo.
struct CriterionRange {
    int ix1 = 0;
    int ix2 = 0;
    int iy1 = 0;
    int iy2 = 0;
};

inline CriterionRange criterion_range(const model::Modules& m, int i1myc, int i2myc) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    return {.ix1 = par.lmxf ? 1 : 1 + model::MParall::ihalox,
            .ix2 = par.lmxl ? c3.mxc : c3.mxc - model::MParall::ihalox,
            .iy1 = par.lmyf ? i1myc : 1 + model::MParall::ihaloy,
            .iy2 = par.lmyl ? i2myc : c3.myc - model::MParall::ihaloy};
}

}  // namespace barracuda::swan
