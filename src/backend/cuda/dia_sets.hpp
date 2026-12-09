#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The multiple DIA's sets on a device: FAC4WW's results for each lambda,
// which SOURCE's loop over the lambdas loads in place of FAC4WW
// (swan::load_dia_set). The backend computes them on the host once per
// computation (mdia.hpp), and each device image that runs the loop holds its
// own tables, which the backend sets: the normal and diagnostic images'
// (cuda_backend.cu) and the mesh images' (vertex_kernels.cu).

#include <type_traits>

#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "model/sweep.hpp"

namespace barracuda::backend::cuda {

// FAC4WW's results for one lambda, as load_dia_set gives them to a point:
// DiaCoefficients' (mdia.hpp), with AF11 in device memory.
struct DiaSet {
    float xis;
    float snlc1;
    float dal1;
    float dal2;
    float dal3;
    fortran::Fixed<int, 24> wwint;
    fortran::Fixed<float, 8> wwawg;
    fortran::Fixed<float, 8> wwswg;
    int msc4mi;
    int msc4ma;
    int mdc4mi;
    int mdc4ma;
    float* af11;
};
static_assert(std::is_trivially_copyable_v<DiaSet>);

// The sweep's sets, one for each lambda, and where a point notes that it ran
// SOURCE's loop over them.
struct DiaTables {
    const DiaSet* sets = nullptr;
    int* ran = nullptr;
};

#ifdef __CUDACC__
// swan::load_dia_set from the tables t.
__device__ inline void load_dia_set_from(const DiaTables& t, model::Sweep& m, int idia, float& xis,
                                         float& snlc1, float& dal1, float& dal2, float& dal3,
                                         int* wwint_, float* wwawg_, float* wwswg_) {
    const DiaSet& set = t.sets[idia - 1];
    // What the warp shares, its Sweep and its WW arrays, from one lane, once
    // every lane is done with what they held, the last lambda's set or, before
    // the loop, RANGE4's range, and before any lane reads them. WWINT(13) and
    // WWINT(14) are RANGE4's to set next, from the others, as on the host:
    // within a lambda every lane writes the same values there before it reads
    // them, and the syncs here keep each lambda's apart from the last's.
    fortran::on_one_lane([&] {
        model::Swcomm3& c3 = m.swcomm3;
        c3.pquad(1) = m.m_snl4.lambda(idia);
        const fortran::ArrayView<int, 1> wwint(wwint_, {24});
        for (int i = 1; i <= 24; ++i) {
            if (i != 13 && i != 14) {
                wwint(i) = set.wwint(i);
            }
        }
        const fortran::ArrayView<float, 1> wwawg(wwawg_, {8});
        const fortran::ArrayView<float, 1> wwswg(wwswg_, {8});
        for (int i = 1; i <= 8; ++i) {
            wwawg(i) = set.wwawg(i);
            wwswg(i) = set.wwswg(i);
        }
        c3.msc4mi = set.msc4mi;
        c3.msc4ma = set.msc4ma;
        c3.mdc4mi = set.mdc4mi;
        c3.mdc4ma = set.mdc4ma;
        m.m_snl4.af11 =
            fortran::ArrayView<float, 1>(set.af11, {fortran::Bounds(set.msc4mi, set.msc4ma)});
        atomicOr(t.ran, 1);
    });
    // FAC4WW's scalar results, which each lane holds.
    xis = set.xis;
    snlc1 = set.snlc1;
    dal1 = set.dal1;
    dal2 = set.dal2;
    dal3 = set.dal3;
}
#endif

}  // namespace barracuda::backend::cuda
