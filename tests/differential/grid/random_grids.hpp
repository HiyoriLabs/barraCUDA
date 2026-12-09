#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Random wet and dry masks of the computational grid for the grid tests,
// and the stabilising that makes them valid computational grids.

#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "grid/validbp.hpp"
#include "model/modules.hpp"

namespace barracuda::differential {

// KGRPNT of an mxc by myc grid in Fortran order. Each point is wet with
// probability wet and then numbered from 2 upwards; dry points are mostly 1
// and sometimes 0, both of which SWAN treats as outside the computation.
inline std::vector<int> random_kgrpnt(std::mt19937& rng, int mxc, int myc, double wet) {
    std::bernoulli_distribution is_wet(wet);
    std::bernoulli_distribution is_one(0.8);
    std::vector<int> kgrpnt(static_cast<std::size_t>(mxc) * static_cast<std::size_t>(myc));
    int next = 2;
    for (int& k : kgrpnt) {
        if (is_wet(rng)) {
            k = next++;
        } else {
            k = is_one(rng) ? 1 : 0;
        }
    }
    return kgrpnt;
}

// KGRPNT of a 3 by 3 grid whose eight outer points are wet where the bits of
// pattern are set, counting anticlockwise from the lower left point. The
// centre is wet.
inline std::vector<int> neighbour_kgrpnt(unsigned pattern) {
    // (ix, iy) of bit b, 1-based.
    constexpr std::array<int, 8> kx = {1, 2, 3, 3, 3, 2, 1, 1};
    constexpr std::array<int, 8> ky = {1, 1, 1, 2, 3, 3, 3, 2};
    std::vector<int> kgrpnt(9, 1);
    kgrpnt[4] = 2;
    int next = 3;
    for (std::size_t b = 0; b < 8; ++b) {
        if (((pattern >> b) & 1U) != 0U) {
            kgrpnt[static_cast<std::size_t>(((ky[b] - 1) * 3) + (kx[b] - 1))] = next++;
        }
    }
    return kgrpnt;
}

// Dries wet points until each one is a valid boundary or inner point, then
// numbers the wet points from 2 in Fortran order, as CGINIT does. Returns
// MCGRD.
inline int stabilise(std::vector<int>& kgrpnt, int mxc, int myc) {
    model::Modules m{};
    m.swcomm3.mxc = mxc;
    m.swcomm3.myc = myc;
    fortran::Io io;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int iy = 1; iy <= myc; ++iy) {
            for (int ix = 1; ix <= mxc; ++ix) {
                int& k = kgrpnt[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)];
                int wnp = 0;
                if (k > 1 && !swan::validbp(m, io, ix, iy, kgrpnt.data(), wnp)) {
                    k = 1;
                    changed = true;
                }
            }
        }
    }
    int mcgrd = 1;
    for (int& k : kgrpnt) {
        k = k > 1 ? ++mcgrd : 1;
    }
    return mcgrd;
}

}  // namespace barracuda::differential
