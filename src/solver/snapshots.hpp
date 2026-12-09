#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A test seam of SWCOMP: the state its iterations leave, moment by moment,
// for tests that compare two computations, such as the port with the oracle
// build of the reference, or one compute backend with another. SWCOMP
// reports, in order:
//
// - at the end of each sweep, the points it visited, in SWAN's order;
// - at the end of each iteration, after the accuracy check, the accuracy.
//
// Each report comes with SWAN's arrays as the sweep or iteration leaves them.
// A point's action density and computed quantities change only while SWOMPU
// runs at that point, so at the end of a sweep they are what SWOMPU left.

#include <span>

namespace barracuda::swan {

// A point of the computational grid, and its index in AC2 and COMPDA: 1 for
// a point outside the computational domain.
struct GridPoint {
    int ix = 0;
    int iy = 0;
    int kc = 0;

    bool operator==(const GridPoint&) const = default;
};

// AC2(MDC,MSC,MCGRD) and COMPDA(MCGRD,MCMVAR), with their shape.
struct Fields {
    int mdc = 0;
    int msc = 0;
    int mcgrd = 0;
    int mcmvar = 0;
    const float* ac2 = nullptr;
    const float* compda = nullptr;
};

class Snapshots {
public:
    Snapshots() = default;
    Snapshots(const Snapshots&) = delete;
    Snapshots& operator=(const Snapshots&) = delete;
    Snapshots(Snapshots&&) = delete;
    Snapshots& operator=(Snapshots&&) = delete;
    virtual ~Snapshots() = default;

    // The end of sweep SWPDIR of iteration ITER, which visited points.
    virtual void sweep(int iter, int swpdir, std::span<const GridPoint> points,
                       const Fields& fields) = 0;

    // The end of iteration ITER, which reached accuracy ACCUR.
    virtual void iteration(int iter, float accur, const Fields& fields) = 0;
};

}  // namespace barracuda::swan
