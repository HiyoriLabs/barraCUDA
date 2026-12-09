#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOLMAT (swancom1.ftn): solves the tridiagonal system of each frequency at
// the current point, in the directions idcmin..idcmax, by the Thomas
// algorithm, writing the solution to ac2. Pivots smaller than 1E-20 in
// magnitude are replaced by 1E-20 of the same sign. Clears imatra and imatda
// afterwards.
//
// A frequency with no direction in the sweep, which SWPSEL gives IDCMIN 9 and
// IDCMAX -9, still starts the back substitution, at direction
// MOD(MDC-10,MDC)+1: with 3, 4 or 6 to 9 directions, at 0 or less, where
// SWAN reads IMATDA and IMATRA and writes AC2 of the previous frequency
// (solmat_alias). Where that happens, both backends solve the frequencies in
// SWAN's order, in an ordinary loop that a device runs on one lane; elsewhere
// as a DO CONCURRENT, which a device's lanes share out. Where the first
// frequency starts so, SWAN reads before the arrays, and a device stops.
//
// Only the quasi-coherent model gets there. Without a current SWPSEL gives
// every frequency the first's directions (swancom5.ftn:562, 576), and SWOMPU
// skips a point with none (swancom1.ftn:3409, 3835). With one, SWOMPU calls
// SOLMAT only for PNUMS(8) 0 (swancom1.ftn:3681-3682, 3720-3726), which
// ERRCHK sets for the model alone (swanmain.ftn:6732-6746): SWINIT sets -999
// (swanmain.ftn:1499) and NUMERIC 1, 2 or 3 (swanpre1.ftn:2030, 2039, 2045),
// and nothing else sets it. So the CUDA backend's normal device image, which
// runs no computation of the model (BARRACUDA_DEVICE_HEAVY), compiles SOLMAT
// without any of this, as before.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// A bin of SOLMAT's arrays of MDC directions.
struct SolmatBin {
    int id;
    int is;
};

// The bin at which gfortran addresses SOLMAT's arrays for direction id of
// frequency is: for an id of 0 or less, direction id + MDC of the previous
// frequency, which checked builds then index within bounds, and release builds
// address as before. At the first frequency, which SWPSEL can leave without a
// direction where a current turns the waves, SWAN reads before the arrays: the
// host does so too, and a device stops before (solmat).
BARRACUDA_HD inline SolmatBin solmat_alias(int id, int is, int mdc) {
    if (id <= 0 && is > 1) {
        return {.id = id + mdc, .is = is - 1};
    }
    return {.id = id, .is = is};
}

BARRACUDA_HD void solmat(model::Sweep& m, fortran::Io& io, const int* idcmin_, const int* idcmax_,
                         float* ac2_, float* imatra_, float* imatda_, const float* imatua_,
                         const float* imatla_);
BARRACUDA_SWEEP_HOST(solmat)

#if defined(__CUDACC__)
// SOLMAT as the host and the diagnostic image run it, with solmat_alias, for
// the device tests of the normal image's code, whose solmat leaves it out.
__device__ void solmat_with_aliases(model::Sweep& m, fortran::Io& io, const int* idcmin_,
                                    const int* idcmax_, float* ac2_, float* imatra_, float* imatda_,
                                    const float* imatua_, const float* imatla_);
#endif

}  // namespace barracuda::swan
