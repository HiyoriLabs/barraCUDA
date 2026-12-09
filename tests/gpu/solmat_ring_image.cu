// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The kernel of gpu/solmat_test.cu's ring image (tests/CMakeLists.txt): SOLMAT
// as the CUDA backend's diagnostic image compiles it, with
// BARRACUDA_DEVICE_DIAGNOSTICS, beside the image's ring (backend/cuda/ring.cu),
// which the image's barracuda_set_ring attaches.

#include "fortran/io.hpp"
#include "model/sweep.hpp"
#include "solver/solmat.hpp"

extern "C" __global__ void barracuda_test_solmat(barracuda::model::Sweep* m,
                                                 barracuda::fortran::Io* io, const int* idcmin,
                                                 const int* idcmax, float* ac2, float* imatra,
                                                 float* imatda, const float* imatua,
                                                 const float* imatla) {
    barracuda::swan::solmat(*m, *io, idcmin, idcmax, ac2, imatra, imatda, imatua, imatla);
}
