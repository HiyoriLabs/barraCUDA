// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

/* Pre-included in every CUDA compilation of a coverage build
   (BARRACUDA_CUDA_COVERAGE, CMakeLists.txt): device code compiles without
   assertions, as the release build compiles it, while host code keeps them.
   gcov sees no device code, and the assertions of the code that both backends
   share, such as fortran::Array's bounds checks, multiply the memory of the
   device links beyond what a link may take. */
#if defined(__CUDA_ARCH__) && !defined(NDEBUG)
#define NDEBUG
#endif
