#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A call to a SWAN routine that BarraCUDA has not ported yet becomes
// fortran::unported("NAME"), so a run that reaches it stops with a message
// instead of silently departing from SWAN. Porting the routine replaces the
// call; `grep -rn 'fortran::unported' src` lists what remains.

#include <cstdio>
#include <cstdlib>

#include "mathlib/hd.hpp"

namespace barracuda::fortran {

// routine is a C string, which device code can pass (fortran/io.hpp).
[[noreturn]] BARRACUDA_HD inline void unported(const char* routine) {
#ifdef __CUDA_ARCH__
    (void)routine;
    __trap();
    __builtin_unreachable();
#else
    (void)std::fprintf(stderr, "barracuda: SWAN routine %s is not ported yet\n", routine);
    std::abort();
#endif
}

}  // namespace barracuda::fortran
