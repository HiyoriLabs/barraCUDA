#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Routines of ocpmix.ftn.

#include <cmath>
#include <limits>
#include <string_view>

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// MSGERR: writes a message of level lev (0 message, 1 warning, 2 error,
// 3 severe error, 4 terminating error) to PRINT, and also to the error file
// when the level exceeds MAXERR.
void msgerr(model::Modules& m, fortran::Io& io, int lev, std::string_view string);
// From the sweep: the same, with the whole module state, on the host. The
// CUDA backend's diagnostic image records the call, which the host replays
// (fortran/device_records.hpp).
BARRACUDA_HD inline void msgerr(model::Sweep& m, fortran::Io& io, int lev, const char* string) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    (void)m;
    (void)io;
    fortran::records::message(lev, string);
#else
    BARRACUDA_HOST_ONLY(m, msgerr(full, io, lev, string));
#endif
}

// STRACE: writes a trace line for subroutine subnam to PRTEST, and to the
// screen, while the routine's entry count ient is within ITRACE. M is
// model::Modules, or model::Sweep in the sweep. The CUDA backend's
// diagnostic image records the call, which the host replays with its own
// count of the routine's entries (backend/cuda/ring.hpp).
template <typename M>
BARRACUDA_HD void strace(M& m, fortran::Io& io, int& ient, const char* subnam) {
    const auto& c4 = m.ocpcomm4;
    if (c4.itrace == 0) {
        return;
    }
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    (void)io;
    (void)ient;
    fortran::records::trace(subnam);
#else
    if (ient > c4.itrace) {
        return;
    }
    ient = ient + 1;
    io.write(c4.prtest, "(' ++ trace subr: ',A)") << subnam;
    if (c4.screen != c4.printf && m.m_parall.iammaster) {
        io.write(c4.screen, "(' ++ trace subr: ',A)") << subnam;
    }
#endif
}

// EQREAL: whether real1 and real2 are equal within floating-point
// resolution, for comparisons with exception values.
bool eqreal(model::Modules& m, fortran::Io& io, float real1, float real2);

// EQREAL's test, without its trace.
BARRACUDA_HD inline bool eqreal_values(float real1, float real2) {
    float eps = std::numeric_limits<float>::epsilon() * std::abs(real1 - real2);
    if (eps == 0.F) {
        eps = std::numeric_limits<float>::min();
    }
    // A NaN difference fails the first test, so it counts as equal, as in SWAN.
    if (std::abs(real1 - real2) > std::numeric_limits<float>::min()) {
        return std::abs(real1 - real2) < eps;
    }
    return true;
}

namespace detail {
// EQREAL's count of its entries for STRACE, which both overloads share, as
// SWAN has one EQREAL.
int& eqreal_entries();
}  // namespace detail

// From the sweep: the same. The normal device image never traces, as the
// CUDA backend runs TRACE only in its diagnostic image.
BARRACUDA_HD inline bool eqreal(model::Sweep& m, fortran::Io& io, float real1, float real2) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    int entries = 0;
    strace(m, io, entries, "EQREAL");
#elif defined(__CUDA_ARCH__)
    (void)m;
    (void)io;
#else
    strace(m, io, detail::eqreal_entries(), "EQREAL");
#endif
    return eqreal_values(real1, real2);
}

namespace detail {
// STPNOW's count of its entries for STRACE, which both overloads share, as
// SWAN has one STPNOW.
int& stpnow_entries();
}  // namespace detail

// STPNOW for the module type M: model::Modules for host code, and
// model::Sweep in the sweep, where QCSOURCE calls it.
template <typename M>
BARRACUDA_HD bool stpnow_body(M& m, fortran::Io& io) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    // The diagnostic image records the trace, which the host replays with
    // the host's count (backend/cuda/ring.cu).
    int entries = 0;
    strace(m, io, entries, "STPNOW");
#elif defined(__CUDA_ARCH__)
    // The normal image never traces, as the CUDA backend runs TRACE only in
    // its diagnostic image.
    (void)io;
#else
    strace(m, io, detail::stpnow_entries(), "STPNOW");
#endif
    bool stpnow = false;
    if (m.ocpcomm4.leverr >= 4) {
        stpnow = true;
    } else {
        stpnow = false;
    }
    if (m.ocpcomm4.maxerr == -1) {
        stpnow = false;
    }
    return stpnow;
}

// STPNOW: whether a terminating error (LEVERR 4 or more) means the program
// should stop, unless MAXERR is -1.
bool stpnow(model::Modules& m, fortran::Io& io);
#if defined(__CUDACC__)
// From the sweep: the same.
BARRACUDA_HD inline bool stpnow(model::Sweep& m, fortran::Io& io) {
    return stpnow_body(m, io);
}
#endif

// TABHED: writes the heading of printed output to unit lpr: the project's
// titles, institute, name and number, and program prognm's version.
void tabhed(model::Modules& m, fortran::Io& io, std::string_view prognm, int lpr);

}  // namespace barracuda::swan
