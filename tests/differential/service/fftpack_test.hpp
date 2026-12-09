#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// What the tests of FFTPACK 5.1's routines (fftpack51.ftn90) share: the
// reference's entry points, random data and work arrays, and running a call
// that may stop in XERFFT in a child process.

#include <xmmintrin.h>

#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "fortran/stop.hpp"
#include "mathlib/math.hpp"

// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" {
void cfft2i_(const int* l, const int* m, double* wsave, const int* lensav, int* ier);
void cfft2b_(const int* ldim, const int* l, const int* m, std::complex<double>* c,
             const double* wsave, const int* lensav, double* work, const int* lenwrk, int* ier);
void cfft2f_(const int* ldim, const int* l, const int* m, std::complex<double>* c,
             const double* wsave, const int* lensav, double* work, const int* lenwrk, int* ier);
void cfftmi_(const int* n, double* wsave, const int* lensav, int* ier);
void cfftmb_(const int* lot, const int* jump, const int* n, const int* inc, std::complex<double>* c,
             const int* lenc, const double* wsave, const int* lensav, double* work,
             const int* lenwrk, int* ier);
void cfftmf_(const int* lot, const int* jump, const int* n, const int* inc, std::complex<double>* c,
             const int* lenc, const double* wsave, const int* lensav, double* work,
             const int* lenwrk, int* ier);
int xercon_(const int* inc, const int* jump, const int* n, const int* lot);
void cmfm1b_(const int* lot, const int* jump, const int* n, const int* inc, std::complex<double>* c,
             double* ch, const double* wa, const double* fnf, const double* fac);
void cmfm1f_(const int* lot, const int* jump, const int* n, const int* inc, std::complex<double>* c,
             double* ch, const double* wa, const double* fnf, const double* fac);
void r8_mcfti1_(const int* n, double* wa, double* fnf, double* fac);
void r8_factor_(const int* n, int* nf, double* fac);
void r8_tables_(const int* ido, const int* ip, double* wa);
void xerfft_(const char* srname, const int* info, std::size_t srname_len);
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

namespace barracuda::swan::test {

// size values drawn uniformly from [-1, 1).
inline std::vector<double> random_doubles(std::mt19937& rng, std::size_t size) {
    std::uniform_real_distribution<double> value(-1., 1.);
    std::vector<double> values(size);
    for (double& v : values) {
        v = value(rng);
    }
    return values;
}

inline std::vector<std::complex<double>> random_complex(std::mt19937& rng, std::size_t size) {
    std::uniform_real_distribution<double> value(-1., 1.);
    std::vector<std::complex<double>> values(size);
    for (std::complex<double>& v : values) {
        v = {value(rng), value(rng)};
    }
    return values;
}

// The parts of complex values, for differential::mismatches.
inline std::span<const double> parts(const std::vector<std::complex<double>>& c) {
    return {reinterpret_cast<const double*>(c.data()), 2 * c.size()};
}

// INT(LOG(REAL(N,KIND=8))/LOG(2.0D+00)), as FFTPACK sizes its arrays.
inline int int_log2(int n) {
    return static_cast<int>(math::log(static_cast<double>(n)) / math::log(2.0));
}

// The smallest LENSAV of CFFTMI, CFFTMB and CFFTMF for transforms of length n,
// and of CFFT2I, CFFT2B and CFFT2F for l by m.
inline int lensav_1d(int n) {
    return 2 * n + int_log2(n) + 4;
}
inline int lensav_2d(int l, int m) {
    return 2 * l + int_log2(l) + 2 * m + int_log2(m) + 8;
}

// Lowers every exception flag of the x87 status word and of MXCSR, so that a
// STOP in a child process notes only the exceptions of its own calls.
inline void clear_fp_exceptions() {
    __asm__ volatile("fnclex");
    _mm_setcsr(_mm_getcsr() & ~0x3FU);
}

// Runs the reference's call in a child process, which a STOP in XERFFT ends;
// a call that returns writes "returned" after what it wrote.
template <typename Call>
differential::io::Exit reference_child(const Call& call) {
    return differential::io::run_child([&] {
        clear_fp_exceptions();
        call();
        (void)differential::io::reference_flush(6);
        (void)std::fputs("returned\n", stdout);
    });
}

// Runs the port's call in a child process, ending it as the program ends at a
// STOP: the note of the exceptions signalling, the units flushed and the exit
// status.
template <typename Call>
differential::io::Exit port_child(const Call& call) {
    return differential::io::run_child([&] {
        clear_fp_exceptions();
        int status = 0;
        bool returned = false;
        {
            fortran::Io io;
            try {
                call(io);
                returned = true;
            } catch (const fortran::Stop& stop) {
                status = fortran::report_stop(stop);
            }
            (void)io.flush(6);
        }
        if (returned) {
            (void)std::fputs("returned\n", stdout);
        }
        std::exit(status);  // NOLINT(concurrency-mt-unsafe)
    });
}

}  // namespace barracuda::swan::test
