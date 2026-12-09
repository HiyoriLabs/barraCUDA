// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// fortran::Stop against gfortran's STOP, each executed in a child process:
// what it writes on standard error and the exit status, for every form of
// the statement and every floating-point exception it notes.

#include <gtest/gtest.h>
#include <xmmintrin.h>

#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "fortran/stop.hpp"
#include "io_probe.hpp"

extern "C" void stop_probe(int form, int code, const char* text, int n);

namespace barracuda::differential::io {
namespace {

// A STOP statement: plain, with a code, or with a text.
struct StopStatement {
    int form = 0;
    int code = 0;
    std::string text;
};

StopStatement plain() {
    return {};
}
StopStatement numeric(int code) {
    return {.form = 1, .code = code, .text = {}};
}
StopStatement text(std::string text) {
    return {.form = 2, .code = 0, .text = std::move(text)};
}

fortran::Stop port_stop(const StopStatement& statement) {
    switch (statement.form) {
        case 0:
            return fortran::Stop();
        case 1:
            return fortran::Stop(statement.code);
        default:
            return fortran::Stop(statement.text);
    }
}

// Lowers every exception flag of the x87 status word and of MXCSR, which the
// child inherits from the tests run before.
void clear_fp_exceptions() {
    __asm__ volatile("fnclex");
    _mm_setcsr(_mm_getcsr() & ~0x3FU);
}

// Raises the exceptions by arithmetic: in MXCSR for double, in the x87
// status word for long double.
template <typename T>
void raise_fp_exceptions(unsigned flags) {
    volatile T zero = 0;
    volatile T nought = 0;
    volatile T one = 1;
    volatile T three = 3;
    volatile T big = std::numeric_limits<T>::max();
    volatile T small = std::numeric_limits<T>::min();
    volatile T denormal = std::numeric_limits<T>::denorm_min();
    volatile T result = 0;
    if ((flags & fortran::kFpInvalid) != 0) {
        result = zero / nought;
    }
    if ((flags & fortran::kFpDivideByZero) != 0) {
        result = one / zero;
    }
    if ((flags & fortran::kFpOverflow) != 0) {
        result = big * big;
    }
    if ((flags & fortran::kFpUnderflow) != 0) {
        result = small / three;
    }
    if ((flags & fortran::kFpInexact) != 0) {
        result = one / three;
    }
    if ((flags & fortran::kFpDenormal) != 0) {
        result = denormal + one;
    }
    (void)result;
}

using Raise = void (*)(unsigned);

Exit reference_stop(const StopStatement& statement, Raise raise, unsigned flags) {
    return run_child([&] {
        clear_fp_exceptions();
        raise(flags);
        stop_probe(statement.form, statement.code, statement.text.data(),
                   static_cast<int>(statement.text.size()));
    });
}

Exit port_stop_exit(const StopStatement& statement, Raise raise, unsigned flags) {
    return run_child([&] {
        clear_fp_exceptions();
        const fortran::Stop stop = port_stop(statement);
        raise(flags);
        std::exit(fortran::report_stop(stop));  // NOLINT(concurrency-mt-unsafe)
    });
}

void expect_same_stop(const StopStatement& statement, Raise raise, unsigned flags) {
    const Exit reference = reference_stop(statement, raise, flags);
    const Exit port = port_stop_exit(statement, raise, flags);
    SCOPED_TRACE(port_stop(statement).what());
    SCOPED_TRACE("flags " + std::to_string(flags));
    EXPECT_EQ(port.status, reference.status);
    EXPECT_EQ(port.out, reference.out);
    EXPECT_EQ(port.err, reference.err);
}

TEST(StopDifferential, EveryFormWritesWhatGfortranWrites) {
    const std::vector<StopStatement> statements = {plain(),
                                                   numeric(0),
                                                   numeric(3),
                                                   numeric(-1),
                                                   numeric(256),
                                                   numeric(std::numeric_limits<int>::min()),
                                                   text(""),
                                                   text("Too many warnings"),
                                                   text(" two  words  ")};
    for (const StopStatement& statement : statements) {
        expect_same_stop(statement, raise_fp_exceptions<double>, 0);
    }
}

TEST(StopDifferential, SignallingExceptionsAreNotedAsGfortranNotesThem) {
    const std::vector<unsigned> flag_sets = {fortran::kFpInvalid,
                                             fortran::kFpDivideByZero,
                                             fortran::kFpOverflow,
                                             fortran::kFpUnderflow,
                                             fortran::kFpInexact,
                                             fortran::kFpDenormal,
                                             0x3FU};
    for (const Raise raise :
         {Raise{raise_fp_exceptions<double>}, Raise{raise_fp_exceptions<long double>}}) {
        for (const unsigned flags : flag_sets) {
            expect_same_stop(plain(), raise, flags);
            expect_same_stop(numeric(2), raise, flags);
        }
    }
}

}  // namespace
}  // namespace barracuda::differential::io
