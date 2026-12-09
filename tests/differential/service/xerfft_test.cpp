// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// XERFFT against the reference, each call in a child process, as it stops
// the program: the message for each kind of error (an invalid argument by its
// position, inconsistent increments, L above LDIM, M above MDIM, an error of
// a lower level routine, LDIM too small) and for codes it has no message for,
// with and without trailing blanks in the routine's name, and a position too
// large for its I3.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "service/fftpack_test.hpp"
#include "service/xerfft.hpp"

namespace barracuda::swan {
namespace {

TEST(Xerfft, StopsAsReference) {
    const std::vector<std::string> names = {"cfft2i", "cfftmb ", "a_longer_routine_name"};
    const std::vector<int> infos = {1, 4, 10, 999, 1000, -1, -2, -3, -4, -5, -6, -7, 0};
    for (const std::string& name : names) {
        for (const int info : infos) {
            const differential::io::Exit reference =
                test::reference_child([&] { xerfft_(name.data(), &info, name.size()); });
            const differential::io::Exit port =
                test::port_child([&](fortran::Io& io) { xerfft(io, name, info); });
            SCOPED_TRACE("'" + name + "' " + std::to_string(info));
            EXPECT_EQ(port.status, reference.status);
            EXPECT_EQ(port.out, reference.out);
            EXPECT_EQ(port.err, reference.err);
            EXPECT_EQ(reference.out.rfind(" \nXERFFT - Fatal error!\n", 0), 0U) << reference.out;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
