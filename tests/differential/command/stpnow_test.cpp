// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// STPNOW against the reference, for error levels 0 to 5 under MAXERR -1 to 4.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "command/ocpmix.hpp"
#include "fortran/io.hpp"
#include "support/modules_bridge.hpp"

extern "C" int stpnow_();

namespace barracuda::swan {
namespace {

TEST(Stpnow, MatchesReference) {
    for (int maxerr = -1; maxerr <= 4; ++maxerr) {
        for (int leverr = 0; leverr <= 5; ++leverr) {
            model::Modules m{};
            m.ocpcomm4.maxerr = maxerr;
            m.ocpcomm4.leverr = leverr;
            differential::store(m);
            fortran::Io io;

            const bool port = stpnow(m, io);
            const bool ref = stpnow_() != 0;
            EXPECT_EQ(port, ref) << "maxerr " << maxerr << " leverr " << leverr;

            model::Modules after{};
            differential::load(after);
            const std::vector<std::string> differences = differential::differences(m, after);
            EXPECT_TRUE(differences.empty()) << (differences.empty() ? "" : differences[0]);
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
