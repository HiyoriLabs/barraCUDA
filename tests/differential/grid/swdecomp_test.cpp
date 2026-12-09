// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDECOMP against the reference in a serial run: the block administration
// allocated afresh or reused at another size, for grids longer in x, longer
// in y and of one point, with the subdomain variables left stale.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/swdecomp.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swdecomp_();

namespace barracuda::swan {
namespace {

TEST(Swdecomp, SerialRun) {
    for (const bool allocated : {false, true}) {
        for (const auto& [mxc, myc] : {std::pair{7, 3}, std::pair{2, 9}, std::pair{1, 1}}) {
            model::Modules m{};
            m.swcomm3.mxc = mxc;
            m.swcomm3.myc = myc;
            m.swcomm3.mcgrd = 17;
            m.m_parall.mxcgl = -3;
            m.m_parall.mycgl = -4;
            m.m_parall.mcgrdgl = -5;
            m.m_parall.mxf = 6;
            m.m_parall.mxl = 7;
            m.m_parall.myf = 8;
            m.m_parall.myl = 9;
            m.m_parall.lmxl = true;
            if (allocated) {
                m.m_parall.iblkad.allocate({30}, 3);
            }
            differential::store(m);
            fortran::Io io;

            swdecomp(m, io);
            swdecomp_();

            model::Modules after{};
            differential::load(after);
            const std::vector<std::string> differences = differential::differences(m, after);
            EXPECT_TRUE(differences.empty())
                << mxc << " by " << myc << ": " << (differences.empty() ? "" : differences[0]);
            EXPECT_EQ(m.m_parall.iblkad.size(), allocated ? 30 : 41 + (20 * std::max(mxc, myc)));
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
