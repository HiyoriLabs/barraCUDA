// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLKP against the reference: blocks of scalars and vectors, a record for
// each point of this node and none for the others, to an unconnected unit,
// fort.31, or to the request's file, which FOR opens when the unit is 0;
// blocks none of whose points belong to this node; empty frames; a run at
// error level 4, which stops once the file is open; and the trace.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "output/swblkp.hpp"
#include "quantities.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void swblkp_(int* oqi, const int* ivtyp, const int* mxk, const int* myk, const int* voqr,
                        const float* voq, const int* ionod);

namespace barracuda::swan {
namespace {

struct Case {
    std::vector<int> ivtyp;
    int mxk;
    int myk;
    int inode;
    bool trace;
    int nref = 31;
    bool own = true;  // whether some points belong to this node
    int leverr = 0;
};

TEST(Swblkp, MatchesReference) {
    const std::vector<Case> cases = {
        {{10, 12}, 3, 2, 1, false},
        {{5, 26, 13}, 4, 3, 2, true},
        {{21, 4}, 2, 5, 3, false},
        {{10}, 0, 4, 1, true},
        {{26}, 3, 0, 1, false},
        {{}, 3, 3, 1, true},
        {{10, 12}, 3, 2, 1, false, 31, false},
        {{5, 26, 13}, 4, 3, 2, false, 0},
        {{21, 4, 10}, 2, 5, 3, true, 0},
        {{10}, 2, 2, 1, false, 0, true, 4},
    };
    // Each quantity's column; vectors and spectra take two.
    std::vector<int> voqr(171, 0);
    int ncol = 0;
    for (const int ivtype : {4, 5, 10, 12, 13, 21, 26}) {
        voqr[ivtype - 1] = ++ncol;
        if (ivtype == 5 || ivtype == 21 || ivtype == 26) {
            ++ncol;
        }
    }
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        testing::set_quantities(m);
        m.m_parall.inode = c.inode;
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.ocpcomm4.leverr = c.leverr;
        // FOR's unit numbers, as OCPINI sets them.
        m.ocpcomm4.iunmin = 0;
        m.ocpcomm4.iunmax = 99999;
        m.ocpcomm4.funlo = 21;
        m.ocpcomm4.funhi = 99999;
        m.outp_data.outp_files(1) = "block.bin";
        m.m_parall.iammaster = true;

        const int npoints = c.mxk * c.myk;
        std::vector<float> voq(static_cast<std::size_t>(npoints) * static_cast<std::size_t>(ncol));
        for (std::size_t i = 0; i < voq.size(); ++i) {
            voq[i] = static_cast<float>(i) * 0.25F;
        }
        // Points on this node, on others, and on none.
        std::vector<int> ionod(static_cast<std::size_t>(npoints));
        for (std::size_t i = 0; i < ionod.size(); ++i) {
            ionod[i] = i % 3 == 0 ? -999 : c.inode + static_cast<int>(i % 2);
            if (!c.own && ionod[i] == c.inode) {
                ionod[i] = c.inode + 2;
            }
        }
        std::vector<int> oqi_ref = {c.nref, 1, static_cast<int>(c.ivtyp.size()), 1};
        std::vector<int> oqi_port = oqi_ref;
        const int mxk = c.mxk;
        const int myk = c.myk;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                swblkp_(oqi_ref.data(), c.ivtyp.data(), &mxk, &myk, voqr.data(), voq.data(),
                        ionod.data());
                differential::load(after);
            },
            [&](fortran::Io& io) {
                swblkp(m, io, oqi_port.data(), c.ivtyp.data(), mxk, myk, voqr.data(), voq.data(),
                       ionod.data());
            },
            [&] {
                std::string text = testing::joined(differential::differences(m, after));
                if (oqi_port != oqi_ref) {
                    text += "OQI differs\n";
                }
                return text;
            });
        EXPECT_EQ(written.differences, "") << icase;
        const bool records = c.own && c.leverr < 4 && !c.ivtyp.empty() && npoints > 0;
        EXPECT_EQ(written.files.contains("fort.31"), c.nref == 31 && records) << icase;
        EXPECT_EQ(written.files.contains("block.bin"), c.nref == 0) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
