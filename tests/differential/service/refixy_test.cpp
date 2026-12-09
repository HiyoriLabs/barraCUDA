// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// REFIXY against the reference: the first pair setting the offsets, pairs
// relative to given offsets, values that round to an offset in single
// precision on every grid type, NaN, and the end of the file and read
// errors.

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "fortran/io.hpp"
#include "service/refixy.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void refixy_(const int* nds, float* xx, float* yy, int* ierr);

namespace barracuda::swan {
namespace {

constexpr int kUnit = 41;

struct Pairs {
    // The file, which neither side opens, so both read it as fort.41.
    std::string data;
    int calls = 1;
    int optg = 1;
    // The offsets before the first call, unless lxoffs is false.
    bool lxoffs = false;
    float xoffs = 0.F;
    float yoffs = 0.F;
};

std::string compare(const std::string& name, const Pairs& p) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const auto calls = static_cast<std::size_t>(p.calls);
    // Values the routine leaves alone at the end of the file or an error.
    const float untouched = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> xx_port(calls, untouched);
    std::vector<float> yy_port(calls, untouched);
    std::vector<int> ierr_port(calls, 5);
    std::vector<float> xx_ref = xx_port;
    std::vector<float> yy_ref = yy_port;
    std::vector<int> ierr_ref = ierr_port;

    differential::sides::Case c;
    c.files["fort.41"] = p.data;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.swcomm2.optg = p.optg;
        m.swcomm2.lxoffs = p.lxoffs;
        m.swcomm2.xoffs = p.xoffs;
        m.swcomm2.yoffs = p.yoffs;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t call = 0; call < calls; ++call) {
            refixy_(&kUnit, &xx_ref[call], &yy_ref[call], &ierr_ref[call]);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t call = 0; call < calls; ++call) {
            refixy(port_after, io, kUnit, xx_port[call], yy_port[call], ierr_port[call]);
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        for (const auto& [what, port, ref] :
             {std::tuple{"XX", &xx_port, &xx_ref}, std::tuple{"YY", &yy_port, &yy_ref}}) {
            const std::string text = differential::mismatches<float>(*port, *ref);
            if (!text.empty()) {
                report += std::string(what) + ": " + text + "\n";
            }
        }
        const std::string ierr = differential::mismatches<int>(ierr_port, ierr_ref);
        if (!ierr.empty()) {
            report += "IERR: " + ierr + "\n";
        }
        return report;
    };
    return differential::sides::compare(name, c);
}

TEST(Refixy, FirstPairSetsTheOffsets) {
    Pairs p;
    p.data = "512345.678 4312345.91\n512400.5, 4312000.25\n  -1.e3 2.5E6 extra\n512345.678 0\n";
    p.calls = 4;
    for (const int optg : {1, 3}) {
        p.optg = optg;
        EXPECT_EQ(compare("optg" + std::to_string(optg), p), "");
    }
}

TEST(Refixy, GivenOffsets) {
    Pairs p;
    p.lxoffs = true;
    p.xoffs = 512345.7F;
    p.yoffs = -20.F;
    // 512345.69 rounds to XOFFS in single precision, -20 is YOFFS, NaN
    // counts as equal to anything, and the last pair differs from the
    // offsets by less than single precision resolves.
    p.data = "512345.69 -20.0\n512345.75 -19.9999999\nNaN 3.\n4. nan\n512345.71 -19.987654321\n";
    p.calls = 5;
    for (const int optg : {1, 2, 3}) {
        p.optg = optg;
        EXPECT_EQ(compare("optg" + std::to_string(optg), p), "");
    }
}

TEST(Refixy, EndOfFile) {
    Pairs p;
    p.calls = 3;
    p.data = "1. 2.\n";
    EXPECT_EQ(compare("after-a-pair", p), "");
    p.data = "1. 2.\n3.\n";
    EXPECT_EQ(compare("in-a-pair", p), "");
    p.data = "";
    p.calls = 1;
    EXPECT_EQ(compare("empty", p), "");
}

TEST(Refixy, ReadError) {
    Pairs p;
    p.calls = 2;
    p.data = "1. 2.\n3. x\n";
    EXPECT_EQ(compare("second-value", p), "");
    p.data = "x 1.\n2. 3.\n";
    EXPECT_EQ(compare("first-value", p), "");
}

}  // namespace
}  // namespace barracuda::swan
