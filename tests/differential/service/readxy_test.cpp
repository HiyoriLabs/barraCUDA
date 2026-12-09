// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// READXY against the reference: pairs read from the command file, as values
// and as name=value, with the first pair setting the offsets or relative to
// given offsets, values that round to an offset in single precision on every
// grid type, differences from an offset below the smallest normal number, and
// each kont SWAN calls it with when the pair is given, half
// given, of the wrong type or missing, with and without the test output.
//
// No case leaves a coordinate missing with kont 'UNC' where INDBLE then
// leaves READXY's XTMP or YTMP undefined.

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "fortran/io.hpp"
#include "service/readxy.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void readxy_(const char* namx, const char* namy, float* xx, float* yy, const char* kont,
                        const float* xsta, const float* ysta, std::size_t namx_len,
                        std::size_t namy_len, std::size_t kont_len);

namespace barracuda::swan {
namespace {

struct Pairs {
    // The command file, which neither side opens, so both read it as
    // fort.31.
    std::string input;
    std::string kont = "UNC";
    float xsta = 0.F;
    float ysta = 0.F;
    int calls = 1;
    int optg = 1;
    int itest = 0;
    int itrace = 0;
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
    const float untouched = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> xx_port(calls, untouched);
    std::vector<float> yy_port(calls, untouched);
    std::vector<float> xx_ref = xx_port;
    std::vector<float> yy_ref = yy_port;

    differential::sides::Case c;
    c.files["fort." + std::to_string(differential::sides::kInputUnit)] = p.input;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        // RDINIT leaves the reader past the end of a line; NWLINE moves it to
        // the start of the next, which is the command file's first.
        m.ocpcomm1.karnr = 0;
        m.ocpcomm1.kar = " ";
        m.ocpcomm4.itest = p.itest;
        m.ocpcomm4.itrace = p.itrace;
        m.swcomm2.optg = p.optg;
        m.swcomm2.lxoffs = p.lxoffs;
        m.swcomm2.xoffs = p.xoffs;
        m.swcomm2.yoffs = p.yoffs;
    };
    c.reference = [&] {
        differential::store(m);
        for (std::size_t call = 0; call < calls; ++call) {
            readxy_("XPINP", "YPINP", &xx_ref[call], &yy_ref[call], p.kont.data(), &p.xsta, &p.ysta,
                    5, 5, p.kont.size());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (std::size_t call = 0; call < calls; ++call) {
            readxy(port_after, io, "XPINP", "YPINP", xx_port[call], yy_port[call], p.kont, p.xsta,
                   p.ysta);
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
        return report;
    };
    return differential::sides::compare(name, c);
}

TEST(Readxy, FirstPairSetsTheOffsets) {
    Pairs p;
    p.input = "512345.678 4312345.91 512400.5, 4312000.25 &\n  -1.e3 2.5E6 512345.678 0 &\n 7 8\n";
    p.calls = 5;
    for (const int optg : {1, 3}) {
        p.optg = optg;
        EXPECT_EQ(compare("optg" + std::to_string(optg), p), "");
    }
}

TEST(Readxy, GivenOffsets) {
    Pairs p;
    p.lxoffs = true;
    p.xoffs = 512345.7F;
    p.yoffs = -20.F;
    // 512345.69 rounds to XOFFS in single precision and -20 is YOFFS; the
    // last pair differs from the offsets by less than single precision
    // resolves.
    p.input = "512345.69 -20.0 512345.75 -19.9999999 4 3 512345.71 -19.987654321\n";
    p.calls = 4;
    for (const int optg : {1, 2, 3}) {
        p.optg = optg;
        EXPECT_EQ(compare("optg" + std::to_string(optg), p), "");
    }
    // EQREAL takes differences up to the smallest normal number for none.
    p.xoffs = 0.F;
    p.yoffs = 0.F;
    p.input = "1e-39 -5e-40 1e-37 2e-38\n";
    p.calls = 2;
    for (const int optg : {1, 3}) {
        p.optg = optg;
        EXPECT_EQ(compare("subnormal-optg" + std::to_string(optg), p), "");
    }
}

TEST(Readxy, Names) {
    Pairs p;
    p.input = "XPINP=3 YPINP=4.5\n";
    EXPECT_EQ(compare("named", p), "");
    p.input = "xpinp = 3, ypinp=4.5\n";
    EXPECT_EQ(compare("lower-case", p), "");
    // The y first: x takes its default, and y is read by its name.
    p.kont = "STA";
    p.xsta = 2.F;
    p.ysta = 3.F;
    p.input = "YPINP=4 XPINP=3\n";
    EXPECT_EQ(compare("y-first", p), "");
}

TEST(Readxy, Konts) {
    // With the default offsets and given ones, which shift the defaults.
    const std::tuple<bool, float, float> offsets[] = {{false, 0.F, 0.F}, {true, 100.5F, -7.25F}};
    for (const auto& [lxoffs, xoffs, yoffs] : offsets) {
        const std::string at = lxoffs ? "-offsets" : "";
        Pairs p;
        p.lxoffs = lxoffs;
        p.xoffs = xoffs;
        p.yoffs = yoffs;
        p.xsta = 2.F;
        p.ysta = 3.F;
        p.itest = 10;
        // 'UNC': a changed x makes y required.
        p.input = "5 6\n";
        EXPECT_EQ(compare("unc-pair" + at, p), "");
        p.input = "5\n";
        EXPECT_EQ(compare("unc-x-only" + at, p), "");
        p.input = "5 'b'\n";
        EXPECT_EQ(compare("unc-y-character" + at, p), "");
        p.input = "'a' 6\n";
        EXPECT_EQ(compare("unc-x-character" + at, p), "");
        for (const char* kont : {"REQ", "STA", "REP"}) {
            p.kont = kont;
            const std::string label = std::string(kont) + at;
            p.input = "5 6\n";
            EXPECT_EQ(compare(label + "-pair", p), "");
            p.input = "5\n";
            EXPECT_EQ(compare(label + "-x-only", p), "");
            p.input = "2 \n";
            EXPECT_EQ(compare(label + "-x-default", p), "");
            p.input = "";
            EXPECT_EQ(compare(label + "-none", p), "");
            p.input = "; 1 2\n";
            EXPECT_EQ(compare(label + "-end-of-record", p), "");
            p.input = "x 6\n";
            EXPECT_EQ(compare(label + "-x-character", p), "");
        }
        p.kont = "REP";
        p.xsta = -1.E10F;
        p.ysta = -1.E10F;
        p.input = "1 2 3 4 / 5 6\n";
        p.calls = 4;
        EXPECT_EQ(compare("rep-points" + at, p), "");
    }
}

TEST(Readxy, TestOutput) {
    Pairs p;
    p.input = "5 6 7 8\n";
    p.calls = 2;
    p.itest = 10;
    p.itrace = 1;
    EXPECT_EQ(compare("traced", p), "");
}

}  // namespace
}  // namespace barracuda::swan
