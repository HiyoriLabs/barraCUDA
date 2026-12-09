// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SBLKPT against the reference: the printed block (ipd 1) with its heading,
// with and without the time, in one block of columns or several (rows of
// more than 151 points), for every width DEC_BLOCK can give, including 0;
// the bare blocks of FLT_BLOCK, all at once (idla 4) or row by row from
// either end; the values divided by the factor in place, or left alone
// within 0.001 of 1, on both sides of that bound; empty grids; and the
// debug writes at ITEST 80 and 150 and the trace. The block goes to
// fort.31, the debug writes to fort.32.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "output/sblkpt.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "writers.hpp"

extern "C" void sblkpt_(const int* ipd, const int* nref, const float* dfac, const char* psname,
                        const char* qunit, const int* mxk, const int* myk, const int* idla,
                        const char* string, float* oqvals, std::size_t psname_len,
                        std::size_t qunit_len, std::size_t string_len);

namespace barracuda::swan {
namespace {

struct Case {
    int ipd;
    int idla;
    float dfac;
    int mxk;
    int myk;
    int dec_block;
    const char* flt_block;
    int nstatm;
    int itest;
    bool trace;
    const char* out_comment;
};

// A name padded to its CHARACTER length.
std::string padded(const std::string& text, std::size_t length) {
    std::string result = text;
    result.resize(length, ' ');
    return result;
}

TEST(Sblkpt, MatchesReference) {
    std::mt19937 rng(360);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::vector<Case> cases = {
        {1, 1, 1.F, 7, 4, 4, "(6E12.4)", 0, 0, false, "%"},
        {1, 1, 0.01F, 5, 3, 2, "(6E12.4)", 1, 0, false, "%"},
        {1, 3, 100.F, 160, 2, 6, "(6E12.4)", 1, 80, true, "%"},
        {1, 4, 1.0005F, 4, 4, 0, "(6E12.4)", 0, 150, false, "!"},
        {1, 1, 3.7F, 303, 1, 9, "(6E12.4)", 0, 80, false, "%"},
        {1, 1, 1.F, 1, 1, 1, "(6E12.4)", 1, 0, false, "%"},
        {1, 1, 0.999F, 3, 2, 3, "(6E12.4)", 0, 0, false, "%"},
        {1, 1, 1.001F, 3, 2, 5, "(6E12.4)", 0, 0, false, "%"},
        {1, 1, 1.F, 0, 3, 4, "(6E12.4)", 1, 80, true, "%"},
        {1, 1, 1.F, 3, 0, 4, "(6E12.4)", 0, 80, false, "%"},
        {2, 1, 1.F, 6, 3, 4, "(6E12.4)", 0, 0, false, "%"},
        {2, 3, 0.1F, 6, 3, 4, "(8F10.3)", 0, 150, false, "%"},
        {2, 4, 1.002F, 3, 5, 4, "(10F8.3)", 0, 0, false, "%"},
        {3, 4, 1.F, 5, 4, 4, "(1P,5E14.6)", 0, 0, true, "%"},
        {3, 1, 2.5F, 7, 2, 4, "(6E12.4)", 1, 80, false, "%"},
        {3, 3, 1.001F, 4, 3, 4, "(6E12.4)", 0, 0, false, "%"},
        {3, 1, 0.999F, 4, 3, 4, "(6E12.4)", 0, 0, false, "%"},
        {2, 1, 1.F, 4, 0, 4, "(6E12.4)", 0, 150, false, "%"},
        {3, 4, 1.F, 0, 2, 4, "(6E12.4)", 0, 0, false, "%"},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        m.ocpcomm2.projnr = "T7";
        m.swcomm1.chtime = "19990421.064500";
        m.swcomm3.nstatm = c.nstatm;
        m.outp_data.dec_block = c.dec_block;
        m.outp_data.flt_block = c.flt_block;
        m.outp_data.out_comment = c.out_comment;
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.itest = c.itest;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.m_parall.iammaster = true;

        // Values over many magnitudes, to fill and overflow the fields, the
        // exception value, and zeros of both signs.
        std::vector<float> voq(static_cast<std::size_t>(c.mxk) * static_cast<std::size_t>(c.myk));
        for (float& value : voq) {
            const float u = unit(rng);
            if (u < 0.1F) {
                value = -9.F;
            } else if (u < 0.15F) {
                value = u < 0.125F ? 0.F : -0.F;
            } else {
                const float magnitude = math::pow(10.F, -3.F + (8.F * unit(rng)));
                value = unit(rng) < 0.3F ? -magnitude : magnitude;
            }
        }
        std::vector<float> voq_ref = voq;
        std::vector<float> voq_port = voq;

        const int ipd = c.ipd;
        const int nref = 31;
        const float dfac = c.dfac;
        const int mxk = c.mxk;
        const int myk = c.myk;
        const int idla = c.idla;
        const std::string psname = "COMPGRID";
        const std::string qunit = padded(icase % 2 == 0 ? "m" : "m2/s", 16);
        // A quantity's name, or a vector's component's (OVLNAM//'X-comp').
        const std::string string =
            icase % 3 == 0 ? padded("Wind velocity at 10 m above sea level", 40) + "X-comp"
                           : padded("Significant wave height", 40);
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                sblkpt_(&ipd, &nref, &dfac, psname.data(), qunit.data(), &mxk, &myk, &idla,
                        string.data(), voq_ref.data(), psname.size(), qunit.size(), string.size());
                differential::load(after);
            },
            [&](fortran::Io& io) {
                sblkpt(m, io, ipd, nref, dfac, psname, qunit, mxk, myk, idla, string,
                       voq_port.data());
            },
            [&] {
                std::string text = testing::joined(differential::differences(m, after));
                const std::string values = differential::mismatches(
                    std::span<const float>(voq_port), std::span<const float>(voq_ref));
                if (!values.empty()) {
                    text += "OQVALS: " + values + "\n";
                }
                return text;
            });
        EXPECT_EQ(written.differences, "") << icase;
        const bool block = c.ipd == 1 || c.idla == 4 || c.myk > 0;
        EXPECT_EQ(written.files.contains("fort.31"), block) << icase;
        const bool debug = c.trace || c.itest >= 150 || (c.itest >= 80 && c.ipd == 1 && c.mxk > 0);
        EXPECT_EQ(written.files.contains("fort.32"), debug) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
