// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLOK against the reference: printed blocks (BLKP), with the table
// heading and the closing blank lines when the unit is the print file and
// without them otherwise; data blocks (BLKD and any other type) in every
// layout; factors given, and defaulted (zero or negative) to one for data
// and for print to a power of ten from the quantity's upper limit or,
// above 0.5E10, from the largest value of a scalar, the fixed 1000 of a
// direction, or the largest component of a vector; vectors and spectral
// quantities, written as two components; partitions for files whose names
// hold .raw or .RAW anywhere, with and without the time and in both kinds
// of coordinates; rows wider than one block of columns; empty frames; no
// quantities; the debug writes at ITEST 80, 90 and 150; and the trace. The
// block goes to fort.31 or the print file's fort.33, the debug writes to
// fort.32. The values the factors divide are compared after the call.
//
// Requests whose unit is 0 have FOR open their file, which holds the block,
// the partitions with their heading, or, for names that hold .mat or .MAT,
// MATLAB arrays named after the quantities, with the time in nonstationary
// runs but for the coordinates and the bottom level, and a pair for each
// vector; a second call then appends to the open file. A run at error level
// 4 stops once the file is open.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "output/swblok.hpp"
#include "quantity_names.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "writers.hpp"

extern "C" void swblok_(const char* rtype, int* oqi, const double* oqr, const int* ivtyp,
                        const float* fac, const char* psname, const int* mxk, const int* myk,
                        const int* irq, const int* voqr, float* voq, std::size_t rtype_len,
                        std::size_t psname_len);

namespace barracuda::swan {
namespace {

struct Case {
    const char* rtype;
    int nref;
    const char* file;
    std::vector<int> ivtyp;
    std::vector<float> fac;
    int idla;
    int mxk;
    int myk;
    int itest;
    bool trace;
    int nstatm;
    int kspher;
    std::vector<std::pair<int, float>> ovhexp;  // upper limits changed from the defaults
    std::string chtime = "19990421.064500";
    int leverr = 0;
    int calls = 1;  // calls in turn, each with the unit the last one left in OQI(1)
};

// Quantities written as two components.
bool two_components(int ivtype) {
    return ivtype == 5 || ivtype == 19 || ivtype == 21 || ivtype == 26 || ivtype == 29;
}

// Each quantity's column in VOQ, by VOQR, and the number of columns.
struct Columns {
    std::vector<int> ivtypes;
    std::vector<int> voqr;
    int ncol = 0;
};

Columns quantity_columns() {
    Columns q;
    q.ivtypes = {1, 2, 4, 5, 10, 12, 13, 16, 17, 19, 21, 26, 29, 52, 171};
    for (int ivtype = 100; ivtype <= 159; ++ivtype) {
        q.ivtypes.push_back(ivtype);
    }
    q.voqr.assign(171, 0);
    for (const int ivtype : q.ivtypes) {
        q.voqr[ivtype - 1] = ++q.ncol;
        if (two_components(ivtype)) {
            ++q.ncol;
        }
    }
    return q;
}

constexpr int kPrintUnit = 33;

// Runs case c on both sides, from values drawn from rng, and checks what
// they wrote. With nans, the case that scales by the largest magnitude gets
// NaNs at its last point.
void check(const Case& c, const std::string& name, std::mt19937& rng, bool nans) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const Columns columns = quantity_columns();
    const std::vector<int>& voqr = columns.voqr;
    model::Modules m{};
    testing::set_quantity_names(m);
    for (const auto& [ivtype, hexp] : c.ovhexp) {
        m.swcomm1.ovhexp(ivtype) = hexp;
    }
    m.ocpcomm2.projid = "BARRA";
    m.ocpcomm2.projnr = "T7";
    m.ocpcomm2.projt1 = "Block output";
    m.ocpcomm2.projt2 = "of SWAN";
    m.ocpcomm2.projt3 = "in a test";
    m.ocpcomm2.inst = "Delft University of Technology";
    m.ocpcomm2.vertxt = "41.51";
    m.outp_data.outp_files(2) = c.file;
    m.swcomm1.chtime = c.chtime;
    m.swcomm1.coscq = 0.8660254F;
    m.swcomm1.sincq = 0.5F;
    m.swcomm3.pi = 3.14159265F;
    m.swcomm3.dnorth = 90.F;
    m.swcomm3.nstatm = c.nstatm;
    m.swcomm4.kspher = c.kspher;
    m.ocpcomm4.printf = kPrintUnit;
    m.ocpcomm4.prtest = 32;
    m.ocpcomm4.screen = 34;
    m.ocpcomm4.itest = c.itest;
    m.ocpcomm4.ltrace = c.trace;
    m.ocpcomm4.itrace = c.trace ? 3 : 0;
    m.ocpcomm4.leverr = c.leverr;
    // FOR's unit numbers and directory separators, as OCPINI sets them.
    m.ocpcomm4.iunmin = 0;
    m.ocpcomm4.iunmax = 99999;
    m.ocpcomm4.funlo = 21;
    m.ocpcomm4.funhi = 99999;
    m.ocpcomm2.dirch1 = "\\";
    m.ocpcomm2.dirch2 = "/";
    m.m_parall.iammaster = true;

    const int npoints = c.mxk * c.myk;
    std::vector<float> voq(static_cast<std::size_t>(npoints) *
                           static_cast<std::size_t>(columns.ncol));
    const auto uniform = [&](float low, float high) { return low + ((high - low) * unit(rng)); };
    for (const int ivtype : columns.ivtypes) {
        for (int column = voqr[ivtype - 1];
             column <= voqr[ivtype - 1] + (two_components(ivtype) ? 1 : 0); ++column) {
            for (int ip = 1; ip <= npoints; ++ip) {
                float value = 0.F;
                if (ivtype == 171) {
                    value = static_cast<float>((ip * 3) % 11) + (ip % 2 == 0 ? 0.F : 0.6F);
                } else if (ivtype == 1 || ivtype == 2) {
                    value = uniform(-2.E4F, 9.E4F);
                } else if (ivtype == 10) {
                    value = ip % 5 == 2 ? -9.F : uniform(0.F, 12.F);
                } else if (ivtype == 12) {
                    value = ip % 7 == 3 ? -9.F : uniform(0.F, 25.F);
                } else if (ivtype == 13) {
                    value = ip % 6 == 4 ? -999.F : uniform(0.F, 360.F);
                } else if (ivtype == 5 || ivtype == 26) {
                    value = ip % 4 == 0 ? 0.F : uniform(-20.F, 20.F);
                } else if (ivtype >= 100) {
                    value = uniform(0.F, ivtype < 110 ? 8.F : 400.F);
                } else {
                    // Many magnitudes of both signs, exception values and zeros.
                    const float u = unit(rng);
                    if (u < 0.1F) {
                        value = m.swcomm1.ovexcv(ivtype);
                    } else if (u < 0.15F) {
                        value = u < 0.125F ? 0.F : -0.F;
                    } else {
                        const float magnitude = math::pow(10.F, -3.F + (7.F * unit(rng)));
                        value = unit(rng) < 0.3F ? -magnitude : magnitude;
                    }
                }
                voq[(static_cast<std::size_t>(column - 1) * static_cast<std::size_t>(npoints)) +
                    static_cast<std::size_t>(ip - 1)] = value;
            }
        }
    }
    // NaNs at the last point, after which the scale is not taken again: an
    // X coordinate, which MAX(FMAX,FTIP) drops, and a second wind
    // component, with which MAX(FMAX,FTIP1,FTIP2) drops the first too.
    if (nans) {
        const auto at = [&](int ivtype, int component) {
            return (static_cast<std::size_t>(voqr[ivtype - 1] + component) *
                    static_cast<std::size_t>(npoints)) -
                   1;
        };
        voq[at(1, 0)] = differential::kNaN;
        voq[at(26, 0)] = 1.E6F;
        voq[at(26, 1)] = differential::kNaN;
    }
    std::vector<float> voq_ref = voq;
    std::vector<float> voq_port = voq;

    const auto nvar = static_cast<int>(c.ivtyp.size());
    std::vector<int> oqi_ref = {c.nref, 2, nvar, c.idla};
    std::vector<int> oqi_port = oqi_ref;
    const std::vector<double> oqr = {3600., 600.};
    const std::string rtype = c.rtype;
    const std::string psname = "COMPGRID";
    const int mxk = c.mxk;
    const int myk = c.myk;
    const int irq = 3;
    model::Modules after{};
    const auto written = testing::compare_writers(
        name,
        [&] {
            differential::store(m);
            for (int call = 0; call < c.calls; ++call) {
                swblok_(rtype.data(), oqi_ref.data(), oqr.data(), c.ivtyp.data(), c.fac.data(),
                        psname.data(), &mxk, &myk, &irq, voqr.data(), voq_ref.data(), rtype.size(),
                        psname.size());
            }
            differential::load(after);
        },
        [&](fortran::Io& io) {
            for (int call = 0; call < c.calls; ++call) {
                swblok(m, io, rtype, oqi_port.data(), oqr.data(), c.ivtyp.data(), c.fac.data(),
                       psname, mxk, myk, irq, voqr.data(), voq_port.data());
            }
        },
        [&] {
            std::string text = testing::joined(differential::differences(m, after));
            if (oqi_port != oqi_ref) {
                text += "OQI differs\n";
            }
            const std::string values = differential::mismatches(std::span<const float>(voq_port),
                                                                std::span<const float>(voq_ref));
            if (!values.empty()) {
                text += "VOQ: " + values + "\n";
            }
            return text;
        });
    EXPECT_EQ(written.differences, "") << name;
    // Partitions for every point that has them, otherwise a block per
    // quantity, which prints its heading even when it has no rows; a file
    // FOR opens exists even when nothing is written to it.
    const std::string_view file = c.file;
    const bool raw =
        file.find(".raw") != std::string_view::npos || file.find(".RAW") != std::string_view::npos;
    const bool block =
        nvar > 0 && (std::string_view(c.rtype) == "BLKP" || c.idla == 4 || c.myk > 0);
    const bool writes = c.nref == kPrintUnit || c.nref == 0 || (raw ? npoints > 0 : block);
    const std::string target = c.nref == 0 ? std::string(file) : "fort." + std::to_string(c.nref);
    EXPECT_EQ(written.files.contains(target), writes) << name;
    EXPECT_EQ(written.files.contains("fort.32"), c.trace || c.itest >= 80) << name;
}

TEST(Swblok, MatchesReference) {
    std::mt19937 rng(18);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<Case> cases = {
        {"BLKP",
         kPrintUnit,
         "block.dat",
         {10, 13, 5},
         {1.F, 0.01F, 2.F},
         1,
         4,
         3,
         0,
         false,
         0,
         0,
         {}},
        {"BLKP",
         31,
         "block.dat",
         {10, 12, 13, 4, 5, 26},
         {0.F, -1.F, 0.F, 0.F, -2.F, 0.F},
         1,
         5,
         4,
         80,
         false,
         1,
         0,
         {}},
        {"BLKP",
         31,
         "block.dat",
         {1, 2, 13, 26, 19},
         {0.F, 0.F, 0.F, 0.F, 0.F},
         1,
         6,
         3,
         90,
         false,
         0,
         0,
         {{13, 1.E10F}, {26, 1.E10F}, {19, 0.6E10F}}},
        {"BLKD", 31, "block.dat", {10, 26, 21}, {0.F, -1.F, 2.5F}, 3, 4, 4, 150, true, 0, 0, {}},
        {"BLKL", 31, "BLOCK.DAT", {4, 5}, {1.F, 0.5F}, 4, 3, 5, 0, false, 0, 0, {}},
        {"BLKD", 31, "block.dat", {52, 29}, {1.F, 1.F}, 1, 7, 2, 0, false, 0, 0, {}},
        {"BLKP", 31, "part.raw", {10}, {1.F}, 1, 5, 4, 90, true, 1, 0, {}},
        {"BLKD", 31, "PART.RAW", {10, 12}, {1.F, 1.F}, 1, 4, 3, 0, false, 0, 1, {}},
        {"BLKP", kPrintUnit, "p.raw.dat", {10}, {1.F}, 1, 3, 3, 0, false, 1, 1, {}},
        {"BLKP", 31, "wide.dat", {10}, {0.F}, 1, 160, 2, 80, false, 0, 0, {{10, 1.E10F}}},
        {"BLKP", 31, "empty.dat", {1}, {0.F}, 1, 3, 0, 0, false, 0, 0, {}},
        {"BLKP", kPrintUnit, "block.dat", {21}, {1.F}, 1, 3, 2, 80, true, 0, 0, {}},
        {"BLKX", 31, "block.dat", {12, 5}, {0.F, 1.F}, 1, 2, 3, 90, false, 0, 0, {}},
        {"BLKP", 31, "none.dat", {}, {}, 1, 3, 3, 90, false, 0, 0, {}},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        check(cases[icase], std::to_string(icase), rng, icase == 2);
    }
}

TEST(Swblok, OpensItsFileWithFor) {
    std::mt19937 rng(74);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<Case> cases = {
        // MATLAB, stationary: the quantities' plain names.
        {"BLKD",
         0,
         "block.mat",
         {1, 2, 10, 52, 13, 5, 26, 21, 19},
         {1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F},
         1,
         3,
         3,
         90,
         false,
         0,
         0,
         {},
         ""},
        // MATLAB, nonstationary, twice: the time in the names of all but
        // the coordinates and the bottom level.
        {"BLKP",
         0,
         "BLOCK.MAT",
         {1, 52, 10, 12, 26, 29},
         {0.F, 0.F, 0.F, 0.F, 0.F, 0.F},
         3,
         4,
         2,
         0,
         true,
         1,
         0,
         {},
         "19990421.064500",
         0,
         2},
        // Partitions, with their heading, in both kinds of coordinates.
        {"BLKP", 0, "part.raw", {10}, {1.F}, 1, 3, 2, 0, false, 1, 0, {}},
        {"BLKP", 0, "PART.RAW", {10}, {1.F}, 1, 2, 2, 0, false, 0, 1, {}, ""},
        // Partitions for data, which have no heading.
        {"BLKD", 0, "part.raw", {10}, {1.F}, 1, 2, 3, 0, false, 0, 0, {}},
        // A printed block, written twice.
        {"BLKP", 0, "block.dat", {10, 5}, {0.F, 1.F}, 1, 4, 3, 0, false, 0, 0, {}, "", 0, 2},
        // At error level 4, the run stops once FOR has opened the file.
        {"BLKP", 0, "block.dat", {10}, {1.F}, 1, 3, 3, 0, false, 0, 0, {}, "", 4},
    };
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        check(cases[icase], "for" + std::to_string(icase), rng, false);
    }
}

}  // namespace
}  // namespace barracuda::swan
