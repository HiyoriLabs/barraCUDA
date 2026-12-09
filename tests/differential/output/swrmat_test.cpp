// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWRMAT against the reference: matrices written to a binary MATLAB file
// opened for direct access with records of 4 bytes, compared byte for byte.
// The file's header before the first matrix only; names of up to 8
// characters, of exactly 8 and 16, and longer ones, written 8 bytes at a
// time; rows taken from the last (IDLA 1) or the first; an odd number of
// values, padded to 8 bytes; exception values written as NaN, and kept as
// they are when the exception value is 0; NaNs and signed zeros among the
// values; the trace. And the error message after a record that cannot be
// written, with the records after the first failure skipped: a matrix
// without values on a unit connected for sequential access, and one at a
// negative record, whose values land in the records after it.
//
// Not covered: the padding after the array flags and dimensions, which
// SWAN guards with MOD(2,BlockSize/DataSize), always 0.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "output/swrmat.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "writers.hpp"

extern "C" void swrmat_(const int* mrows, const int* ncols, const char* matnam, const float* rdata,
                        const int* ioutma, int* irec, const int* idla, const float* dumval,
                        std::size_t matnam_len);

namespace barracuda::swan {
namespace {

namespace io = differential::io;

// One matrix: its shape, name, layout, exception value and values, column
// by column; and the record to write it from, 0 to go on after the last.
struct Matrix {
    int mrows;
    int ncols;
    std::string name;
    int idla;
    float dumval;
    std::vector<float> values;
    int irec = 0;
};

// A file: how its unit is opened, and the matrices written to it in turn.
struct Case {
    bool direct;
    std::vector<Matrix> matrices;
    bool trace = false;
};

// mrows by ncols values, some of them dumval.
std::vector<float> values(int mrows, int ncols, float dumval) {
    std::vector<float> v(static_cast<std::size_t>(mrows) * static_cast<std::size_t>(ncols));
    for (std::size_t k = 0; k < v.size(); ++k) {
        v[k] = k % 4 == 1 ? dumval : (static_cast<float>(k) * 0.37F) - 1.F;
    }
    return v;
}

TEST(Swrmat, MatchesReference) {
    std::vector<float> special = values(3, 3, -9.F);
    special[2] = differential::kNaN;
    special[6] = -0.F;
    std::vector<float> zeros = values(2, 4, 0.F);
    zeros[3] = -0.F;
    const std::vector<Case> cases = {
        {true,
         {{3, 3, "Hsig", 1, -9.F, special, 1},
          {2, 4, "Hsig_19990421_064500", 3, 0.F, zeros},
          {1, 5, "Transp_x", 4, -99.F, values(1, 5, -99.F)},
          {4, 1, "Botlev_19990421__", 1, -99.F, values(4, 1, -99.F)},
          {2, 3, "Windv_x_19990421", 2, 0.F, values(2, 3, 0.F)}}},
        {true, {{5, 3, "Xp", 1, -1.E10F, values(5, 3, -1.E10F), 1}}, true},
        {false, {{0, 4, "Depth", 1, -99.F, {}, 1}}, true},
        {true, {{2, 2, "Hs", 1, -9.F, values(2, 2, -9.F), -5}}},
    };
    const int unit = 41;
    for (std::size_t icase = 0; icase < cases.size(); ++icase) {
        const Case& c = cases[icase];
        model::Modules m{};
        m.ocpcomm2.vertxt = "41.51";
        m.ocpcomm2.projid = "BARRA";
        m.ocpcomm2.projnr = "T7";
        m.ocpcomm4.printf = 33;
        m.ocpcomm4.prtest = 32;
        m.ocpcomm4.screen = 34;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
        m.m_parall.iammaster = true;
        const fortran::OpenSpec spec{.unit = unit,
                                     .file = "out.mat",
                                     .status = "REPLACE",
                                     .form = "UNFORMATTED",
                                     .access = c.direct ? "DIRECT" : "SEQUENTIAL",
                                     .recl = c.direct ? 4 : 0};
        // Filled in the child process that runs both sides.
        std::vector<int> irec_ref;
        std::vector<int> irec_port;
        int open_ref = -1;
        int open_port = -1;
        model::Modules after{};
        const auto written = testing::compare_writers(
            std::to_string(icase),
            [&] {
                differential::store(m);
                open_ref = io::reference_open(spec).iostat;
                int irec = 0;
                for (const Matrix& x : c.matrices) {
                    irec = x.irec != 0 ? x.irec : irec;
                    swrmat_(&x.mrows, &x.ncols, x.name.data(), x.values.data(), &unit, &irec,
                            &x.idla, &x.dumval, x.name.size());
                    irec_ref.push_back(irec);
                }
                differential::load(after);
            },
            [&](fortran::Io& port_io) {
                open_port = port_io.open(spec);
                int irec = 0;
                for (const Matrix& x : c.matrices) {
                    irec = x.irec != 0 ? x.irec : irec;
                    swrmat(m, port_io, x.mrows, x.ncols, x.name, x.values.data(), unit, irec,
                           x.idla, x.dumval);
                    irec_port.push_back(irec);
                }
            },
            [&] {
                std::string text = testing::joined(differential::differences(m, after));
                if (open_ref != 0 || open_port != 0) {
                    text += "OPEN failed\n";
                }
                if (irec_port != irec_ref) {
                    text += "IREC differs\n";
                }
                return text;
            });
        EXPECT_EQ(written.differences, "") << icase;
        EXPECT_TRUE(written.files.contains("out.mat")) << icase;
        // The error message goes to the print file.
        EXPECT_EQ(written.files.contains("fort.33"), icase >= 2) << icase;
        EXPECT_EQ(written.files.contains("fort.32"), c.trace) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
