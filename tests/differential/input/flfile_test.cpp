// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FLFILE against the reference: scalar and vector fields read from their
// files, interpolated to the computational grid, rotated and interpolated
// in time; from regular input grids and at the vertices of an unstructured
// grid; one or two fields read in a call, or none; free and fixed format;
// series that end by time and by the end of their file; units that are not
// open; consecutive time steps; a run that has stopped; and the test
// output.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "input/flfile.hpp"
#include "mathlib/math.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void flfile_(const int* igr1, const int* igr2, float* arr, float* arr2, const int* jx1,
                        const int* jx2, const int* jx3, const int* jy1, const int* jy2,
                        const int* jy3, const float* cosfc, const float* sinfc, float* compda,
                        const float* xcgrid, const float* ycgrid, const int* kgrpnt, int* ierr);

namespace barracuda::swan {
namespace {

constexpr int kMxc = 5;
constexpr int kMyc = 4;
constexpr int kMcgrd = (kMxc * kMyc) + 1;
constexpr int kMcmvar = 8;
constexpr int kNverts = 4;
constexpr float kException = -99.F;
constexpr std::array<int, 2> kUnits{41, 42};
constexpr std::array<const char*, 2> kFiles{"x.dat", "y.dat"};

struct Fields {
    // The wind's two components (input grids 5 and 6), or the friction
    // (input grid 4).
    bool vector = false;
    int jx1 = 1;
    int jx2 = 2;
    int jx3 = 3;
    int jy1 = 7;
    int jy2 = 5;
    int jy3 = 6;
    double timco = 5000.;
    double dt = 1200.;
    double ifltim = 3600.;
    double iflint = 3600.;
    double iflend = 18000.;
    // The time steps, each a call DT after the previous one.
    int steps = 1;
    // The fields in each file.
    std::array<int, 2> fields{6, 6};
    // Whether each component's unit is open; IFLNDS is 0 otherwise.
    std::array<bool, 2> open{true, true};
    // Whether each component is given at the vertices (IGTYPE 3).
    std::array<bool, 2> at_vertices{false, false};
    // The first component in fixed format.
    bool fixed = false;
    int idla = 1;
    int nhed = 1;
    float vfac = 1.F;
    int itest = 0;
    int itrace = 0;
    int leverr = 0;
};

// Input grid igr, regular or the vertices; the two components have
// different grids.
void input_grid(model::Swcomm2& c2, int igr, int component, bool at_vertices) {
    if (at_vertices) {
        c2.igtype(igr) = 3;
        c2.mxg(igr) = kNverts;
        c2.myg(igr) = 1;
        return;
    }
    const float alpha = component == 0 ? 0.3F : -0.2F;
    c2.igtype(igr) = 1;
    c2.mxg(igr) = component == 0 ? 5 : 4;
    c2.myg(igr) = component == 0 ? 4 : 5;
    c2.xpg(igr) = component == 0 ? -3.F : -12.F;
    c2.ypg(igr) = component == 0 ? -4.F : 6.F;
    c2.alpg(igr) = alpha;
    c2.cospg(igr) = math::cos(alpha);
    c2.sinpg(igr) = math::sin(alpha);
    c2.dxg(igr) = component == 0 ? 25.F : 30.F;
    c2.dyg(igr) = component == 0 ? 18.F : 12.5F;
    c2.excfld(igr) = kException;
}

// The file of one component: its fields in layout IDLA 1 or 3, each after
// its heading lines, with some exception values.
std::string field_file(const Fields& f, int component, int mxg, int myg) {
    std::string text;
    std::array<char, 32> item{};
    for (int k = 1; k <= f.fields.at(static_cast<std::size_t>(component)); ++k) {
        for (int ih = 1; ih <= f.nhed; ++ih) {
            text += "field " + std::to_string(k) + " heading " + std::to_string(ih) + "\n";
        }
        for (int row = 1; row <= myg; ++row) {
            const int iy = f.idla == 1 ? myg + 1 - row : row;
            for (int ix = 1; ix <= mxg; ++ix) {
                const int n = (ix * 7) + (iy * 13) + (k * 5) + (component * 3);
                const float value = (ix + iy + k) % 9 == 0
                                        ? kException
                                        : (static_cast<float>((n % 23) - 9) * 0.73F) +
                                              (0.01F * static_cast<float>(k));
                const bool fixed = f.fixed && component == 0;
                (void)std::snprintf(item.data(), item.size(), fixed ? "%8.3f" : "%.4f ",
                                    static_cast<double>(value));
                text += item.data();
            }
            text += "\n";
        }
    }
    return text;
}

std::string compare(const std::string& name, const Fields& f) {
    const int igr1 = f.vector ? 5 : 4;
    const int igr2 = f.vector ? 6 : 0;
    const std::array<int, 2> igr{igr1, igr2};
    const int components = f.vector ? 2 : 1;
    const bool unstructured = f.at_vertices[0] || f.at_vertices[1];
    const int jy1 = f.vector ? f.jy1 : 0;
    const int jy2 = f.vector ? f.jy2 : 0;
    const int jy3 = f.vector ? f.jy3 : 0;
    const float cosfc = f.vector ? math::cos(0.6F) : 1.F;
    const float sinfc = f.vector ? math::sin(0.6F) : 0.F;

    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> xcgrid(static_cast<std::size_t>(kMxc * kMyc));
    std::vector<float> ycgrid = xcgrid;
    std::vector<int> kgrpnt(xcgrid.size());
    for (int iy = 1; iy <= kMyc; ++iy) {
        for (int ix = 1; ix <= kMxc; ++ix) {
            const int point = (ix - 1) + ((iy - 1) * kMxc);
            const auto k = static_cast<std::size_t>(point);
            xcgrid[k] =
                -8.F + (22.F * static_cast<float>(ix - 1)) + (4.F * static_cast<float>(iy - 1));
            ycgrid[k] =
                3.F + (15.F * static_cast<float>(iy - 1)) - (5.F * static_cast<float>(ix - 1));
            // Dry points, and the whole grid when the fields are at the
            // vertices.
            kgrpnt[k] = unstructured || (ix + (2 * iy)) % 7 == 0 ? 1 : 1 + ix + ((iy - 1) * kMxc);
        }
    }
    std::vector<float> compda_port(static_cast<std::size_t>(kMcgrd * kMcmvar));
    for (int j = 1; j <= kMcmvar; ++j) {
        for (int indx = 1; indx <= kMcgrd; ++indx) {
            const int element = (indx - 1) + ((j - 1) * kMcgrd);
            compda_port[static_cast<std::size_t>(element)] = (0.3F * static_cast<float>(indx)) -
                                                             (0.7F * static_cast<float>(j)) +
                                                             (0.05F * static_cast<float>(indx * j));
        }
    }
    // A point with no velocity at either time.
    for (const int j : {f.jx2, f.jx3, jy2, jy3}) {
        if (j > 0) {
            const int element = (j - 1) * kMcgrd;
            compda_port[static_cast<std::size_t>(element)] = 0.F;
        }
    }
    std::vector<float> compda_ref = compda_port;
    std::vector<float> arr_port(64);
    for (std::size_t k = 0; k < arr_port.size(); ++k) {
        arr_port[k] = 1.25F + (0.5F * static_cast<float>(k));
    }
    std::vector<float> arr2_port(f.vector ? arr_port.size() : 1);
    for (std::size_t k = 0; k < arr2_port.size(); ++k) {
        arr2_port[k] = -2.F + (0.25F * static_cast<float>(k));
    }
    std::vector<float> arr_ref = arr_port;
    std::vector<float> arr2_ref = arr2_port;
    std::vector<int> ierr_port(static_cast<std::size_t>(f.steps), -7);
    std::vector<int> ierr_ref = ierr_port;

    differential::sides::Case c;
    {
        model::Swcomm2 c2{};
        for (int i = 0; i < components; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            input_grid(c2, igr.at(ui), i, f.at_vertices.at(ui));
            c.files[kFiles.at(ui)] = field_file(f, i, c2.mxg(igr.at(ui)), c2.myg(igr.at(ui)));
        }
    }
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm4.itest = f.itest;
        m.ocpcomm4.itrace = f.itrace;
        m.ocpcomm4.leverr = f.leverr;
        m.swcomm3.mxc = kMxc;
        m.swcomm3.myc = kMyc;
        m.swcomm3.mcgrd = kMcgrd;
        m.swcomm3.mcmvar = kMcmvar;
        m.timecomm.timco = f.timco;
        m.timecomm.dt = f.dt;
        model::Swcomm2& c2 = m.swcomm2;
        for (int i = 0; i < components; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const int g = igr.at(ui);
            input_grid(c2, g, i, f.at_vertices.at(ui));
            c2.ifltim(g) = f.ifltim;
            c2.iflint(g) = f.iflint;
            c2.iflend(g) = f.iflend;
            c2.iflbeg(g) = f.ifltim;
            c2.iflnds(g) = f.open.at(ui) ? kUnits.at(ui) : 0;
            c2.iflndf(g) = 0;
            c2.iflidl(g) = f.idla;
            c2.iflfac(g) = f.vfac;
            c2.iflnhd(g) = f.nhed;
            c2.iflnhf(g) = 0;
            c2.ifldyn(g) = 1;
            if (f.fixed && i == 0) {
                c2.iflifm(g) = 2;
                c2.iflfrm(g) = "(5F8.3)";
            } else {
                c2.iflifm(g) = 0;
                c2.iflfrm(g) = "";
            }
        }
        if (unstructured) {
            model::SwanGriddata& gd = m.swangriddata;
            gd.nverts = kNverts;
            gd.xcugrd.allocate({kNverts});
            gd.ycugrd.allocate({kNverts});
            const std::array<float, kNverts> x{4.F, 61.5F, 120.F, -30.F};
            const std::array<float, kNverts> y{2.F, 30.25F, 9.F, 40.F};
            for (int i = 1; i <= kNverts; ++i) {
                gd.xcugrd(i) = x.at(static_cast<std::size_t>(i - 1));
                gd.ycugrd(i) = y.at(static_cast<std::size_t>(i - 1));
            }
        }
    };
    const auto units = [&](auto&& connect) {
        for (int i = 0; i < components; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            if (f.open.at(ui)) {
                connect(fortran::OpenSpec{
                    .unit = kUnits.at(ui), .file = kFiles.at(ui), .status = "OLD"});
            }
        }
    };
    c.reference = [&] {
        differential::store(m);
        units([](const fortran::OpenSpec& spec) {
            ASSERT_EQ(differential::io::reference_open(spec).iostat, 0);
        });
        for (std::size_t step = 0; step < ierr_ref.size(); ++step) {
            if (step > 0) {
                model::Modules now;
                differential::load(now);
                now.timecomm.timco = now.timecomm.timco + f.dt;
                differential::store(now);
            }
            flfile_(&igr1, &igr2, arr_ref.data(), arr2_ref.data(), &f.jx1, &f.jx2, &f.jx3, &jy1,
                    &jy2, &jy3, &cosfc, &sinfc, compda_ref.data(), xcgrid.data(), ycgrid.data(),
                    kgrpnt.data(), &ierr_ref[step]);
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        units([&io](const fortran::OpenSpec& spec) { ASSERT_EQ(io.open(spec), 0); });
        for (std::size_t step = 0; step < ierr_port.size(); ++step) {
            if (step > 0) {
                port_after.timecomm.timco = port_after.timecomm.timco + f.dt;
            }
            flfile(port_after, io, igr1, igr2, arr_port.data(), arr2_port.data(), f.jx1, f.jx2,
                   f.jx3, jy1, jy2, jy3, cosfc, sinfc, compda_port.data(), xcgrid.data(),
                   ycgrid.data(), kgrpnt.data(), ierr_port[step]);
        }
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const auto add = [&report](const char* what, const std::string& mismatches) {
            if (!mismatches.empty()) {
                report += std::string(what) + ": " + mismatches + "\n";
            }
        };
        add("COMPDA", differential::mismatches<float>(compda_port, compda_ref));
        add("ARR", differential::mismatches<float>(arr_port, arr_ref));
        add("ARR2", differential::mismatches<float>(arr2_port, arr2_ref));
        add("IERR", differential::mismatches<int>(ierr_port, ierr_ref));
        return report;
    };
    return differential::sides::compare(name, c);
}

TEST(Flfile, Scalar) {
    Fields f;
    EXPECT_EQ(compare("one-read", f), "");
    f.timco = 9100.;
    f.jx1 = 4;
    f.vfac = 0.01F;
    EXPECT_EQ(compare("two-reads", f), "");
    f.timco = 3000.;
    EXPECT_EQ(compare("no-read", f), "");
    f.timco = 5000.;
    f.fixed = true;
    f.idla = 3;
    f.nhed = 0;
    EXPECT_EQ(compare("fixed-format", f), "");
}

TEST(Flfile, Vector) {
    Fields f;
    f.vector = true;
    EXPECT_EQ(compare("one-read", f), "");
    f.timco = 9100.;
    f.jx1 = 1;
    f.jy1 = 1;
    f.idla = 3;
    f.nhed = 2;
    EXPECT_EQ(compare("two-reads", f), "");
    f.timco = 3600.;
    f.jx1 = 4;
    f.jy1 = 7;
    EXPECT_EQ(compare("no-read", f), "");
}

TEST(Flfile, TimeSteps) {
    Fields f;
    f.steps = 7;
    f.dt = 1500.;
    f.iflend = 12000.;
    EXPECT_EQ(compare("scalar", f), "");
    f.vector = true;
    f.itest = 60;
    EXPECT_EQ(compare("vector", f), "");
}

TEST(Flfile, SeriesEnds) {
    Fields f;
    // By time: the next field would be past IFLEND.
    f.timco = 9100.;
    f.iflend = 7200.;
    EXPECT_EQ(compare("by-time", f), "");
    f.vector = true;
    EXPECT_EQ(compare("by-time-vector", f), "");
    // By the end of the file.
    f.iflend = 36000.;
    f.fields = {1, 6};
    f.vector = false;
    EXPECT_EQ(compare("by-file", f), "");
    f.vector = true;
    EXPECT_EQ(compare("by-file-vector", f), "");
    // The second component's file ends: SWAN goes on with the first.
    f.fields = {6, 1};
    EXPECT_EQ(compare("by-file-second", f), "");
}

TEST(Flfile, UnitNotOpen) {
    Fields f;
    f.open = {false, false};
    f.timco = 9100.;
    EXPECT_EQ(compare("silent", f), "");
    f.itest = 20;
    EXPECT_EQ(compare("warned", f), "");
    f.vector = true;
    EXPECT_EQ(compare("vector", f), "");
    f.open = {true, false};
    f.itest = 0;
    EXPECT_EQ(compare("second-component", f), "");
}

TEST(Flfile, Vertices) {
    Fields f;
    f.at_vertices = {true, false};
    f.timco = 9100.;
    EXPECT_EQ(compare("scalar", f), "");
    f.vector = true;
    EXPECT_EQ(compare("first-component", f), "");
    f.at_vertices = {false, true};
    EXPECT_EQ(compare("second-component", f), "");
}

TEST(Flfile, Stopped) {
    Fields f;
    f.leverr = 4;
    f.timco = 9100.;
    EXPECT_EQ(compare("scalar", f), "");
    f.vector = true;
    EXPECT_EQ(compare("vector", f), "");
    // Only the second component is read.
    f.open = {false, true};
    EXPECT_EQ(compare("second-component", f), "");
}

TEST(Flfile, TestOutput) {
    Fields f;
    f.vector = true;
    f.timco = 9100.;
    f.itest = 60;
    f.itrace = 1;
    EXPECT_EQ(compare("itest-60", f), "");
}

}  // namespace
}  // namespace barracuda::swan
