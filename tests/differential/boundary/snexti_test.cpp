// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SNEXTI against the reference, one time step of a computation:
// - the boundary: one boundary file read by the master node, and boundary
//   points interpolated from the two spectra on either side, with test
//   points on them, on another node, and in a stationary computation that
//   iterates, where AC1 takes AC2 first;
// - every input field that varies in time, read on from its file: wind,
//   friction, water level with the depth that follows it (with and without
//   setup), current limited in shallow water and reported in ERRPTS,
//   vegetation, turbulent viscosity, mud, ice and the sea-swell fields, each
//   with its test points;
// - a run that has stopped.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "boundary/snexti.hpp"
#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void snexti_(float* bspecs, const int* bgridp, float* compda, float* ac1, float* ac2,
                        const float* spcsig, const float* spcdir, const float* xcgrid,
                        const float* ycgrid, const int* kgrpnt, const int* xytst,
                        const float* depth, float* wlevl, float* fric, float* uxb, float* uyb,
                        float* nplaf, float* turbf, float* mudlf, float* wxi, float* aicef,
                        float* hicef, float* hssf, float* tssf, float* dssf, float* wyi);

namespace barracuda::swan {
namespace {

constexpr int kMxc = 5;
constexpr int kMyc = 4;
constexpr int kPoints = kMxc * kMyc;
constexpr int kMcgrd = kPoints + 1;
constexpr int kMdc = 12;
constexpr int kMsc = 10;
constexpr int kNbspec = 2;
constexpr int kBoundaryUnit = 40;
constexpr int kTestUnit = 34;
constexpr int kErrpts = 35;

// The COMPDA columns.
enum Column : std::uint8_t {
    kDp1 = 1,
    kDp2,
    kDpsav,
    kWlv1,
    kWlv2,
    kWlv3,
    kVx1,
    kVx2,
    kVx3,
    kVy1,
    kVy2,
    kVy3,
    kWx2,
    kWx3,
    kWy2,
    kWy3,
    kFrc2,
    kFrc3,
    kHsibc,
    kNpla2,
    kNpla3,
    kTurb2,
    kTurb3,
    kMudl1,
    kMudl2,
    kMudl3,
    kAice2,
    kAice3,
    kHice2,
    kHice3,
    kHss2,
    kHss3,
    kTss2,
    kTss3,
    kDss2,
    kDss3
};
constexpr int kMcmvar = kDss3;

// The input grids that vary in time, with their units.
constexpr std::array<int, 15> kFields = {2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 1};

struct Step {
    bool fields = false;
    bool boundary = true;
    int nptst = 2;
    int inode = 1;
    int nstatc = 0;
    int itermx = 1;
    int lsetup = 0;
    int leverr = 0;
    int itest = 0;
};

// The value of field igr at input grid point (ix, iy) at time level k: depth
// for the bottom (one point very shallow), then water levels, currents,
// winds and so on, of their sizes.
float field_value(int igr, int ix, int iy, int k) {
    const float wave = std::sin((0.7F * static_cast<float>(ix)) + (1.3F * static_cast<float>(iy)) +
                                static_cast<float>(k));
    switch (igr) {
        case 1:
            return ix == 2 && iy == 2 ? 0.05F : 2.F + (3.F * static_cast<float>(ix + iy));
        case 7:
            return 0.4F * wave;
        case 2:
        case 3:
            return (ix == 2 && iy == 2 ? 4.F : 0.6F) + (0.3F * wave);
        case 5:
        case 6:
            return 8.F + (5.F * wave);
        case 4:
            return 0.067F + (0.01F * wave);
        default:
            return 1.F + (0.5F * wave) + (0.1F * static_cast<float>(igr));
    }
}

std::string field_file(int igr) {
    std::string text;
    for (int k = 1; k <= 3; ++k) {
        for (int iy = kMyc; iy >= 1; --iy) {
            for (int ix = 1; ix <= kMxc; ++ix) {
                text += std::format(" {:.5f}", field_value(igr, ix, iy, k));
            }
            text += "\n";
        }
    }
    return text;
}

// A spectrum peaked at 0.1 Hz and 40 degrees, with noise.
double density(int ifre, int iang, int shift) {
    const double f = 0.05 * std::pow(1.1, ifre - 1);
    const double fp = 0.1 / f;
    const double ef = 0.01 * std::pow(fp, 5) * std::exp(-1.25 * std::pow(fp, 4));
    const double cs = std::cos((2. * M_PI * (iang - 1) / kMdc) - 0.7 - (0.2 * shift));
    return cs > 0. ? ef * cs * cs * cs * cs : 0.;
}

std::string boundary_file() {
    std::string text;
    for (int shift = 0; shift < kNbspec; ++shift) {
        text += std::format("FACTOR\n{:18.8E}\n", 1.2345678E-05 * (shift + 1));
        for (int ifre = 1; ifre <= kMsc; ++ifre) {
            for (int iang = 1; iang <= kMdc; ++iang) {
                text += std::format(" {:4d}", std::lround(9000. * density(ifre, iang, shift)));
            }
            text += "\n";
        }
    }
    return text;
}

std::string compare(const std::string& label, const Step& s) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> spcsig(kMsc);
    std::vector<float> spcdir(static_cast<std::size_t>(kMdc) * 6);
    std::vector<float> xcgrid(kPoints);
    std::vector<float> ycgrid(kPoints);
    std::vector<int> kgrpnt(kPoints);
    for (int iy = 1; iy <= kMyc; ++iy) {
        for (int ix = 1; ix <= kMxc; ++ix) {
            const int point = (ix - 1) + ((iy - 1) * kMxc);
            const auto k = static_cast<std::size_t>(point);
            xcgrid[k] = 100.F * static_cast<float>(ix - 1);
            ycgrid[k] = 100.F * static_cast<float>(iy - 1);
            kgrpnt[k] = 1 + ix + ((iy - 1) * kMxc);
        }
    }
    const std::vector<int> xytst = {1, 1, 3, 2};
    // Boundary points: weights of the two spectra on either side, and one
    // that is not interpolated.
    const std::vector<int> bgridp = {2, 1, 1000, 1, 0,   1, 3, 1, 600, 1, 400,  2,
                                     4, 1, 250,  2, 750, 1, 5, 0, 0,   1, 1000, 2};
    // COMPDA as the previous time step left it: depths of 8 m, water levels
    // of 0.1 m and currents of 0.4 m/s, and other values for the rest.
    std::vector<float> compda_port(static_cast<std::size_t>(kMcgrd) * kMcmvar);
    for (std::size_t i = 0; i < compda_port.size(); ++i) {
        compda_port[i] = 0.5F + (0.01F * static_cast<float>(i % 211));
    }
    const auto fill_column = [&compda_port](int j, float value) {
        for (int indx = 1; indx <= kMcgrd; ++indx) {
            const int element = (indx - 1) + ((j - 1) * kMcgrd);
            compda_port[static_cast<std::size_t>(element)] = value;
        }
    };
    for (const int j : {kDp1, kDp2, kDpsav}) {
        fill_column(j, 8.F);
    }
    for (const int j : {kWlv1, kWlv2, kWlv3}) {
        fill_column(j, 0.1F);
    }
    for (const int j : {kVx1, kVx2, kVx3, kVy1, kVy2, kVy3}) {
        fill_column(j, 0.4F);
    }
    const std::size_t spectrum = static_cast<std::size_t>(kMdc) * kMsc;
    std::vector<float> ac2_port(spectrum * kMcgrd);
    for (std::size_t i = 0; i < ac2_port.size(); ++i) {
        ac2_port[i] = 1.E-3F * static_cast<float>(1 + (i % 97));
    }
    std::vector<float> ac1_port(ac2_port.size(), 9.F);
    std::vector<float> bspecs_port(spectrum * kNbspec * 2, 1.E-4F);
    std::map<int, std::vector<float>> arrays_port;
    for (const int igr : kFields) {
        arrays_port[igr].assign(kPoints, 0.F);
    }
    for (int k = 0; k < kPoints; ++k) {
        arrays_port[1][static_cast<std::size_t>(k)] =
            field_value(1, 1 + (k % kMxc), 1 + (k / kMxc), 0);
    }
    std::vector<float> compda_ref = compda_port;
    std::vector<float> ac2_ref = ac2_port;
    std::vector<float> ac1_ref = ac1_port;
    std::vector<float> bspecs_ref = bspecs_port;
    std::map<int, std::vector<float>> arrays_ref = arrays_port;
    const auto unit = [](int igr) { return 40 + igr; };

    differential::sides::Case c;
    c.files["bnd.sp2"] = boundary_file();
    for (const int igr : kFields) {
        c.files[std::format("field{}.dat", igr)] = field_file(igr);
    }
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        model::Swcomm2& c2 = m.swcomm2;
        model::Swcomm3& c3 = m.swcomm3;
        m.ocpcomm4.itest = s.itest;
        m.ocpcomm4.prtest = kTestUnit;
        m.ocpcomm4.leverr = s.leverr;
        m.swcomm1.errpts = kErrpts;
        m.m_parall.inode = s.inode;
        m.swcomm4.nptst = s.nptst;
        c3.mdc = kMdc;
        c3.msc = kMsc;
        c3.mxc = kMxc;
        c3.myc = kMyc;
        c3.mcgrd = kMcgrd;
        c3.mcmvar = kMcmvar;
        c3.fulcir = true;
        c3.ddir = c3.pi2 / static_cast<float>(kMdc);
        c3.frintf = std::log(1.1F);
        c3.nstatc = s.nstatc;
        c3.itermx = s.itermx;
        c3.lsetup = s.lsetup;
        c3.wlev = 0.5F;
        c3.jdp1 = kDp1;
        c3.jdp2 = kDp2;
        c3.jdpsav = kDpsav;
        c3.jwlv1 = kWlv1;
        c3.jwlv2 = kWlv2;
        c3.jwlv3 = kWlv3;
        c3.jvx1 = kVx1;
        c3.jvx2 = kVx2;
        c3.jvx3 = kVx3;
        c3.jvy1 = kVy1;
        c3.jvy2 = kVy2;
        c3.jvy3 = kVy3;
        c3.jwx2 = kWx2;
        c3.jwx3 = kWx3;
        c3.jwy2 = kWy2;
        c3.jwy3 = kWy3;
        c3.jfrc2 = kFrc2;
        c3.jfrc3 = kFrc3;
        c3.jhsibc = kHsibc;
        c3.jnpla2 = kNpla2;
        c3.jnpla3 = kNpla3;
        c3.jturb2 = kTurb2;
        c3.jturb3 = kTurb3;
        c3.jmudl1 = kMudl1;
        c3.jmudl2 = kMudl2;
        c3.jmudl3 = kMudl3;
        c3.jaice2 = kAice2;
        c3.jaice3 = kAice3;
        c3.jhice2 = kHice2;
        c3.jhice3 = kHice3;
        c3.jhss2 = kHss2;
        c3.jhss3 = kHss3;
        c3.jtss2 = kTss2;
        c3.jtss3 = kTss3;
        c3.jdss2 = kDss2;
        c3.jdss3 = kDss3;
        for (int id = 1; id <= kMdc; ++id) {
            const float dir = (static_cast<float>(id) - 0.5F) * c3.ddir;
            const auto at = [&](int column) {
                return static_cast<std::size_t>(((column - 1) * kMdc) + id - 1);
            };
            spcdir[at(1)] = dir;
            spcdir[at(2)] = std::cos(dir);
            spcdir[at(3)] = std::sin(dir);
            spcdir[at(4)] = spcdir[at(2)] * spcdir[at(2)];
            spcdir[at(5)] = spcdir[at(2)] * spcdir[at(3)];
            spcdir[at(6)] = spcdir[at(3)] * spcdir[at(3)];
        }
        float sigma = c3.pi2 * 0.05F;
        for (float& value : spcsig) {
            value = sigma;
            sigma = sigma * 1.1F;
        }
        m.timecomm.timco = 5000.;
        m.timecomm.dt = 1200.;
        // The input grids, as the computational grid, and their files.
        for (const int igr : kFields) {
            c2.igtype(igr) = 1;
            c2.mxg(igr) = kMxc;
            c2.myg(igr) = kMyc;
            c2.dxg(igr) = 100.F;
            c2.dyg(igr) = 100.F;
            c2.cospg(igr) = 1.F;
            c2.excfld(igr) = -99.F;
            if (igr == 1 || !s.fields) {
                continue;
            }
            c2.ifldyn(igr) = 1;
            c2.ifltim(igr) = 3600.;
            c2.iflbeg(igr) = 3600.;
            c2.iflint(igr) = 3600.;
            c2.iflend(igr) = 18000.;
            c2.iflnds(igr) = unit(igr);
            c2.iflidl(igr) = 1;
            c2.iflfac(igr) = 1.F;
        }
        c2.cosvc = std::cos(0.3F);
        c2.sinvc = std::sin(0.3F);
        c2.coswc = std::cos(-0.2F);
        c2.sinwc = std::sin(-0.2F);
        // The boundary: one stationary SWAN file of two spectra, as BCFILE
        // leaves it, and the boundary points.
        c2.nbspec = kNbspec;
        c2.nbgrpt = s.boundary ? 4 : 0;
        c2.nbfils = s.boundary ? 1 : 0;
        if (s.boundary) {
            model::Bspcdat file;
            file.bfiled(1) = 0;
            file.bfiled(2) = -999999999;
            file.bfiled(3) = -999999999;
            file.bfiled(5) = kBoundaryUnit;
            file.bfiled(7) = (((('S' * 128) + 'W') * 128 + 'N') * 128) + 'S';
            file.bfiled(8) = kNbspec;
            file.bfiled(9) = 1;
            file.bfiled(10) = kMdc;
            file.bfiled(11) = -99;
            file.bfiled(12) = kMsc;
            file.bfiled(16) = 1;
            file.bfiled(17) = 2;
            file.bfiled(18) = 1;
            file.bfiled(19) = 1;
            file.bsploc.allocate({kNbspec});
            file.bsploc(1) = 1;
            file.bsploc(2) = 2;
            file.bspfrq.allocate({kMsc});
            file.bspdir.allocate({kMdc});
            for (int is = 1; is <= kMsc; ++is) {
                file.bspfrq(is) = spcsig[static_cast<std::size_t>(is - 1)];
            }
            for (int id = 1; id <= kMdc; ++id) {
                file.bspdir(id) = spcdir[static_cast<std::size_t>(id - 1)];
            }
            m.m_bndspec.fbndfil.assign(1, file);
            m.m_bndspec.lbfils = true;
        }
    };
    const auto connect = [&](auto&& open) {
        if (s.boundary) {
            open(fortran::OpenSpec{.unit = kBoundaryUnit, .file = "bnd.sp2", .status = "OLD"});
        }
        if (s.fields) {
            for (const int igr : kFields) {
                if (igr != 1) {
                    const std::string file = std::format("field{}.dat", igr);
                    open(fortran::OpenSpec{.unit = unit(igr), .file = file, .status = "OLD"});
                }
            }
        }
    };
    const auto call = [&](auto&& routine, std::vector<float>& compda, std::vector<float>& ac1,
                          std::vector<float>& ac2, std::vector<float>& bspecs,
                          std::map<int, std::vector<float>>& a) {
        routine(bspecs.data(), bgridp.data(), compda.data(), ac1.data(), ac2.data(), spcsig.data(),
                spcdir.data(), xcgrid.data(), ycgrid.data(), kgrpnt.data(), xytst.data(),
                a[1].data(), a[7].data(), a[4].data(), a[2].data(), a[3].data(), a[11].data(),
                a[12].data(), a[13].data(), a[5].data(), a[14].data(), a[15].data(), a[16].data(),
                a[17].data(), a[18].data(), a[6].data());
    };
    c.reference = [&] {
        differential::store(m);
        connect([](const fortran::OpenSpec& spec) {
            const std::string file(spec.file);
            ASSERT_EQ(differential::io::reference_open(spec).iostat, 0) << file;
        });
        call([](auto... args) { snexti_(args...); }, compda_ref, ac1_ref, ac2_ref, bspecs_ref,
             arrays_ref);
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        connect([&io](const fortran::OpenSpec& spec) { ASSERT_EQ(io.open(spec), 0); });
        call([&](auto... args) { snexti(port_after, io, args...); }, compda_port, ac1_port,
             ac2_port, bspecs_port, arrays_port);
    };
    c.differences = [&] {
        std::string report =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const auto add = [&report](const std::string& what, const std::string& mismatches) {
            if (!mismatches.empty()) {
                report += what + ": " + mismatches + "\n";
            }
        };
        add("COMPDA", differential::mismatches<float>(compda_port, compda_ref));
        add("AC1", differential::mismatches<float>(ac1_port, ac1_ref));
        add("AC2", differential::mismatches<float>(ac2_port, ac2_ref));
        add("BSPECS", differential::mismatches<float>(bspecs_port, bspecs_ref));
        for (const int igr : kFields) {
            add(std::format("field {}", igr),
                differential::mismatches<float>(arrays_port[igr], arrays_ref[igr]));
        }
        return report;
    };
    return differential::sides::compare(label, c);
}

TEST(Snexti, Boundary) {
    Step s;
    EXPECT_EQ(compare("master", s), "");
    s.itest = 80;
    EXPECT_EQ(compare("test-output", s), "");
    s.itest = 0;
    s.inode = 2;
    EXPECT_EQ(compare("other-node", s), "");
    s.inode = 1;
    s.nstatc = 1;
    s.itermx = 3;
    EXPECT_EQ(compare("iterating", s), "");
    s.nptst = 0;
    s.itermx = 1;
    EXPECT_EQ(compare("stationary-once", s), "");
}

TEST(Snexti, Fields) {
    Step s;
    s.fields = true;
    s.boundary = false;
    EXPECT_EQ(compare("all", s), "");
    s.lsetup = 1;
    s.nptst = 0;
    EXPECT_EQ(compare("setup", s), "");
    s.boundary = true;
    s.nptst = 2;
    EXPECT_EQ(compare("with-boundary", s), "");
}

TEST(Snexti, Stopped) {
    Step s;
    s.fields = true;
    s.leverr = 4;
    EXPECT_EQ(compare("after-rbfile", s), "");
    s.boundary = false;
    EXPECT_EQ(compare("after-broadcast", s), "");
}

}  // namespace
}  // namespace barracuda::swan
