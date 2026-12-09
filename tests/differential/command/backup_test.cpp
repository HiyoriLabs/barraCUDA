// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// BACKUP against the reference, as SWREAD calls it for HOTFILE: unformatted
// and FREE files of regular grids, with points at the exception value and
// inactive points, and of unstructured grids, in stationary, nonstationary
// and parallel runs, in Cartesian and spherical coordinates; runs that have
// to stop once the file is open; a file that cannot be opened; and trace
// output.

#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/backup.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/nwline.hpp"
#include "session.hpp"

extern "C" void backup_(float* ac2, float* spcsig, float* spcdir, int* kgrpnt, float* xcgrid,
                        float* ycgrid);

extern "C" void nwline_();

extern "C" void inkeyw_(const char* kont, const char* csta, std::size_t kont_len,
                        std::size_t csta_len);

extern "C" int keywis_(const char* string, std::size_t string_len);

namespace barracuda::swan {
namespace {

using differential::command::Session;

constexpr int kMxc = 3;
constexpr int kMyc = 2;
constexpr int kMsc = 4;
constexpr int kMdc = 5;
constexpr int kVerts = 4;
// Room for every grid point and the inactive one.
constexpr int kMcgrd = kMxc * kMyc + 1;
constexpr float kException = -99.F;

// The arrays BACKUP takes: a regular grid of 3 by 2 points, of which (2,1)
// is inactive and (3,2) lies at the exception value, or of which none is
// active; spectra with noise; frequencies on SWAN's logarithmic grid.
struct Arrays {
    std::vector<float> ac2 = std::vector<float>(static_cast<std::size_t>(kMdc) * kMsc * kMcgrd);
    std::vector<float> spcsig = std::vector<float>(kMsc);
    std::vector<float> spcdir = std::vector<float>(static_cast<std::size_t>(kMdc) * 6);
    std::vector<int> kgrpnt = std::vector<int>(static_cast<std::size_t>(kMxc) * kMyc, 1);
    std::vector<float> xcgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);
    std::vector<float> ycgrid = std::vector<float>(static_cast<std::size_t>(kMxc) * kMyc);

    explicit Arrays(bool active) {
        // NOLINTNEXTLINE(cert-msc32-c,cert-msc51-cpp): the same samples every run
        std::mt19937 random(4151);
        std::uniform_real_distribution<float> noise(0.5F, 1.5F);
        for (std::size_t i = 0; i < ac2.size(); ++i) {
            ac2[i] = 1.E-3F * noise(random) / static_cast<float>(i % kMsc + 1);
        }
        float sigma = 0.31415927F;
        for (float& value : spcsig) {
            value = sigma;
            sigma *= 1.1F;
        }
        for (int id = 0; id < kMdc; ++id) {
            spcdir[static_cast<std::size_t>(id)] = 1.2566371F * static_cast<float>(id) + 0.3F;
        }
        int index = 2;
        for (int iy = 1; iy <= kMyc; ++iy) {
            for (int ix = 1; ix <= kMxc; ++ix) {
                const auto k = static_cast<std::size_t>((iy - 1) * kMxc + ix - 1);
                if (active && !(ix == 2 && iy == 1)) {
                    kgrpnt[k] = index++;
                }
                // Fractions finer than a float's spacing at XOFFS, where the
                // FREE file adds in double precision.
                xcgrid[k] = 125.5F * static_cast<float>(ix) + 0.3F * static_cast<float>(iy);
                ycgrid[k] = -60.125F * static_cast<float>(iy) + 3.F * static_cast<float>(ix);
            }
        }
        xcgrid.back() = kException;
        ycgrid.back() = kException;
    }
};

// The model of a regular grid; SWINIT's exception values for the
// coordinates become kException.
void regular(model::Modules& m) {
    m.swcomm2.optg = 1;
    m.swcomm3.mxc = kMxc;
    m.swcomm3.myc = kMyc;
    m.swcomm3.mcgrd = kMcgrd;
    m.swcomm3.msc = kMsc;
    m.swcomm3.mdc = kMdc;
    m.swcomm2.xoffs = 401000.5F;
    m.swcomm2.yoffs = -20.25F;
    m.swcomm2.excfld(8) = kException;
    m.swcomm2.excfld(9) = kException;
}

void nonstationary(model::Modules& m) {
    regular(m);
    m.swcomm3.nstatm = 1;
    m.ocpcomm4.itmopt = 3;
    m.swcomm1.chtime = "12/31/25.23:59:59";
}

// An unstructured grid of kVerts vertices, whose spectra are AC2's first.
void unstructured(model::Modules& m) {
    regular(m);
    m.swcomm2.optg = 5;
    auto& g = m.swangriddata;
    g.nverts = kVerts;
    g.xcugrd.allocate({kVerts});
    g.ycugrd.allocate({kVerts});
    for (int k = 1; k <= kVerts; ++k) {
        g.xcugrd(k) = 12.5F * static_cast<float>(k);
        g.ycugrd(k) = -7.75F * static_cast<float>(k);
    }
}

class Backup : public differential::command::SessionTest {
protected:
    // Reads the command, the first line of the input, and BACKUP once
    // KEYWIS has taken its keyword, as SWREAD calls it.
    void expect_writes(std::string input, std::string_view what,
                       std::function<void(model::Modules&)> setup = regular, bool active = true) {
        Session session;
        session.input = std::move(input);
        session.setup = std::move(setup);
        session.swan = [active](differential::command::Outputs&) {
            Arrays a(active);
            nwline_();
            inkeyw_("REQ", " ", 3, 1);
            (void)keywis_("HOTF", 4);
            backup_(a.ac2.data(), a.spcsig.data(), a.spcdir.data(), a.kgrpnt.data(),
                    a.xcgrid.data(), a.ycgrid.data());
        };
        session.port = [active](model::Modules& m, fortran::Io& io,
                                differential::command::Outputs&) {
            Arrays a(active);
            nwline(m, io);
            inkeyw(m, io, "REQ", " ");
            (void)keywis(m, io, "HOTF");
            backup(m, io, a.ac2.data(), a.spcsig.data(), a.spcdir.data(), a.kgrpnt.data(),
                   a.xcgrid.data(), a.ycgrid.data());
        };
        expect_same(session, what);
    }
};

TEST_F(Backup, Unformatted) {
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "a stationary run");
    expect_writes("HOTF 'hot' UNF\n", "abbreviated");
    expect_writes("HOTFILE 'hot.bin' BIN\n", "BIN");
    expect_writes("hotfile 'lower' unformatted\n", "in lower case");
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "a nonstationary run", nonstationary);
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "an unstructured grid", unstructured);
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "a grid without active points", regular,
                  false);
    expect_writes("HOTFILE 'hot' UNFORMATTED\n", "a parallel run", [](model::Modules& m) {
        regular(m);
        m.m_parall.parll = true;
        m.m_parall.inode = 12;
    });
}

TEST_F(Backup, Free) {
    expect_writes("HOTFILE 'hot.dat'\n", "FREE by default");
    expect_writes("HOTFILE 'hot.dat' FREE\n", "FREE");
    expect_writes("HOTFILE 'hot.dat' FREE\n", "a nonstationary run", nonstationary);
    expect_writes("HOTFILE 'hot.dat' FREE\n", "an unstructured grid", unstructured);
    expect_writes("HOTFILE 'hot.dat' FREE\n", "a grid without active points", regular, false);
    expect_writes("HOTFILE 'hot.dat' FREE\n", "a nonstationary run without active points",
                  nonstationary, false);
    expect_writes("HOTFILE 'hot.dat' FREE\n", "spherical coordinates", [](model::Modules& m) {
        regular(m);
        m.swcomm4.kspher = 1;
    });
    expect_writes(
        "HOTFILE 'hot.dat' FREE\n", "an unstructured grid without vertices",
        [](model::Modules& m) {
            unstructured(m);
            m.swangriddata.nverts = 0;
        },
        false);
}

TEST_F(Backup, Stops) {
    const auto stopping = [](model::Modules& m) {
        regular(m);
        m.ocpcomm4.leverr = 4;
    };
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "UNFORMATTED in a run that has to stop",
                  stopping);
    expect_writes("HOTFILE 'hot.dat' FREE\n", "FREE in a run that has to stop", stopping);
    expect_writes("HOTFILE 'nodir/hot.dat' UNFORMATTED\n", "a file that cannot be opened");
    expect_writes("HOTFILE\n", "no file name", regular, false);
}

TEST_F(Backup, Trace) {
    expect_writes("HOTFILE 'hot.dat' UNFORMATTED\n", "with trace and test output",
                  [](model::Modules& m) {
                      regular(m);
                      m.ocpcomm4.itrace = 3;
                      m.ocpcomm4.ltrace = true;
                      m.ocpcomm4.itest = 30;
                  });
}

}  // namespace
}  // namespace barracuda::swan
