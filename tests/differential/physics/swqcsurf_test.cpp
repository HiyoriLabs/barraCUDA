// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWQCSURF against the reference: the QC surf breaking at a point from the
// bulk dissipation DISBK0 of the previous iteration around it, on a regular
// grid with dry points, rotated or not, and on a curvilinear grid, at points
// in the middle, near the edges and in a corner, so that the points offset by
// half the lags fall inside and outside the grid; lag grids of 9 to 27 points
// a side, for the full circle and for sectors, with action densities that put
// part of the Wigner distribution outside the spectral grid; dissipation that
// is negative, partly zero, positive so that its variance is corrected, or of
// both signs and nearly zero at the point so that rounding makes its integral
// inconsistent or positive; and the test output of ITEST 51. Also at a dry
// point, and with wave numbers on the last point of the lag grids.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/curvilinear_grids.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swqcsurf.hpp"
#include "service/cfft2.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 54;
constexpr int kMicmax = model::Swcomm3::micmax;

// A gently curved computational grid of 12 by 10 points about 4 by 5 m apart,
// all wet, as the global grid of a serial run.
void curvilinear_grid(model::Modules& m) {
    const differential::CurvilinearGrid g = differential::make_grid(12, 10, [](int ix, int iy) {
        const double u = ix - 1;
        const double v = iy - 1;
        return std::pair{100. + (4. * u) + (0.6 * v) + (0.05 * u * v),
                         200. + (5. * v) + (0.3 * u) + (0.4 * std::sin(0.5 * u))};
    });
    auto& c3 = m.swcomm3;
    auto& par = m.m_parall;
    m.swcomm2.optg = 3;
    differential::set_grid(m, g);
    par.mxcgl = g.mxc;
    par.mycgl = g.myc;
    par.ngrbgl = g.ngrbnd;
    par.kgrpgl.allocate({g.mxc, g.myc});
    par.xgrdgl.allocate({g.mxc, g.myc});
    par.ygrdgl.allocate({g.mxc, g.myc});
    m.m_genarr.xcgrid.allocate({g.mxc, g.myc});
    m.m_genarr.ycgrid.allocate({g.mxc, g.myc});
    int mcgrd = 1;
    for (int iy = 1; iy <= g.myc; ++iy) {
        for (int ix = 1; ix <= g.mxc; ++ix) {
            par.kgrpgl(ix, iy) = g.kgrpnt[g.at(ix, iy)];
            par.xgrdgl(ix, iy) = g.x(ix, iy);
            par.ygrdgl(ix, iy) = g.y(ix, iy);
            m.m_genarr.xcgrid(ix, iy) = g.x(ix, iy);
            m.m_genarr.ycgrid(ix, iy) = g.y(ix, iy);
            mcgrd = std::max(mcgrd, g.kgrpnt[g.at(ix, iy)]);
        }
    }
    par.kgrbgl.allocate({static_cast<int>(g.kgrbnd.size())});
    for (std::size_t i = 0; i < g.kgrbnd.size(); ++i) {
        par.kgrbgl(static_cast<int>(i) + 1) = g.kgrbnd[i];
    }
    c3.mcgrd = mcgrd;
    par.mcgrdgl = mcgrd;
    c3.xcgmin = par.xclmin;
    c3.xcgmax = par.xclmax;
    c3.ycgmin = par.yclmin;
    c3.ycgmax = par.yclmax;
    // The local grid of a serial run is the global one; SWQCSURF swaps them
    // around CVMESH, so give the local values others to see them restored.
    c3.ngrbnd = g.ngrbnd + 3;
    par.xclmin = par.xclmin - 1.F;
    par.mxf = 1;
    par.myf = 1;
}

TEST(Swqcsurf, MatchesReference) {
    std::mt19937 rng(4178);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    differential::PrintUnit print(kPrintUnit, "swqcsurf_test", "print");
    fortran::Io& io = print.io();
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> lags(4, 13);
    int corrected = 0;
    int inconsistent = 0;
    int dissipated = 0;
    for (int sample = 0; sample < 28; ++sample) {
        model::Modules m{};
        auto& c3 = m.swcomm3;
        auto& par = m.m_parall;
        const int kind = sample % 4;
        const bool exact = sample == 27;
        const test::SpectralGrid grid = exact ? test::sector_grid(m, 18, 14, 0.F, 90.F, 0.05F, 0.5F)
                                        : kind == 1
                                            ? test::sector_grid(m, 24, 14, -60.F, 60.F, 0.05F, 0.5F)
                                            : test::spectral_grid(m, 24, 14, 0.05F, 0.5F);
        c3.depmin = 0.05F;
        m.ocpcomm4.prtest = kPrintUnit;
        m.ocpcomm4.itest = sample % 3 == 0 ? 0 : 51;
        par.mxf = 1;
        par.myf = 1;

        // The point: in the middle, near an edge or in a corner.
        const int mxc = kind == 3 ? 12 : 10;
        const int myc = kind == 3 ? 10 : 8;
        const int ix = std::vector<int>{mxc / 2, 2, mxc,
                                        1}[static_cast<std::size_t>((sample + (sample / 4)) % 4)];
        const int iy = std::vector<int>{myc / 2, myc - 1, myc / 2,
                                        1}[static_cast<std::size_t>((sample / 4) % 4)];
        if (kind == 3) {
            curvilinear_grid(m);
        } else {
            std::vector<int> mask(static_cast<std::size_t>(mxc * myc), 2);
            for (int& k : mask) {
                k = unit(rng) < 0.1F ? 1 : 2;
            }
            mask[static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1)] = 2;
            test::regular_grid(m, mxc, myc, 4.F, 5.F, 100.F, 200.F,
                               kind == 2 ? 0.4F * (unit(rng) - 0.5F) : 0.F, mask);
        }
        c3.ixcgrd(1) = ix;
        c3.iycgrd(1) = iy;
        c3.kcgrd(1) = par.kgrpgl(ix, iy);
        const int mcgrd = c3.mcgrd;

        // The bulk dissipation: negative, partly zero, positive, or of both
        // signs and nearly zero at the point, so that its variance comes out
        // positive or inconsistent through cancellation.
        auto& q = m.swanqcm;
        q.disbk0.allocate({par.mcgrdgl});
        const int sign = sample % 7;
        for (int i = 2; i <= par.mcgrdgl; ++i) {
            const float d = unit(rng);
            if (sign == 3) {
                q.disbk0(i) = 0.5F * d;
            } else if (sign == 5 && d < 0.3F) {
                q.disbk0(i) = 0.F;
            } else if (sign == 6) {
                q.disbk0(i) = (2.F * d) - 1.F;
            } else {
                q.disbk0(i) = -d;
            }
        }
        if (sign == 6) {
            q.disbk0(c3.kcgrd(1)) = -1.E-8F;
        }

        const bool dry = sample % 9 == 8;
        const float dp = dry ? 0.02F : 0.5F + 3.F * unit(rng);
        std::vector<float> depths(kMicmax);
        for (float& d : depths) {
            d = 0.5F + 3.F * unit(rng);
        }
        depths[0] = dry ? 1.F : dp;
        test::Dispersion waves = test::dispersion(m, io, grid, depths);
        std::vector<float> dep2 = test::uniform(rng, static_cast<std::size_t>(mcgrd), 0.5F, 4.F);
        dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)] = dp;

        // The lag grids, with wave numbers up to part of or beyond those of
        // the spectral grid.
        const float kmax = waves.kwave[static_cast<std::size_t>(grid.msc - 1)];
        int nx = lags(rng);
        int ny = lags(rng);
        float dkx = kmax * (0.6F + 0.6F * unit(rng)) / static_cast<float>(nx);
        float dky = kmax * (0.6F + 0.6F * unit(rng)) / static_cast<float>(ny);
        if (exact) {
            // Wave numbers in directions 0 and 90 degrees on the last points
            // of the lag grids.
            nx = 6;
            ny = 5;
            dkx = 0.0625F;
            dky = 0.078125F;
            waves.kwave[4] = static_cast<float>(nx) * dkx;
            waves.kwave[7] = static_cast<float>(ny) * dky;
        }
        test::lag_grids(m, nx, ny, dkx, dky);
        const int mxd = q.mxd;
        const int myd = q.myd;

        const auto mdc = static_cast<std::size_t>(grid.mdc);
        const auto msc = static_cast<std::size_t>(grid.msc);
        std::vector<float> ac2 =
            test::uniform(rng, mdc * msc * static_cast<std::size_t>(mcgrd), 0.F, 1.E-3F);
        const std::vector<float> spectrum =
            test::jonswap(m, grid, 0.3F + unit(rng), 0.1F + 0.15F * unit(rng),
                          0.5F * (unit(rng) - 0.5F), 2.F + 6.F * unit(rng), rng);
        std::copy(spectrum.begin(), spectrum.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(
                                    mdc * msc * static_cast<std::size_t>(c3.kcgrd(1) - 1)));

        const auto lag = static_cast<std::size_t>(mxd) * static_cast<std::size_t>(myd);
        std::vector<std::complex<double>> cfd = test::random_complex(rng, lag);
        std::vector<double> wfd = test::random_doubles(rng, static_cast<std::size_t>(q.lenwfd));
        std::vector<double> wsavd(static_cast<std::size_t>(q.lensvd));
        int ier = 0;
        cfft2i(io, myd, mxd, wsavd.data(), q.lensvd, ier);
        ASSERT_EQ(ier, 0);
        std::vector<float> memqcb =
            test::uniform(rng, mdc * msc * static_cast<std::size_t>(mcgrd), -1.F, 1.F);
        std::vector<std::complex<double>> cfd_ref = cfd;
        std::vector<double> wfd_ref = wfd;
        std::vector<double> wsavd_ref = wsavd;
        std::vector<float> memqcb_ref = memqcb;

        differential::store(m);
        swqcsurf(m, io, memqcb.data(), ac2.data(), dep2.data(), cfd.data(), wfd.data(),
                 wsavd.data(), waves.kwave.data(), waves.cgo.data(), grid.spcdir.data(),
                 grid.spcsig.data());
        __swanqcm_MOD_swqcsurf(memqcb_ref.data(), ac2.data(), dep2.data(), cfd_ref.data(),
                               wfd_ref.data(), wsavd_ref.data(), waves.kwave.data(),
                               waves.cgo.data(), grid.spcdir.data(), grid.spcsig.data());

        const auto where = testing::Message()
                           << "sample " << sample << ", point (" << ix << "," << iy << "), MXD "
                           << mxd << ", MYD " << myd << ", OPTG " << m.swcomm2.optg;
        EXPECT_EQ(differential::mismatches<float>(memqcb, memqcb_ref), "") << where;
        EXPECT_EQ(differential::mismatches<double>(test::parts(cfd), test::parts(cfd_ref)), "")
            << where;
        EXPECT_EQ(differential::mismatches<double>(wfd, wfd_ref), "") << where;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << where;
        corrected += port_text.find("iterations") != std::string::npos ? 1 : 0;
        inconsistent += port_text.find("not consistent") != std::string::npos ? 1 : 0;
        for (const float v : memqcb_ref) {
            if (v < 0.F) {
                ++dissipated;
                break;
            }
        }

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
    }
    EXPECT_GT(corrected, 0);
    EXPECT_GT(inconsistent, 0);
    EXPECT_GT(dissipated, 10);
}

}  // namespace
}  // namespace barracuda::swan
