// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// tukeywin, SWQCDFT and SWQCUFT against the reference.
// - tukeywin: random fields of 1 to 33 points a side.
// - SWQCDFT: the transforms of the modulations of relative frequency and
//   group velocity by the input depth around a point, on regular input grids
//   of a slope with random bumps, from the coherent region's points inside
//   and outside the grid, with exception values, with and without a varying
//   water level, at a dry point, in deep water, where all frequencies but
//   the lowest are skipped, and over a flat bottom, where all are; for
//   coherent regions of 4 to 16 points.
// - SWQCUFT: the transforms of the modulations of the current around a
//   point, with exception-free current fields that are zero in places, rotated
//   to computational directions, and limited by the Froude number PNUMS(18)
//   or not, at a dry point too.

#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swqcdft.hpp"
#include "physics/swqcuft.hpp"
#include "physics/tukeywin.hpp"
#include "service/cfft2.hpp"
#include "service/fftpack_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

namespace barracuda::swan {
namespace {

TEST(Tukeywin, MatchesReference) {
    std::mt19937 rng(4175);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    model::Modules m{};
    m.swcomm3.pi = 4.F * math::atan(1.F);
    differential::store(m);
    fortran::Io io;
    for (const int n : {1, 2, 3, 4, 5, 8, 10, 16, 17, 33}) {
        const auto size = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
        std::vector<double> a = test::random_doubles(rng, size);
        std::vector<double> a_ref = a;
        tukeywin(m, io, a.data(), n);
        __swanqcm_MOD_tukeywin(a_ref.data(), &n);
        EXPECT_EQ(differential::mismatches<double>(a, a_ref), "") << "n " << n;
    }
    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

// The computational grid point (4, 3) of a 6 by 5 grid at 50 m steps from
// (1000, -300), as the point KCGRD(1) of the stencil.
void computational_point(model::Modules& m) {
    test::regular_grid(m, 6, 5, 50.F, 50.F, 1000.F, -300.F, 0.F);
    auto& c3 = m.swcomm3;
    c3.ixcgrd(1) = 4;
    c3.iycgrd(1) = 3;
    c3.kcgrd(1) = m.m_parall.kgrpgl(4, 3);
}

// Wave numbers and group velocities at a depth, a column of KWAVE(MSC,ICMAX)
// and CGO.
test::Dispersion waves_at(model::Modules& m, const test::SpectralGrid& grid, float depth) {
    fortran::Io io;
    const std::vector<float> depths(1, depth);
    return test::dispersion(m, io, grid, depths);
}

// The FFT work arrays of a coherent region of ncoz points, with WSAVE set up
// by CFFT2I and the others random.
struct Fft {
    std::vector<std::complex<double>> cft;
    std::vector<double> rft;
    std::vector<double> sft;
    std::vector<double> wft;
    std::vector<double> wsave;
};

Fft fft_arrays(const model::Modules& m, std::mt19937& rng) {
    const auto& q = m.swanqcm;
    const auto region = static_cast<std::size_t>(q.ncoz) * static_cast<std::size_t>(q.ncoz);
    Fft f{test::random_complex(rng, region), test::random_doubles(rng, region),
          test::random_doubles(rng, region),
          test::random_doubles(rng, static_cast<std::size_t>(q.lenwft)),
          std::vector<double>(static_cast<std::size_t>(q.lensav))};
    fortran::Io io;
    int ier = 0;
    cfft2i(io, q.ncoz, q.ncoz, f.wsave.data(), q.lensav, ier);
    EXPECT_EQ(ier, 0);
    return f;
}

void expect_same(const Fft& port, const Fft& reference, const testing::Message& where) {
    EXPECT_EQ(differential::mismatches<double>(test::parts(port.cft), test::parts(reference.cft)),
              "")
        << where;
    EXPECT_EQ(differential::mismatches<double>(port.rft, reference.rft), "") << where;
    EXPECT_EQ(differential::mismatches<double>(port.sft, reference.sft), "") << where;
    EXPECT_EQ(differential::mismatches<double>(port.wft, reference.wft), "") << where;
}

TEST(Swqcdft, MatchesReference) {
    std::mt19937 rng(4176);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int transformed = 0;
    int skipped = 0;
    for (int sample = 0; sample < 30; ++sample) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid = test::spectral_grid(m, 12, 10, 0.05F, 0.4F);
        auto& c3 = m.swcomm3;
        auto& c2 = m.swcomm2;
        auto& g = m.m_genarr;
        c3.depmin = 0.05F;
        c3.wlev = 0.5F * unit(rng);
        g.spcsig.allocate({grid.msc});
        for (int is = 1; is <= grid.msc; ++is) {
            g.spcsig(is) = grid.sigma(is);
        }
        // A slope of 1 to 20 m, deep water, or a flat bottom, with bumps.
        const int kind = sample % 5;
        constexpr int mxg = 12;
        constexpr int myg = 9;
        computational_point(m);
        test::input_grid(m, 1, mxg, myg, 40.F, 900.F, -500.F, 0.3F * (unit(rng) - 0.5F));
        g.depth.allocate({fortran::Index{mxg} * myg});
        for (int jg = 1; jg <= myg; ++jg) {
            for (int ig = 1; ig <= mxg; ++ig) {
                float d = 1.F + 19.F * static_cast<float>(ig - 1) / static_cast<float>(mxg - 1);
                if (kind == 3) {
                    d = 500.F;
                } else if (kind == 4) {
                    d = 6.F;
                } else {
                    d = d * (0.8F + 0.4F * unit(rng));
                }
                g.depth(ig + mxg * (jg - 1)) = d;
            }
        }
        if (kind == 2) {
            g.depth(5 + mxg * 4) = c2.excfld(1);
            g.depth(6 + mxg * 4) = c2.excfld(1);
        }
        c2.varwlv = sample % 2 == 1;
        if (c2.varwlv) {
            test::input_grid(m, 7, 4, 3, 300.F, 800.F, -600.F, 0.F);
            g.wlevl.allocate({12});
            for (int i = 1; i <= 12; ++i) {
                g.wlevl(i) = unit(rng) - 0.5F;
            }
        }
        const int ncoz = std::vector<int>{4, 8, 12, 16}[static_cast<std::size_t>(sample % 4)];
        test::coherent_region(m, ncoz, 300.F + 600.F * unit(rng));

        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        std::vector<float> dep2 = test::uniform(rng, mcgrd, 1.F, 20.F);
        const float depth = sample % 7 == 6 ? 0.01F : (kind == 3 ? 500.F : 8.F);
        dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)] = depth;
        const test::Dispersion waves = waves_at(m, grid, depth > 0.05F ? depth : 1.F);

        const auto region = static_cast<std::size_t>(ncoz) * static_cast<std::size_t>(ncoz);
        const auto size = region * static_cast<std::size_t>(grid.msc);
        std::vector<float> sigft = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> cgft = test::uniform(rng, size, -1.F, 1.F);
        std::vector<float> sigft_ref = sigft;
        std::vector<float> cgft_ref = cgft;
        Fft port = fft_arrays(m, rng);
        Fft reference = port;

        differential::store(m);
        swqcdft(m, io, sigft.data(), cgft.data(), dep2.data(), waves.kwave.data(), waves.cgo.data(),
                port.cft.data(), port.rft.data(), port.sft.data(), port.wft.data(),
                port.wsave.data());
        __swanqcm_MOD_swqcdft(sigft_ref.data(), cgft_ref.data(), dep2.data(), waves.kwave.data(),
                              waves.cgo.data(), reference.cft.data(), reference.rft.data(),
                              reference.sft.data(), reference.wft.data(), reference.wsave.data());

        const auto where = testing::Message() << "sample " << sample << ", kind " << kind
                                              << ", NCOZ " << ncoz << ", depth " << depth;
        EXPECT_EQ(differential::mismatches<float>(sigft, sigft_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(cgft, cgft_ref), "") << where;
        expect_same(port, reference, where);
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;

        for (int is = 0; is < grid.msc; ++is) {
            bool nonzero = false;
            for (std::size_t i = 0; i < region; ++i) {
                nonzero = nonzero || cgft_ref[static_cast<std::size_t>(is) * region + i] != 0.F;
            }
            ++(nonzero ? transformed : skipped);
        }
    }
    EXPECT_GT(transformed, 50);
    EXPECT_GT(skipped, 50);
}

TEST(Swqcuft, MatchesReference) {
    std::mt19937 rng(4177);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int limited = 0;
    for (int sample = 0; sample < 24; ++sample) {
        model::Modules m{};
        fortran::Io io;
        (void)test::spectral_grid(m, 12, 10, 0.05F, 0.4F);
        auto& c3 = m.swcomm3;
        auto& c2 = m.swcomm2;
        auto& g = m.m_genarr;
        c3.depmin = 0.05F;
        c3.pnums(18) = sample % 3 == 0 ? 0.05F : 0.8F;
        const float angle = 0.5F * (unit(rng) - 0.5F);
        c2.cosvc = math::cos(angle);
        c2.sinvc = math::sin(angle);
        // Current fields on grids that the coherent region reaches beyond, so
        // that SVALQI gives zero there, with zero currents in places.
        constexpr int mxg = 10;
        constexpr int myg = 8;
        computational_point(m);
        for (const int igrid : {2, 3}) {
            test::input_grid(m, igrid, mxg, myg, 35.F, 950.F, -420.F, 0.2F * (unit(rng) - 0.5F));
        }
        g.uxb.allocate({fortran::Index{mxg} * myg});
        g.uyb.allocate({fortran::Index{mxg} * myg});
        for (int i = 1; i <= mxg * myg; ++i) {
            const bool still = unit(rng) < 0.15F;
            g.uxb(i) = still ? 0.F : 1.5F * (unit(rng) - 0.3F);
            g.uyb(i) = still ? 0.F : 1.5F * (unit(rng) - 0.5F);
        }
        const int ncoz = std::vector<int>{4, 8, 10, 16}[static_cast<std::size_t>(sample % 4)];
        test::coherent_region(m, ncoz, 400.F + 800.F * unit(rng));

        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        std::vector<float> dep2 = test::uniform(rng, mcgrd, 1.F, 20.F);
        if (sample % 6 == 5) {
            dep2[static_cast<std::size_t>(c3.kcgrd(1) - 1)] = 0.02F;
        }
        const std::vector<float> ux2 = test::uniform(rng, mcgrd, -0.5F, 0.5F);
        const std::vector<float> uy2 = test::uniform(rng, mcgrd, -0.5F, 0.5F);

        const auto region = static_cast<std::size_t>(ncoz) * static_cast<std::size_t>(ncoz);
        std::vector<std::complex<float>> uxft(region, {7.F, -7.F});
        std::vector<std::complex<float>> uyft(region, {-7.F, 7.F});
        std::vector<std::complex<float>> uxft_ref = uxft;
        std::vector<std::complex<float>> uyft_ref = uyft;
        Fft port = fft_arrays(m, rng);
        Fft reference = port;

        differential::store(m);
        swqcuft(m, io, uxft.data(), uyft.data(), dep2.data(), ux2.data(), uy2.data(),
                port.cft.data(), port.rft.data(), port.sft.data(), port.wft.data(),
                port.wsave.data());
        __swanqcm_MOD_swqcuft(uxft_ref.data(), uyft_ref.data(), dep2.data(), ux2.data(), uy2.data(),
                              reference.cft.data(), reference.rft.data(), reference.sft.data(),
                              reference.wft.data(), reference.wsave.data());

        const auto where = testing::Message() << "sample " << sample << ", NCOZ " << ncoz
                                              << ", PNUMS(18) " << c3.pnums(18);
        EXPECT_EQ(differential::mismatches<float>(test::parts(uxft), test::parts(uxft_ref)), "")
            << where;
        EXPECT_EQ(differential::mismatches<float>(test::parts(uyft), test::parts(uyft_ref)), "")
            << where;
        expect_same(port, reference, where);
        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
        limited += c3.pnums(18) < 0.1F ? 1 : 0;
    }
    EXPECT_GT(limited, 0);
}

}  // namespace
}  // namespace barracuda::swan
