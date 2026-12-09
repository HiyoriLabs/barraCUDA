// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SORDUP against the reference, in Cartesian and spherical coordinates, with
// the propagation mainly from point 3 (YMU(1) > XMU(1)), mainly from point 2,
// or tied, over direction ranges that may wrap around the circle or be
// empty. The matrices start from zero or from earlier terms. The scheme is
// for stationary runs only (NSTATC 0).

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "numerics/sordup.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void sordup_(const int* isstop, const int* idcmin, const int* idcmax, const float* cax,
                        const float* cay, const float* ac2, float* imatra, float* imatda,
                        const float* rdx, const float* rdy, float* trac0, float* trac1);

namespace barracuda::swan {
namespace {

struct Matrices {
    std::vector<float> imatra, imatda, trac0, trac1;
};

TEST(Sordup, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.mcgrd = 10;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto uniform = [&](float lo, float hi) { return lo + (hi - lo) * unit(rng); };
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const int mdc = c3.mdc;
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto bins = static_cast<std::size_t>(mdc) * msc;
    std::vector<float> cax(bins * micmax), cay(bins * micmax);
    for (std::size_t i = 0; i < cax.size(); ++i) {
        cax[i] = uniform(-15.F, 15.F);
        cay[i] = uniform(-15.F, 15.F);
    }
    std::vector<float> ac2(bins * static_cast<std::size_t>(c3.mcgrd));
    for (float& ac : ac2) {
        ac = unit(rng);
    }
    std::vector<float> rdx(micmax), rdy(micmax);
    std::vector<int> idcmin(msc), idcmax(msc);

    std::size_t xnum = 0;
    std::size_t tied = 0;
    std::size_t visited = 0;
    for (const int kspher : {0, 1}) {
        m.swcomm4.kspher = kspher;
        for (int sample = 0; sample < 12; ++sample) {
            for (const int ic : {1, 2, 3, 6, 7}) {
                c3.kcgrd(ic) = point(rng);
            }
            for (int ic = 1; ic <= micmax; ++ic) {
                c3.coslat(ic) = uniform(0.2F, 1.F);
            }
            for (std::size_t ic = 0; ic < micmax; ++ic) {
                rdx[ic] = uniform(-0.02F, 0.02F);
                rdy[ic] = uniform(-0.02F, 0.02F);
            }
            // XMU and YMU tie when point 2 and point 3 are the same.
            if (sample % 3 == 2) {
                rdx[1] = rdx[0];
                rdy[1] = rdy[0];
            }
            for (std::size_t is = 0; is < msc; ++is) {
                idcmin[is] = static_cast<int>(rng() % static_cast<unsigned>(2 * mdc)) - (mdc / 2);
                idcmax[is] =
                    idcmin[is] - 1 + static_cast<int>(rng() % static_cast<unsigned>(mdc + 1));
            }
            const int isstop = static_cast<int>(rng() % (msc + 1));
            for (std::size_t is = 0; is < static_cast<std::size_t>(isstop); ++is) {
                for (int iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
                    const auto id = static_cast<std::size_t>((iddum - 1 + mdc) % mdc);
                    const std::size_t i = id + (is * static_cast<std::size_t>(mdc));
                    const float xmu1 = (rdx[0] * cax[i]) + (rdy[0] * cay[i]);
                    const float ymu1 = (rdx[1] * cax[i]) + (rdy[1] * cay[i]);
                    xnum += ymu1 > xmu1 ? 1U : 0U;
                    tied += ymu1 == xmu1 ? 1U : 0U;
                    ++visited;
                }
            }
            // As ACTION leaves them, or with earlier terms.
            const auto draw = [&](std::size_t size) {
                std::vector<float> a(size, 0.F);
                if (sample % 2 == 1) {
                    for (float& x : a) {
                        x = uniform(-1.F, 1.F);
                    }
                }
                return a;
            };
            const auto trac_size = bins * static_cast<std::size_t>(mtrnp);
            Matrices port{draw(bins), draw(bins), draw(trac_size), draw(trac_size)};
            Matrices ref = port;

            differential::store(m);
            sordup(m, io, isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(), ac2.data(),
                   port.imatra.data(), port.imatda.data(), rdx.data(), rdy.data(),
                   port.trac0.data(), port.trac1.data());
            sordup_(&isstop, idcmin.data(), idcmax.data(), cax.data(), cay.data(), ac2.data(),
                    ref.imatra.data(), ref.imatda.data(), rdx.data(), rdy.data(), ref.trac0.data(),
                    ref.trac1.data());
            const auto label = ::testing::Message() << "KSPHER " << kspher << ", sample " << sample;
            EXPECT_EQ(differential::mismatches<float>(port.imatra, ref.imatra), "")
                << "IMATRA, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.imatda, ref.imatda), "")
                << "IMATDA, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.trac0, ref.trac0), "")
                << "TRAC0, " << label;
            EXPECT_EQ(differential::mismatches<float>(port.trac1, ref.trac1), "")
                << "TRAC1, " << label;
            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty()) << label;
        }
    }
    // Both ways round, and tied.
    EXPECT_GT(xnum, 0U);
    EXPECT_LT(xnum + tied, visited);
    EXPECT_GT(tied, 0U);
}

}  // namespace
}  // namespace barracuda::swan
