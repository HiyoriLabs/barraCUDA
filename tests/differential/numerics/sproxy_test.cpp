// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROXY against the reference: stencils with dummy points (KCGRD 1), with
// and without the diffraction reduction, which needs IDIFFR 1 and a nonzero
// PDIFFR(3), and with and without a current; and the velocities a device
// makes where they're read.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/sproxy.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void sproxy_(float* cax, float* cay, const float* cgo, const float* ecos,
                        const float* esin, const float* ux2, const float* uy2, const int* swpdir);

namespace barracuda::swan {
namespace {

TEST(Sproxy, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.icmax = 5;
    c3.mcgrd = 30;
    fortran::Io io;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto icmax = static_cast<std::size_t>(c3.icmax);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> ecos(mdc), esin(mdc);
    const float ddir = 6.2831855F / static_cast<float>(c3.mdc);
    for (std::size_t id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * ddir;
        ecos[id] = math::cos(theta);
        esin[id] = math::sin(theta);
    }
    std::vector<float> ux2(mcgrd), uy2(mcgrd);
    m.m_diffr.difparam.allocate({c3.mcgrd});
    for (std::size_t i = 0; i < mcgrd; ++i) {
        ux2[i] = -2.F + 4.F * unit(rng);
        uy2[i] = -2.F + 4.F * unit(rng);
        m.m_diffr.difparam(static_cast<int>(i) + 1) = 0.3F + 1.2F * unit(rng);
    }
    std::vector<float> cgo(msc * icmax);
    for (float& c : cgo) {
        c = 0.5F + 20.F * unit(rng);
    }

    const std::size_t size = mdc * msc * icmax;
    for (const int idiffr : {0, 1}) {
        for (const float pdiffr3 : {0.F, 1.F}) {
            for (const int icur : {0, 1}) {
                c3.idiffr = idiffr;
                c3.pdiffr(3) = pdiffr3;
                c3.icur = icur;
                for (int stencil = 0; stencil < 10; ++stencil) {
                    for (int ic = 1; ic <= c3.icmax; ++ic) {
                        c3.kcgrd(ic) = point(rng);
                    }
                    c3.kcgrd(stencil % c3.icmax + 1) = 1;
                    differential::store(m);
                    const int swpdir = stencil % 4 + 1;
                    std::vector<float> cax(size, 7.F), cay(size, 7.F);
                    std::vector<float> cax_ref = cax, cay_ref = cay;
                    sproxy(m, io, cax.data(), cay.data(), cgo.data(), ecos.data(), esin.data(),
                           ux2.data(), uy2.data(), swpdir);
                    sproxy_(cax_ref.data(), cay_ref.data(), cgo.data(), ecos.data(), esin.data(),
                            ux2.data(), uy2.data(), &swpdir);
                    EXPECT_EQ(differential::mismatches<float>(cax, cax_ref), "") << "CAX";
                    EXPECT_EQ(differential::mismatches<float>(cay, cay_ref), "") << "CAY";
                    model::Modules after{};
                    differential::load(after);
                    EXPECT_TRUE(differential::differences(m, after).empty());
                }
            }
        }
    }
}

// The velocities a device makes at the points of the stencil
// (StencilVelocities) against the reference's planes, with and without the
// diffraction reduction and a current: at dummy points, and where a group
// velocity of zero, as at a dry point, makes negative zeros without a
// current.
TEST(Sproxy, StencilVelocitiesMatchReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mdc = 36;
    c3.msc = 12;
    c3.icmax = 7;
    c3.mcgrd = 30;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    const auto mdc = static_cast<std::size_t>(c3.mdc);
    const auto msc = static_cast<std::size_t>(c3.msc);
    const auto icmax = static_cast<std::size_t>(c3.icmax);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::vector<float> ecos(mdc), esin(mdc);
    const float ddir = 6.2831855F / static_cast<float>(c3.mdc);
    for (std::size_t id = 0; id < mdc; ++id) {
        const float theta = (static_cast<float>(id) + 0.5F) * ddir;
        ecos[id] = math::cos(theta);
        esin[id] = math::sin(theta);
    }
    std::vector<float> ux2(mcgrd), uy2(mcgrd);
    m.m_diffr.difparam.allocate({c3.mcgrd});
    for (std::size_t i = 0; i < mcgrd; ++i) {
        ux2[i] = -2.F + 4.F * unit(rng);
        uy2[i] = -2.F + 4.F * unit(rng);
        m.m_diffr.difparam(static_cast<int>(i) + 1) = 0.3F + 1.2F * unit(rng);
    }
    std::vector<float> cgo(msc * icmax);
    for (float& c : cgo) {
        c = 0.5F + 20.F * unit(rng);
    }
    std::fill_n(cgo.begin() + static_cast<std::ptrdiff_t>(2 * msc), msc, 0.F);

    const std::size_t plane = mdc * msc;
    const std::size_t size = plane * icmax;
    const float* difparam = m.m_diffr.difparam.data();
    for (const auto [idiffr, pdiffr3, icur] :
         {std::array{0, 0, 0}, std::array{0, 0, 1}, std::array{1, 0, 1}, std::array{1, 1, 0},
          std::array{1, 1, 1}}) {
        c3.idiffr = idiffr;
        c3.pdiffr(3) = static_cast<float>(pdiffr3);
        c3.icur = icur;
        for (int stencil = 0; stencil < 10; ++stencil) {
            for (int ic = 1; ic <= c3.icmax; ++ic) {
                c3.kcgrd(ic) = point(rng);
            }
            c3.kcgrd(stencil % c3.icmax + 1) = 1;
            differential::store(m);
            const int swpdir = stencil % 4 + 1;
            std::vector<float> cax_ref(size, 7.F), cay_ref(size, 7.F);
            sproxy_(cax_ref.data(), cay_ref.data(), cgo.data(), ecos.data(), esin.data(),
                    ux2.data(), uy2.data(), &swpdir);

            const StencilVelocities cax(c3, cax_ref.data(), cgo.data(), ecos.data(), difparam,
                                        ux2.data());
            const StencilVelocities cay(c3, cay_ref.data(), cgo.data(), esin.data(), difparam,
                                        uy2.data());
            std::vector<float> cax_made(size), cay_made(size);
            for (int ic = 1; ic <= c3.icmax; ++ic) {
                for (int is = 1; is <= c3.msc; ++is) {
                    for (int id = 1; id <= c3.mdc; ++id) {
                        const std::size_t at = static_cast<std::size_t>(id - 1) +
                                               static_cast<std::size_t>(is - 1) * mdc +
                                               static_cast<std::size_t>(ic - 1) * plane;
                        cax_made[at] = cax(id, is, ic);
                        cay_made[at] = cay(id, is, ic);
                    }
                }
            }
            EXPECT_EQ(differential::mismatches<float>(cax_made, cax_ref), "")
                << "CAX, IDIFFR " << idiffr << ", PDIFFR(3) " << pdiffr3 << ", ICUR " << icur;
            EXPECT_EQ(differential::mismatches<float>(cay_made, cay_ref), "")
                << "CAY, IDIFFR " << idiffr << ", PDIFFR(3) " << pdiffr3 << ", ICUR " << icur;
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
