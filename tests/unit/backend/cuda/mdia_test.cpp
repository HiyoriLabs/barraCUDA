// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "backend/cuda/mdia.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "physics/fac4ww.hpp"

namespace barracuda::backend::cuda {
namespace {

// A run with multiple DIA on 36 directions and 34 frequencies from 0.04 Hz
// with ratio 1.1, with SWINIT's six lambdas, and the state FAC4WW leaves for
// PQUAD(1) 0.25, as SWCOMP's first call of FAC4WW does.
std::unique_ptr<model::Modules> multiple_dia(fortran::Io& io) {
    auto m = std::make_unique<model::Modules>();
    auto& c3 = m->swcomm3;
    c3.mdc = 36;
    c3.msc = 34;
    c3.grav = 9.81F;
    c3.pi = 3.14159265F;
    c3.ddir = 2.F * c3.pi / 36.F;
    c3.iquad = 4;
    m->m_genarr.spcsig.allocate({c3.msc});
    float sigma = 2.F * c3.pi * 0.04F;
    for (int is = 1; is <= c3.msc; ++is) {
        m->m_genarr.spcsig(is) = sigma;
        sigma = sigma * 1.1F;
    }
    auto& snl4 = m->m_snl4;
    snl4.mdia = 6;
    snl4.lambda.allocate({6});
    int idia = 1;
    for (const float lambda : {0.08F, 0.09F, 0.11F, 0.15F, 0.16F, 0.29F}) {
        snl4.lambda(idia++) = lambda;
    }
    c3.pquad(1) = 0.25F;
    float xis = 0.F;
    float snlc1 = 0.F;
    float dal1 = 0.F;
    float dal2 = 0.F;
    float dal3 = 0.F;
    fortran::Fixed<int, 24> wwint;
    fortran::Fixed<float, 8> wwawg;
    fortran::Fixed<float, 8> wwswg;
    swan::fac4ww(*m, io, xis, snlc1, dal1, dal2, dal3, m->m_genarr.spcsig.data(), wwint.data(),
                 wwawg.data(), wwswg.data());
    return m;
}

bool same_bits(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

bool same_bits(const fortran::Fixed<float, 8>& a, const fortran::Fixed<float, 8>& b) {
    for (int i = 1; i <= 8; ++i) {
        if (!same_bits(a(i), b(i))) {
            return false;
        }
    }
    return true;
}

// The coefficients of each lambda are those that FAC4WW gives SOURCE with
// PQUAD(1) the lambda, from the whole module state: its results and the state
// it leaves, bit for bit.
TEST(MdiaCoefficients, AreFac4wwsForEachLambda) {
    fortran::Io io;
    const auto m = multiple_dia(io);
    const MdiaCoefficients mdia = mdia_coefficients(*m);
    EXPECT_EQ(mdia.refusal, "");
    const std::vector<DiaCoefficients>& sets = mdia.sets;
    ASSERT_EQ(sets.size(), 6U);
    for (int idia = 1; idia <= 6; ++idia) {
        const DiaCoefficients& set = sets.at(static_cast<std::size_t>(idia - 1));
        m->swcomm3.pquad(1) = m->m_snl4.lambda(idia);
        DiaCoefficients expected;
        swan::fac4ww(*m, io, expected.xis, expected.snlc1, expected.dal1, expected.dal2,
                     expected.dal3, m->m_genarr.spcsig.data(), expected.wwint.data(),
                     expected.wwawg.data(), expected.wwswg.data());
        const auto& c3 = m->swcomm3;
        const auto& a = m->m_snl4.af11;
        EXPECT_TRUE(same_bits(set.xis, expected.xis)) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.snlc1, expected.snlc1)) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.dal1, expected.dal1)) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.dal2, expected.dal2)) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.dal3, expected.dal3)) << "IDIA " << idia;
        EXPECT_EQ(set.wwint, expected.wwint) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.wwawg, expected.wwawg)) << "IDIA " << idia;
        EXPECT_TRUE(same_bits(set.wwswg, expected.wwswg)) << "IDIA " << idia;
        EXPECT_EQ(set.msc4mi, c3.msc4mi) << "IDIA " << idia;
        EXPECT_EQ(set.msc4ma, c3.msc4ma) << "IDIA " << idia;
        EXPECT_EQ(set.mdc4mi, c3.mdc4mi) << "IDIA " << idia;
        EXPECT_EQ(set.mdc4ma, c3.mdc4ma) << "IDIA " << idia;
        ASSERT_EQ(a.lbound(), c3.msc4mi) << "IDIA " << idia;
        ASSERT_EQ(set.af11.size(), static_cast<std::size_t>(a.size())) << "IDIA " << idia;
        EXPECT_EQ(std::memcmp(set.af11.data(), a.data(), set.af11.size() * sizeof(float)), 0)
            << "IDIA " << idia;
    }
}

}  // namespace
}  // namespace barracuda::backend::cuda
