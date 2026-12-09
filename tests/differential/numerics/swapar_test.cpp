// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWAPAR against the reference: dry and wet stencil points, without mud,
// and with a uniform (PMUD(1)) or a variable (MUDL) mud layer; directly, and
// gathered from every grid point's wave numbers and mud rates, as a device
// runs it, for the stencil and for S&L's old time level.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "numerics/swapar.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swapar_(const float* dep, const float* mudl, float* kwave, float* cgo, float* dmw,
                        const float* spcsig);

namespace barracuda::swan {
namespace {

// The frequencies, and the depths and mud layers of 40 grid points, among
// them a negative depth, DEPMIN and a shallower one, for 36 frequencies at
// the 5 points of a stencil.
struct Inputs {
    std::vector<float> spcsig;
    std::vector<float> dep;
    std::vector<float> mudl;
};

Inputs inputs(model::Swcomm3& c3, std::mt19937& rng) {
    c3.grav = 9.81F;
    c3.msc = 36;
    c3.icmax = 5;
    c3.mcgrd = 40;
    c3.depmin = 0.05F;
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto msc = static_cast<std::size_t>(c3.msc);
    Inputs in{.spcsig = std::vector<float>(msc),
              .dep = std::vector<float>(static_cast<std::size_t>(c3.mcgrd)),
              .mudl = std::vector<float>(static_cast<std::size_t>(c3.mcgrd))};
    for (std::size_t is = 0; is < msc; ++is) {
        in.spcsig[is] = 0.2F * math::pow(1.1F, static_cast<float>(is));
    }
    for (std::size_t i = 0; i < in.dep.size(); ++i) {
        in.dep[i] = math::pow(10.F, -2.F + 5.F * unit(rng));
        in.mudl[i] = 1.5F * unit(rng);
    }
    in.dep[0] = -1.F;
    in.dep[1] = 0.05F;
    in.dep[2] = 0.01F;
    in.mudl[3] = 0.F;
    c3.pmud(1) = 0.4F;
    c3.pmud(2) = 1300.F;
    c3.pmud(3) = 0.0076F;
    c3.pmud(4) = 1025.F;
    c3.pmud(5) = 1.3E-6F;
    return in;
}

TEST(Swapar, MatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto [spcsig, dep, mudl] = inputs(c3, rng);
    fortran::Io io;
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    const std::size_t size = static_cast<std::size_t>(c3.msc) * static_cast<std::size_t>(c3.icmax);
    for (const int imud : {0, 1}) {
        for (const bool varmud : {false, true}) {
            c3.imud = imud;
            m.swcomm2.varmud = varmud;
            differential::store(m);
            for (int stencil = 0; stencil < 40; ++stencil) {
                for (int ic = 1; ic <= c3.icmax; ++ic) {
                    c3.kcgrd(ic) = point(rng);
                }
                c3.kcgrd(1) = stencil % 4 + 1;
                differential::store(m);
                std::vector<float> kwave(size, 7.F), cgo(size, 7.F), dmw(size, 7.F);
                std::vector<float> kwave_ref = kwave, cgo_ref = cgo, dmw_ref = dmw;
                swapar(m, io, dep.data(), mudl.data(), kwave.data(), cgo.data(), dmw.data(),
                       spcsig.data());
                swapar_(dep.data(), mudl.data(), kwave_ref.data(), cgo_ref.data(), dmw_ref.data(),
                        spcsig.data());
                EXPECT_EQ(differential::mismatches<float>(kwave, kwave_ref), "") << "KWAVE";
                EXPECT_EQ(differential::mismatches<float>(cgo, cgo_ref), "") << "CGO";
                EXPECT_EQ(differential::mismatches<float>(dmw, dmw_ref), "") << "DMW";
            }
            model::Modules after{};
            differential::load(after);
            EXPECT_TRUE(differential::differences(m, after).empty());
        }
    }
}

TEST(Swapar, GatheredMatchesReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto [spcsig, dep, mudl] = inputs(c3, rng);
    fortran::Io io;
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    const auto msc = static_cast<std::size_t>(c3.msc);
    const std::size_t size = msc * static_cast<std::size_t>(c3.icmax);
    for (const int imud : {0, 1}) {
        for (const bool varmud : {false, true}) {
            c3.imud = imud;
            m.swcomm2.varmud = varmud;
            std::vector<float> kwaveg(msc * dep.size()), cgog(msc * dep.size());
            std::vector<float> dmwg(msc * dep.size(), 7.F), n(msc), nd(msc);
            for (std::size_t i = 0; i < dep.size(); ++i) {
                // The layer of mud at the point, as SWAPAR takes it.
                const float dm = varmud ? mudl[i] : c3.pmud(1);
                wave_numbers(m, io, dep[i], dm, spcsig.data(), &kwaveg[i * msc], &cgog[i * msc],
                             n.data(), nd.data(), &dmwg[i * msc]);
            }
            for (int stencil = 0; stencil < 40; ++stencil) {
                for (int ic = 1; ic <= c3.icmax; ++ic) {
                    c3.kcgrd(ic) = point(rng);
                }
                c3.kcgrd(1) = stencil % 4 + 1;
                differential::store(m);
                std::vector<float> kwave(size, 7.F), cgo(size, 7.F), dmw(size, 7.F);
                std::vector<float> kwave_ref = kwave, cgo_ref = cgo, dmw_ref = dmw;
                swapar_gathered(c3, dep.data(), kwaveg.data(), cgog.data(), kwave.data(),
                                cgo.data(), dmw.data());
                if (imud == 1) {
                    dmw_gathered(c3, dmwg.data(), dmw.data());
                }
                swapar_(dep.data(), mudl.data(), kwave_ref.data(), cgo_ref.data(), dmw_ref.data(),
                        spcsig.data());
                EXPECT_EQ(differential::mismatches<float>(kwave, kwave_ref), "") << "KWAVE";
                EXPECT_EQ(differential::mismatches<float>(cgo, cgo_ref), "") << "CGO";
                EXPECT_EQ(differential::mismatches<float>(dmw, dmw_ref), "") << "DMW";
            }
        }
    }
}

// The old time level's group velocities that S&L reads on a device: gathered
// at the stencil's points 2 to 5 from every grid point's on the old depths,
// dry points among them, without mud and with a uniform or a variable layer
// of mud, against SWAPAR's on those depths and layers. The other points keep
// what they held.
TEST(Swapar, OldGroupVelocitiesMatchReference) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto [spcsig, dep, mudl] = inputs(c3, rng);
    fortran::Io io;
    std::uniform_int_distribution<int> point(1, c3.mcgrd);

    const auto msc = static_cast<std::size_t>(c3.msc);
    const std::size_t size = msc * static_cast<std::size_t>(c3.icmax);
    const std::size_t stencil_size = msc * model::Swcomm3::micmax;
    for (const int imud : {0, 1}) {
        for (const bool varmud : {false, true}) {
            c3.imud = imud;
            m.swcomm2.varmud = varmud;
            std::vector<float> kwaveg(msc * dep.size()), cgog(msc * dep.size());
            std::vector<float> dmwg(msc * dep.size()), n(msc), nd(msc);
            for (std::size_t i = 0; i < dep.size(); ++i) {
                // The layer of mud at the point, as SWAPAR takes it.
                const float dm = varmud ? mudl[i] : c3.pmud(1);
                wave_numbers(m, io, dep[i], dm, spcsig.data(), &kwaveg[i * msc], &cgog[i * msc],
                             n.data(), nd.data(), &dmwg[i * msc]);
            }
            for (int stencil = 0; stencil < 40; ++stencil) {
                for (int ic = 1; ic <= c3.icmax; ++ic) {
                    c3.kcgrd(ic) = point(rng);
                }
                differential::store(m);
                std::vector<float> cgo1(stencil_size, 7.F);
                old_group_velocities(c3, cgog.data(), cgo1.data());
                std::vector<float> kwave_ref(size), cgo_ref(size), dmw_ref(size);
                swapar_(dep.data(), mudl.data(), kwave_ref.data(), cgo_ref.data(), dmw_ref.data(),
                        spcsig.data());
                std::vector<float> expected(stencil_size, 7.F);
                std::copy(cgo_ref.begin() + static_cast<std::ptrdiff_t>(msc), cgo_ref.end(),
                          expected.begin() + static_cast<std::ptrdiff_t>(msc));
                EXPECT_EQ(differential::mismatches<float>(cgo1, expected), "")
                    << "CGO1, IMUD " << imud << ", VARMUD " << varmud;
            }
        }
    }
}

}  // namespace
}  // namespace barracuda::swan
