// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWCAP8 against the reference: JONSWAP-like seas from low swell to steep
// wind seas at depths from 0.5 to 1000 m on two frequency grids, sweep ranges
// that cover the circle, wrap around or are empty, stop frequencies from none
// to all, the ST6 settings of CALC_SDS's test, the returns for an ETOT,
// ETOT2, ETOT4, ACTOT or EDRKTOT that is not positive, and the test point
// output into PLWCAP (TESTFL with ITEST 0, which writes nothing).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swcap8.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

extern "C" void swcap8_(const float* spcdir, const float* spcsig, const float* kwave,
                        const float* ac2, const int* idcmin, const int* idcmax, const int* isstop,
                        const float* etot, float* imatda, float* imatra, float* plwcap,
                        const float* cgo, const float* ufric, const float* dep2, float* dissc1,
                        float* dissc0);

namespace barracuda::swan {
namespace {

struct GridSpec {
    int mdc;
    int msc;
    float flow;
    float fhigh;
};
constexpr GridSpec kGrids[] = {{36, 40, 0.04F, 1.F}, {24, 30, 0.05F, 0.6F}};
constexpr float kDepths[] = {0.5F, 5.F, 50.F, 1000.F};

TEST(Swcap8, MatchesReference) {
    std::mt19937 rng(2693);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    int dissipated = 0;
    int returned = 0;
    for (const GridSpec& spec : kGrids) {
        model::Modules m{};
        fortran::Io io;
        const test::SpectralGrid grid =
            test::spectral_grid(m, spec.mdc, spec.msc, spec.flow, spec.fhigh);
        auto& c3 = m.swcomm3;
        auto& c4 = m.swcomm4;
        auto& totals = m.m_wcap;
        c3.iwcap = 8;
        c3.mcgrd = 4;
        c4.nptst = 3;
        const int micmax = model::Swcomm3::micmax;
        const auto mdc = static_cast<std::size_t>(grid.mdc);
        const auto msc = static_cast<std::size_t>(grid.msc);
        const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
        const auto nptst = static_cast<std::size_t>(c4.nptst);
        const auto mdisp = static_cast<std::size_t>(model::Swcomm3::mdisp);
        std::uniform_int_distribution<int> point(1, c3.mcgrd);
        std::uniform_int_distribution<int> test_point(1, c4.nptst);
        std::uniform_int_distribution<int> stop(0, grid.msc);
        std::uniform_int_distribution<int> gate(0, 15);
        for (const float depth : kDepths) {
            // CALC_SDS reads the first grid point only; the others differ.
            std::vector<float> depths(static_cast<std::size_t>(micmax));
            for (std::size_t ic = 0; ic < depths.size(); ++ic) {
                depths[ic] = depth * (1.F + 0.5F * static_cast<float>(ic));
            }
            const test::Dispersion waves = test::dispersion(m, io, grid, depths);
            const std::vector<float> dep2(mcgrd, depth);
            for (int sample = 0; sample < 32; ++sample) {
                c3.kcgrd(1) = point(rng);
                std::vector<float> ac2;
                float etot = 0.F;
                for (std::size_t ic = 1; ic <= mcgrd; ++ic) {
                    const float hs = std::min(0.1F + 8.F * unit(rng) * unit(rng), 0.6F * depth);
                    const std::vector<float> spectrum = test::jonswap(
                        m, grid, hs, 0.06F + 0.24F * unit(rng), c3.pi2 * unit(rng), 2.F, rng);
                    ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
                    if (static_cast<int>(ic) == c3.kcgrd(1)) {
                        etot = hs * hs / 16.F;
                    }
                }
                c3.upwards = (sample & 1) != 0;
                c3.a1sds = math::pow(10.F, -7.F + 1.7F * unit(rng));
                c3.a2sds = (sample & 2) != 0 ? math::pow(10.F, -6.F + 1.7F * unit(rng)) : 0.F;
                c3.p1sds = (sample & 4) != 0 ? 4.F : 2.F + 3.F * unit(rng);
                c3.p2sds = (sample & 8) != 0 ? 4.F : 2.F + 3.F * unit(rng);
                c4.testfl = (sample & 16) != 0;
                c4.iptst = test_point(rng);
                totals.etot2 = 0.01F + unit(rng);
                totals.etot4 = 0.01F + unit(rng);
                totals.actot = 0.01F + unit(rng);
                totals.edrktot = 0.01F + unit(rng);
                // One of the totals is zero or negative in some cases.
                const int which = gate(rng);
                const float low = unit(rng) < 0.5F ? 0.F : -unit(rng);
                if (which == 0) {
                    etot = low;
                } else if (which == 1) {
                    totals.etot2 = low;
                } else if (which == 2) {
                    totals.etot4 = low;
                } else if (which == 3) {
                    totals.actot = low;
                } else if (which == 4) {
                    totals.edrktot = low;
                }
                const test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
                const int isstop = stop(rng);
                const float ufric = 0.5F * unit(rng);
                std::vector<float> imatda = test::uniform(rng, mdc * msc, 0.F, 1.E-3F);
                std::vector<float> imatra = test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                std::vector<float> plwcap = test::uniform(rng, mdc * msc * nptst, -1.E-3F, 1.E-3F);
                std::vector<float> dissc1 = test::uniform(rng, mdc * msc * mdisp, 0.F, 1.E-3F);
                std::vector<float> dissc0 = test::uniform(rng, mdc * msc * mdisp, 0.F, 1.E-3F);
                const std::vector<float> imatda_in = imatda;
                std::vector<float> imatda_ref = imatda;
                std::vector<float> imatra_ref = imatra;
                std::vector<float> plwcap_ref = plwcap;
                std::vector<float> dissc1_ref = dissc1;
                std::vector<float> dissc0_ref = dissc0;

                differential::store(m);
                swcap8(m, io, grid.spcdir.data(), grid.spcsig.data(), waves.kwave.data(),
                       ac2.data(), sweep.idcmin.data(), sweep.idcmax.data(), isstop, etot,
                       imatda.data(), imatra.data(), plwcap.data(), waves.cgo.data(), ufric,
                       dep2.data(), dissc1.data(), dissc0.data());
                swcap8_(grid.spcdir.data(), grid.spcsig.data(), waves.kwave.data(), ac2.data(),
                        sweep.idcmin.data(), sweep.idcmax.data(), &isstop, &etot, imatda_ref.data(),
                        imatra_ref.data(), plwcap_ref.data(), waves.cgo.data(), &ufric, dep2.data(),
                        dissc1_ref.data(), dissc0_ref.data());

                const auto where = testing::Message()
                                   << "grid " << grid.mdc << "x" << grid.msc << ", depth " << depth
                                   << ", sample " << sample << ", gate " << which;
                EXPECT_EQ(differential::mismatches<float>(imatda, imatda_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(plwcap, plwcap_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(dissc1, dissc1_ref), "") << where;
                EXPECT_EQ(differential::mismatches<float>(dissc0, dissc0_ref), "") << where;
                if (imatda_ref != imatda_in) {
                    ++dissipated;
                } else if (which <= 4) {
                    ++returned;
                }

                model::Modules after{};
                differential::load(after);
                EXPECT_TRUE(differential::differences(m, after).empty()) << where;
            }
        }
    }
    // Whitecapping in most cases, and each return in some.
    EXPECT_GT(dissipated, 50);
    EXPECT_GT(returned, 50);
}

// With an IWCAP other than 8, SWCAP8 writes a terminating error, whose
// message SWAN pads with blanks to MSGSTR's 80 characters, and returns.
TEST(Swcap8, NamesAnotherIwcapAsTheReference) {
    model::Modules m{};
    differential::PrintUnit print(45, "swcap8_test", "iwcap");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 45;
    // Below MAXERR, so that MSGERR writes no error file.
    m.ocpcomm4.maxerr = 4;
    const test::SpectralGrid grid = test::spectral_grid(m, 24, 30, 0.05F, 0.6F);
    auto& c3 = m.swcomm3;
    c3.iwcap = 1;
    c3.mcgrd = 1;
    c3.kcgrd(1) = 1;
    m.swcomm4.nptst = 1;
    m.swcomm4.iptst = 1;
    const auto bins = static_cast<std::size_t>(grid.mdc) * static_cast<std::size_t>(grid.msc);
    const auto mdisp = static_cast<std::size_t>(model::Swcomm3::mdisp);
    const auto micmax = static_cast<std::size_t>(model::Swcomm3::micmax);
    const std::vector<float> kwave(static_cast<std::size_t>(grid.msc) * micmax, 0.1F);
    const std::vector<float> ac2(bins, 1.E-3F);
    const std::vector<int> idcmin(static_cast<std::size_t>(grid.msc), 1);
    const std::vector<int> idcmax(static_cast<std::size_t>(grid.msc), grid.mdc);
    const std::vector<float> dep2(1, 10.F);
    std::vector<float> imatda(bins, 0.F);
    std::vector<float> imatra(bins, 0.F);
    std::vector<float> plwcap(bins, 0.F);
    std::vector<float> dissc1(bins * mdisp, 0.F);
    std::vector<float> dissc0(bins * mdisp, 0.F);
    const int isstop = grid.msc;
    const float etot = 1.F;
    const float ufric = 0.3F;

    differential::store(m);
    swcap8(m, io, grid.spcdir.data(), grid.spcsig.data(), kwave.data(), ac2.data(), idcmin.data(),
           idcmax.data(), isstop, etot, imatda.data(), imatra.data(), plwcap.data(), kwave.data(),
           ufric, dep2.data(), dissc1.data(), dissc0.data());
    swcap8_(grid.spcdir.data(), grid.spcsig.data(), kwave.data(), ac2.data(), idcmin.data(),
            idcmax.data(), &isstop, &etot, imatda.data(), imatra.data(), plwcap.data(),
            kwave.data(), &ufric, dep2.data(), dissc1.data(), dissc0.data());

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
    EXPECT_EQ(m.ocpcomm4.leverr, 4);
    const auto [port_text, reference_text] = print.appended();
    EXPECT_EQ(port_text, reference_text);
    EXPECT_NE(port_text.find("Value for IWCAP should be 8" + std::string(53, ' ') + "\n"),
              std::string::npos)
        << port_text;
}

}  // namespace
}  // namespace barracuda::swan
