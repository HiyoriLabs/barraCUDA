// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FILQCM against the reference: the QC scattering and QC surf breaking
// stored for the whole spectrum at a point, added to IMATRA, to REDC0 and
// DISSC0 and, at a test point, to PLQCS and PLWBRK, over sweep ranges that
// cover the circle, wrap around or are empty and stop frequencies from none
// to all, for each combination of IQCM, ISURF and IGEN, with the test output
// of ITEST above 50 and 100.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "physics/filqcm.hpp"
#include "physics/qcm_test.hpp"
#include "physics/spectral_inputs.hpp"
#include "solver/source.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/print_unit.hpp"

namespace barracuda::swan {
namespace {

constexpr int kPrintUnit = 53;

TEST(Filqcm, MatchesReference) {
    std::mt19937 rng(4171);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    differential::PrintUnit print(kPrintUnit, "filqcm_test", "print");
    fortran::Io& io = print.io();
    std::uniform_int_distribution<int> point(1, 4);
    std::uniform_int_distribution<int> level(0, 2);
    int printed = 0;
    for (int sample = 0; sample < 48; ++sample) {
        model::Modules m{};
        const test::SpectralGrid grid = test::spectral_grid(m, 18, 12);
        auto& c3 = m.swcomm3;
        auto& c4 = m.swcomm4;
        c3.mcgrd = 4;
        c3.kcgrd(1) = point(rng);
        c3.iqcm = sample % 3;
        c3.isurf = (sample / 3) % 2;
        c3.igen = (sample / 6) % 2 == 0 ? 4 : 3;
        c4.nptst = 2;
        c4.iptst = 1 + (sample % 2);
        c4.testfl = (sample / 12) % 2 == 1;
        m.ocpcomm4.itest = std::vector<int>{0, 51, 101}[static_cast<std::size_t>(level(rng))];
        m.ocpcomm4.prtest = kPrintUnit;
        m.ocpcomm4.printf = kPrintUnit;
        differential::store(m);

        const auto mdc = static_cast<std::size_t>(c3.mdc);
        const auto msc = static_cast<std::size_t>(c3.msc);
        const test::Sweep sweep = test::sweep(c3.mdc, c3.msc, rng);
        std::uniform_int_distribution<int> stop(0, c3.msc);
        const int isstop = stop(rng);
        const std::vector<float> memqcm =
            test::uniform(rng, mdc * msc * static_cast<std::size_t>(c3.mcgrd), -1.F, 1.F);
        const std::vector<float> memqcb =
            test::uniform(rng, mdc * msc * static_cast<std::size_t>(c3.mcgrd), -1.F, 0.F);
        std::vector<float> imatra = test::uniform(rng, mdc * msc, -1.F, 1.F);
        std::vector<float> plqcs = test::uniform(rng, mdc * msc * 2, -1.F, 1.F);
        std::vector<float> plwbrk = test::uniform(rng, mdc * msc * 2, -1.F, 1.F);
        std::vector<float> redc0 = test::uniform(
            rng, mdc * msc * static_cast<std::size_t>(model::Swcomm3::mreds), -1.F, 1.F);
        std::vector<float> dissc0 = test::uniform(
            rng, mdc * msc * static_cast<std::size_t>(model::Swcomm3::mdisp), -1.F, 1.F);
        std::vector<float> imatra_ref = imatra;
        std::vector<float> plqcs_ref = plqcs;
        std::vector<float> plwbrk_ref = plwbrk;
        std::vector<float> redc0_ref = redc0;
        std::vector<float> dissc0_ref = dissc0;

        filqcm(m, io, imatra.data(), sweep.idcmin.data(), sweep.idcmax.data(), isstop,
               memqcm.data(), memqcb.data(), plqcs.data(), plwbrk.data(), redc0.data(),
               dissc0.data());
        __swanqcm_MOD_filqcm(imatra_ref.data(), sweep.idcmin.data(), sweep.idcmax.data(), &isstop,
                             memqcm.data(), memqcb.data(), plqcs_ref.data(), plwbrk_ref.data(),
                             redc0_ref.data(), dissc0_ref.data());

        const auto where = testing::Message()
                           << "sample " << sample << ", IQCM " << c3.iqcm << ", ISURF " << c3.isurf
                           << ", IGEN " << c3.igen << ", ITEST " << m.ocpcomm4.itest;
        EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(plqcs, plqcs_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(plwbrk, plwbrk_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(redc0, redc0_ref), "") << where;
        EXPECT_EQ(differential::mismatches<float>(dissc0, dissc0_ref), "") << where;
        const auto [port_text, reference_text] = print.appended();
        EXPECT_EQ(port_text, reference_text) << where;
        printed += port_text.empty() ? 0 : 1;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << where;
    }
    EXPECT_GT(printed, 4);
}

// Outside GEN4, whose QCSOURCE first sets every coefficient to zero, FILQCM
// adds the QC scattering to REDC0 after SOURCE has set to zero the slots of
// source_slots, where SWAN's SOURCE sets them all. Every slot the reference
// writes must be one of them, or a point's REDC0 keeps the scattering of the
// points before it.
TEST(Filqcm, AddsOnlyToSlotsSourceClears) {
    std::mt19937 rng(4172);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const int iqcm : {1, 2}) {
        model::Modules m{};
        const test::SpectralGrid grid = test::spectral_grid(m, 18, 12);
        auto& c3 = m.swcomm3;
        c3.mcgrd = 4;
        c3.kcgrd(1) = 2;
        c3.iqcm = iqcm;
        c3.igen = 3;
        m.swcomm4.nptst = 1;
        m.swcomm4.iptst = 1;
        differential::store(m);

        const auto mdc = static_cast<std::size_t>(c3.mdc);
        const auto msc = static_cast<std::size_t>(c3.msc);
        const std::vector<int> idcmin(msc, 1);
        const std::vector<int> idcmax(msc, c3.mdc);
        const int isstop = c3.msc;
        const std::vector<float> memqcm =
            test::uniform(rng, mdc * msc * static_cast<std::size_t>(c3.mcgrd), 0.5F, 1.F);
        const std::vector<float> memqcb(memqcm.size(), 0.F);
        std::vector<float> imatra(mdc * msc, 0.F);
        std::vector<float> plqcs(mdc * msc, 0.F);
        std::vector<float> plwbrk(mdc * msc, 0.F);
        std::vector<float> redc0(mdc * msc * static_cast<std::size_t>(model::Swcomm3::mreds), 0.F);
        std::vector<float> dissc0(mdc * msc * static_cast<std::size_t>(model::Swcomm3::mdisp), 0.F);
        __swanqcm_MOD_filqcm(imatra.data(), idcmin.data(), idcmax.data(), &isstop, memqcm.data(),
                             memqcb.data(), plqcs.data(), plwbrk.data(), redc0.data(),
                             dissc0.data());

        const SourceSlots slots = source_slots(c3, m.swcomm2);
        const auto written = [&](const std::vector<float>& a, int k) {
            const auto first = a.begin() + static_cast<std::ptrdiff_t>(mdc * msc * (k - 1));
            return std::any_of(first, first + static_cast<std::ptrdiff_t>(mdc * msc),
                               [](float v) { return v != 0.F; });
        };
        for (int k = 1; k <= model::Swcomm3::mreds; ++k) {
            EXPECT_TRUE(!written(redc0, k) || ((slots.redc0 >> (k - 1)) & 1U) != 0U)
                << "IQCM " << iqcm << ": FILQCM adds to REDC0 slot " << k
                << ", which SOURCE doesn't set to zero";
        }
        for (int k = 1; k <= model::Swcomm3::mdisp; ++k) {
            EXPECT_TRUE(!written(dissc0, k) || ((slots.dissc0 >> (k - 1)) & 1U) != 0U)
                << "IQCM " << iqcm << ": FILQCM adds to DISSC0 slot " << k
                << ", which SOURCE doesn't set to zero";
        }
        EXPECT_TRUE(written(redc0, 4)) << "IQCM " << iqcm;
    }
}

}  // namespace
}  // namespace barracuda::swan
