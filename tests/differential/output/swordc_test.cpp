// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWORDC against the reference: random output requests, stationary and
// not, at output times due and not due, with and without currents, for
// random selections of the defined output quantities, to files whose names
// make some NetCDF, which SWAN built with -netcdf gives the wave height and
// the wind.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <string_view>
#include <vector>

#include "fortran/io.hpp"
#include "output/swordc.hpp"
#include "quantities.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swordc_(const int* outi, double* outr, const int* ivtyp, const char* rtype,
                        const char* psname, int* nvoqp, int* oqproc, int* bkc, int* voqr,
                        double* ourqt, int* logact, std::size_t rtype_len, std::size_t psname_len);

namespace barracuda::swan {
namespace {

constexpr int kNmovar = model::Swcomm1::nmovar;

TEST(Swordc, MatchesReference) {
    std::mt19937 rng(527);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto pick = [&rng](int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    };
    model::Modules m{};
    testing::set_quantities(m);
    for (int ireq = 1; ireq <= model::OutpData::max_outp_req; ++ireq) {
        m.outp_data.ntvtk(ireq) = pick(-1, 20);
    }
    // The requests' files, and FILENM from an earlier routine, which SWAN
    // built with -netcdf replaces with the request's file.
    const std::array<const char*, 6> files{"out.nc", "OUT.NC", "table.txt", "spec", "a.nc.txt", ""};
    for (int ireq = 1; ireq <= model::OutpData::max_outp_req; ++ireq) {
        m.outp_data.outp_files(ireq) = files[static_cast<std::size_t>(ireq) % files.size()];
    }
    m.ocpcomm2.filenm = "earlier";
    const std::array rtypes{std::string_view("BLKP"), std::string_view("TABS"),
                            std::string_view("SPEC"), std::string_view("NEST"),
                            std::string_view("TABP"), std::string_view("SPEO")};
    const std::array psnames{std::string_view("COMPGRID"), std::string_view("BUOYS"),
                             std::string_view("BOTTGRID"), std::string_view("TRANSECT")};

    for (int icase = 0; icase < 1000; ++icase) {
        m.swcomm3.nstatm = pick(0, 2) == 0 ? 0 : 1;
        m.swcomm3.icur = pick(0, 1);
        m.m_parall.parll = pick(0, 1) == 1;
        // Times in seconds, the run's steps a whole number of dt apart; the
        // current time sometimes off a step, by up to and exactly half a step.
        auto& t = m.timecomm;
        t.dt = std::array{60., 600., 3600.}[static_cast<std::size_t>(pick(0, 2))];
        t.tinic = 86400. * pick(0, 400);
        t.tfinc = t.tinic + t.dt * pick(1, 12);
        const std::array jitter{0., 0., 0., 0.3, -0.4999, 0.5, -0.5, 0.6};
        t.timco = t.tinic + t.dt * pick(0, static_cast<int>((t.tfinc - t.tinic) / t.dt)) +
                  t.dt * jitter[static_cast<std::size_t>(pick(0, 7))];
        std::array<double, 2> outr{
            t.tinic + t.dt * pick(-2, 14),
            std::array{-1., 0., 0.5 * t.dt, t.dt, 3. * t.dt}[static_cast<std::size_t>(pick(0, 4))]};
        double ourqt = pick(0, 1) == 0 ? -9999. : t.tinic + t.dt;

        const int nvar = pick(0, 12);
        std::vector<int> ivtyp;
        for (int ivar = 0; ivar < nvar; ++ivar) {
            const int k = pick(0, static_cast<int>(testing::kQuantities.size()) - 1);
            ivtyp.push_back(testing::kQuantities[static_cast<std::size_t>(k)].ivtype);
        }
        const std::array outi{1, pick(1, model::OutpData::max_outp_req), nvar};
        const auto rtype =
            rtypes[static_cast<std::size_t>(pick(0, static_cast<int>(rtypes.size()) - 1))];
        const auto psname =
            psnames[static_cast<std::size_t>(pick(0, static_cast<int>(psnames.size()) - 1))];
        const int bkc0 = pick(0, 2);

        // Start both sides from the same leftovers of an earlier request.
        std::array<bool, kNmovar> oqproc{};
        std::array<int, kNmovar> oqproc_ref{};
        std::array<int, kNmovar> voqr{};
        for (std::size_t i = 0; i < oqproc.size(); ++i) {
            oqproc[i] = unit(rng) < 0.1F;
            oqproc_ref[i] = static_cast<int>(oqproc[i]);
            voqr[i] = pick(0, 30);
        }
        std::array<int, kNmovar> voqr_ref = voqr;
        differential::store(m);
        fortran::Io io;

        auto outr_port = outr;
        double ourqt_port = ourqt;
        int nvoqp = -1;
        int bkc = bkc0;
        bool logact = false;
        swordc(m, io, outi.data(), outr_port.data(), ivtyp.data(), rtype, psname, nvoqp,
               oqproc.data(), bkc, voqr.data(), ourqt_port, logact);

        int nvoqp_ref = -1;
        int bkc_ref = bkc0;
        int logact_ref = 0;
        swordc_(outi.data(), outr.data(), ivtyp.data(), rtype.data(), psname.data(), &nvoqp_ref,
                oqproc_ref.data(), &bkc_ref, voqr_ref.data(), &ourqt, &logact_ref, rtype.size(),
                psname.size());

        std::array<int, kNmovar> oqproc_port{};
        for (std::size_t i = 0; i < oqproc.size(); ++i) {
            oqproc_port[i] = static_cast<int>(oqproc[i]);
        }
        EXPECT_EQ(differential::mismatches<double>(outr_port, outr), "") << icase;
        EXPECT_EQ(differential::bits(ourqt_port), differential::bits(ourqt)) << icase;
        EXPECT_EQ(static_cast<int>(logact), logact_ref) << icase;
        EXPECT_EQ(nvoqp, nvoqp_ref) << icase;
        EXPECT_EQ(bkc, bkc_ref) << icase;
        EXPECT_EQ(differential::mismatches<int>(oqproc_port, oqproc_ref), "") << icase;
        EXPECT_EQ(differential::mismatches<int>(voqr, voqr_ref), "") << icase;

        model::Modules after{};
        differential::load(after);
        EXPECT_TRUE(differential::differences(m, after).empty()) << icase;
    }
}

}  // namespace
}  // namespace barracuda::swan
