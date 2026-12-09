// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWIND4 against the reference: each of SWAN's cases for the start of the
// computation (Charnock roughness) and the stress iteration (wave stress,
// high-frequency tail, Newton-Raphson), with winds from calm to 40 m/s from
// random directions, depths from 0.5 to 1000 m, sweep ranges that cover the
// circle, wrap around or are empty, open water and sea ice, and the test
// point accumulation into PLWNDS (TESTFL), with the test output of ITEST 50
// at 8 m/s in 20 m of open water.
// Calm wind at the start of the computation gives a zero roughness length and
// so NaN wind input in SWAN, which the port reproduces bit for bit.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/spectral_inputs.hpp"
#include "physics/swind4.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/print_unit.hpp"

extern "C" void swind4_(const int* idwmin, const int* idwmax, const float* spcsig,
                        const float* wind10, const float* thetaw, const float* xis, const float* dd,
                        const float* kwave, float* imatra, float* genc0, const int* idcmin,
                        const int* idcmax, const float* ac2, float* ufric, float* plwnds,
                        const int* isstop, const int* iter, float* ustar, float* zelen,
                        const float* spcdir, const int* anywnd, const int* it, float* tauwv,
                        const float* aiceloc);

namespace barracuda::swan {
namespace {

// IDWMIN and IDWMAX as WINDP1 sets them: the directions within 90 degrees of
// the wind, with IDWMAX past MDC when they wrap around.
struct WindRange {
    int idwmin = 0;
    int idwmax = 0;
};

WindRange wind_range(const model::Modules& m, const test::SpectralGrid& grid, float thetaw) {
    const float pi = m.swcomm3.pi;
    const float first = grid.dir(1, 1);
    const float last = grid.dir(grid.mdc, 1);
    const float sdmean = 0.5F * (first + last);
    if (thetaw < sdmean - pi) {
        thetaw = thetaw + 2.F * pi;
    }
    if (thetaw > sdmean + pi) {
        thetaw = thetaw - 2.F * pi;
    }
    WindRange range;
    if (thetaw - 0.5F * pi <= first) {
        range.idwmin = thetaw + 1.5F * pi >= last
                           ? 1
                           : fortran::nint((thetaw + 1.5F * pi - first) / m.swcomm3.ddir) + 1;
    } else {
        range.idwmin = fortran::nint((thetaw - 0.5F * pi - first) / m.swcomm3.ddir) + 1;
    }
    if (thetaw + 0.5F * pi >= last) {
        range.idwmax = thetaw - 1.5F * pi <= first
                           ? grid.mdc
                           : fortran::nint((thetaw - 1.5F * pi - first) / m.swcomm3.ddir) + 1;
    } else {
        range.idwmax = fortran::nint((thetaw + 0.5F * pi - first) / m.swcomm3.ddir) + 1;
    }
    if (range.idwmin > range.idwmax) {
        range.idwmax = grid.mdc + range.idwmax;
    }
    return range;
}

// NSTATC, IT, ICOND and ITER for each of SWAN's cases.
struct Case {
    int nstatc = 0;
    int it = 0;
    int icond = 0;
    int iter = 0;
};

TEST(Swind4, MatchesReference) {
    model::Modules m{};
    // The test output, to one unit on each side, compared after each call.
    differential::PrintUnit print(45, "swind4_test", "matches");
    fortran::Io& io = print.io();
    m.ocpcomm4.printf = 45;
    m.ocpcomm4.prtest = 45;
    int printed = 0;
    const test::SpectralGrid grid = test::spectral_grid(m, 36, 32);
    auto& c3 = m.swcomm3;
    c3.mcgrd = 4;
    c3.kcgrd(1) = 3;
    c3.pwind(14) = 0.01F;
    c3.pwind(15) = 0.41F;
    c3.pwind(16) = 1.28F;
    c3.pwind(17) = c3.rho;
    c3.pwind(9) = c3.pwind(16) / c3.rho;
    m.swcomm4.nptst = 1;
    m.swcomm4.iptst = 1;
    // XIS is the frequency ratio FAC4WW gives with quadruplets, and zero
    // without them, as SWCOMP passes it then, which makes the high-frequency
    // tail NaN.
    const std::array<float, 2> ratios = {grid.sigma(2) / grid.sigma(1), 0.F};
    const float dd = c3.ddir;

    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const auto mdc = static_cast<std::size_t>(grid.mdc);
    const auto msc = static_cast<std::size_t>(grid.msc);
    const auto mcgrd = static_cast<std::size_t>(c3.mcgrd);
    std::uniform_int_distribution<int> stop(0, grid.msc);

    // The first three start the computation, the others iterate the stress.
    const std::vector<Case> cases = {{1, 1, 0, 1}, {0, 1, 4, 1}, {0, 1, 0, 2}, {1, 2, 0, 1},
                                     {1, 7, 4, 3}, {0, 1, 4, 2}, {0, 1, 0, 1}, {0, 1, 0, 3}};
    for (const float xis : ratios) {
        for (const Case& run : cases) {
            c3.nstatc = run.nstatc;
            m.swcomm2.icond = run.icond;
            for (const float depth : {0.5F, 3.F, 20.F, 1000.F}) {
                const std::vector<float> depths(model::Swcomm3::micmax, depth);
                const test::Dispersion waves = test::dispersion(m, io, grid, depths);
                for (const float u10 : {0.F, 2.F, 8.F, 15.F, 25.F, 40.F}) {
                    for (const bool ice : {false, true}) {
                        for (const bool testfl : {false, true}) {
                            m.swcomm4.testfl = testfl;
                            m.ocpcomm4.itest = u10 == 8.F && depth == 20.F && !ice ? 50 : 0;
                            c3.icewind = unit(rng);
                            const float aiceloc = ice ? unit(rng) : 0.F;
                            const float thetaw = u10 > 0.F ? c3.pi2 * unit(rng) : 0.F;
                            const WindRange range = wind_range(m, grid, thetaw);
                            test::Logicals anywnd(mdc);
                            for (int iddum = range.idwmin; iddum <= range.idwmax; ++iddum) {
                                anywnd.set(static_cast<std::size_t>((iddum - 1) % grid.mdc), true);
                            }
                            std::vector<float> ac2;
                            for (std::size_t ic = 0; ic < mcgrd; ++ic) {
                                const std::vector<float> spectrum = test::jonswap(
                                    m, grid, 0.2F + 6.F * unit(rng), 0.06F + 0.3F * unit(rng),
                                    thetaw + 1.5F * (unit(rng) - 0.5F), 2.F + 6.F * unit(rng), rng);
                                ac2.insert(ac2.end(), spectrum.begin(), spectrum.end());
                            }
                            const test::Sweep sweep = test::sweep(grid.mdc, grid.msc, rng);
                            const int isstop = stop(rng);

                            // The friction velocity of WINDP1, and the state of an
                            // earlier iteration, possibly at another wind speed.
                            float ufric = test::friction_velocity(u10);
                            std::vector<float> ustar = test::uniform(rng, mcgrd, 0.F, 1.F);
                            std::vector<float> zelen = test::uniform(rng, mcgrd, 0.F, 1.E-2F);
                            std::vector<float> tauwv = test::uniform(rng, mcgrd, 0.F, 1.F);
                            const float before = test::friction_velocity(2.F + 38.F * unit(rng));
                            const float zo = ((c3.pwind(14) * before) * before) / c3.grav;
                            const auto kc = static_cast<std::size_t>(c3.kcgrd(1) - 1);
                            ustar[kc] = before;
                            zelen[kc] = zo / math::sqrt(1.F - 0.95F * unit(rng));

                            std::vector<float> imatra =
                                test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                            std::vector<float> genc0 =
                                test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                            std::vector<float> plwnds =
                                test::uniform(rng, mdc * msc, -1.E-3F, 1.E-3F);
                            std::vector<float> imatra_ref = imatra;
                            std::vector<float> genc0_ref = genc0;
                            std::vector<float> plwnds_ref = plwnds;
                            std::vector<float> ustar_ref = ustar;
                            std::vector<float> zelen_ref = zelen;
                            std::vector<float> tauwv_ref = tauwv;
                            float ufric_ref = ufric;

                            // At 25 m/s with ice, a NaN wind direction, after
                            // the directions it reaches: MAX(0.,COSDIF) drops it.
                            const float direction =
                                u10 == 25.F && ice ? differential::kNaN : thetaw;

                            differential::store(m);
                            swind4(m, io, range.idwmin, range.idwmax, grid.spcsig.data(), u10,
                                   direction, xis, dd, waves.kwave.data(), imatra.data(),
                                   genc0.data(), sweep.idcmin.data(), sweep.idcmax.data(),
                                   ac2.data(), ufric, plwnds.data(), isstop, run.iter, ustar.data(),
                                   zelen.data(), grid.spcdir.data(), anywnd.port(), run.it,
                                   tauwv.data(), aiceloc);
                            swind4_(&range.idwmin, &range.idwmax, grid.spcsig.data(), &u10,
                                    &direction, &xis, &dd, waves.kwave.data(), imatra_ref.data(),
                                    genc0_ref.data(), sweep.idcmin.data(), sweep.idcmax.data(),
                                    ac2.data(), &ufric_ref, plwnds_ref.data(), &isstop, &run.iter,
                                    ustar_ref.data(), zelen_ref.data(), grid.spcdir.data(),
                                    anywnd.ref(), &run.it, tauwv_ref.data(), &aiceloc);
                            const auto where = testing::Message()
                                               << "NSTATC " << run.nstatc << ", IT " << run.it
                                               << ", ICOND " << run.icond << ", ITER " << run.iter
                                               << ", depth " << depth << ", U10 " << u10 << ", ice "
                                               << ice << ", TESTFL " << testfl << ", XIS " << xis;
                            EXPECT_EQ(differential::mismatches<float>(imatra, imatra_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(genc0, genc0_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(plwnds, plwnds_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(ustar, ustar_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(zelen, zelen_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(tauwv, tauwv_ref), "")
                                << where;
                            EXPECT_EQ(differential::mismatches<float>(std::span(&ufric, 1),
                                                                      std::span(&ufric_ref, 1)),
                                      "")
                                << where;

                            model::Modules after{};
                            differential::load(after);
                            EXPECT_TRUE(differential::differences(m, after).empty()) << where;
                            const auto [port_text, reference_text] = print.appended();
                            EXPECT_EQ(port_text, reference_text) << where;
                            printed += port_text.empty() ? 0 : 1;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(printed, 0);
}

}  // namespace
}  // namespace barracuda::swan
