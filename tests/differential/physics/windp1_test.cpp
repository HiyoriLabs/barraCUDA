// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// WINDP1 against the reference: the wind parameters of a point. The cases
// cover:
// - IWIND 0 to 5, each with the drag formulas it handles: IDRAG 1 to 3 for
//   the first- and second-generation models, 0 to 7 for the others;
// - winds from the wind field or uniform, relative to a current or not,
//   from calm to 40 m/s, and to 80 m/s where the friction velocity is
//   capped; exactly the speeds at which IDRAG 1, 2 and 4 switch; and speeds
//   below the minimum of the first- and second-generation models, which is
//   zero in places;
// - directions all round, and just either side of half a circle from the
//   middle of the directional grid, on the full circle and on sectors, one
//   of them past 360 degrees;
// - for IDRAG 3, spectra from narrow to isotropic and empty, and spectra
//   whose directional spread falls in each band of the drag formula, with
//   winds strong enough for every band to count, and exactly on 50 degrees;
// - caps on drag and friction velocity that apply or not, friction velocities
//   passed in that are zero, tiny or not a number, and Fan's and ECMWF's drag
//   (IDRAG 5 and 6), the latter with wind input below and above the total
//   stress, as in its own test.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/windp1.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

extern "C" void windp1_(float* wind10, float* thetaw, int* idwmin, int* idwmax, float* fpm,
                        float* ufric, const float* wx2, const float* wy2, int* anywnd,
                        const float* spcdir, const float* ux2, const float* uy2,
                        const float* spcsig, const float* ac2, const float* genc0,
                        const float* kwave);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

struct Formulation {
    int iwind;
    int idrag;
};

constexpr std::array<Formulation, 18> formulations{{{0, 1},
                                                    {0, 3},
                                                    {1, 1},
                                                    {1, 2},
                                                    {1, 3},
                                                    {2, 1},
                                                    {2, 2},
                                                    {2, 3},
                                                    {3, 0},
                                                    {3, 1},
                                                    {3, 2},
                                                    {3, 3},
                                                    {3, 4},
                                                    {3, 5},
                                                    {3, 6},
                                                    {3, 7},
                                                    {4, 3},
                                                    {5, 4}}};

// The directional spread, in degrees, WINDP1 computes for IDRAG 3 from the
// spectrum at a point, in the same order.
float spread(const model::Modules& m, const physics_test::SpectralGrid& grid,
             const std::vector<float>& point) {
    const model::Swcomm3& c = m.swcomm3;
    const fortran::ArrayView<const float, 2> dir = grid.dir();
    const fortran::ArrayView<const float, 2> ac2(point.data(), {c.mdc, c.msc});
    float eex = 0.F;
    float eey = 0.F;
    float etots = 0.F;
    for (int id = 1; id <= c.mdc; ++id) {
        float ead = 0.F;
        for (int is = 1; is <= c.msc; ++is) {
            const float sig = grid.spcsig[static_cast<std::size_t>(is - 1)];
            ead = ead + (sig * sig) * ac2(id, is);
        }
        etots = etots + ead;
        eex = eex + ead * dir(id, 2);
        eey = eey + ead * dir(id, 3);
    }
    if (!(etots > 0.F)) {
        return 0.F;
    }
    const float cosdir = eex / etots;
    const float sindir = eey / etots;
    const float fac = std::min(math::sqrt(cosdir * cosdir + sindir * sindir), 1.F);
    return (math::sqrt(2.F - 2.F * fac) * 180.F) / c.pi;
}

// A spectrum whose directional spread is TARGET degrees: action in the first
// direction and, in a smaller amount found by bisection, in the one furthest
// from it short of 180 degrees. With EXACT, as for 50 degrees, the value at
// which the IDRAG 3 drag takes its own coefficients, the spread must be
// exactly the target; else the least above it will do. Empty if there is
// none.
std::vector<float> spread_of(const model::Modules& m, const physics_test::SpectralGrid& grid,
                             float target, bool exact) {
    const int mdc = m.swcomm3.mdc;
    const fortran::ArrayView<const float, 2> dir = grid.dir();
    int other = 2;
    for (int id = 2; id <= mdc; ++id) {
        if (dir(1, 2) * dir(id, 2) + dir(1, 3) * dir(id, 3) > -0.9F) {
            if (dir(1, 2) * dir(id, 2) + dir(1, 3) * dir(id, 3) <
                dir(1, 2) * dir(other, 2) + dir(1, 3) * dir(other, 3)) {
                other = id;
            }
        }
    }
    std::vector<float> point(grid.spcsig.size() * static_cast<std::size_t>(mdc));
    const auto second = static_cast<std::size_t>(other - 1);
    for (int attempt = 0; attempt < 16; ++attempt) {
        point[0] = 1.F + 0.13F * static_cast<float>(attempt);
        float lo = 0.F;
        float hi = point[0];
        point[second] = hi;
        if (spread(m, grid, point) < target) {
            return {};
        }
        for (int step = 0; step < 100 && std::nextafter(lo, hi) < hi; ++step) {
            const float mid = 0.5F * (lo + hi);
            point[second] = mid;
            if (spread(m, grid, point) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if (!exact) {
            point[second] = hi;
            return point;
        }
        for (int step = 0; step < 256; ++step) {
            for (const float amount : {lo, hi}) {
                point[second] = amount;
                if (spread(m, grid, point) == target) {
                    return point;
                }
            }
            lo = std::nextafter(lo, 0.F);
            hi = std::nextafter(hi, 1.E30F);
        }
    }
    return {};
}

void check_grid(int msc, int mdc, float flow, float fhigh, bool full_circle, float dir1,
                float dir2) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    m.swcomm3.icmax = 3;
    const physics_test::SpectralGrid grid =
        physics_test::spectral_grid(m, msc, mdc, flow, fhigh, full_circle, dir1, dir2);
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto bins = static_cast<std::size_t>(mdc);
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = bins * nmsc;
    const auto k1 = static_cast<std::size_t>(m.swcomm3.kcgrd(1) - 1);
    const std::size_t columns = nmsc * model::Swcomm3::micmax;
    const fortran::ArrayView<const float, 2> dir = grid.dir();
    const float sdmean = 0.5F * (dir(1, 1) + dir(mdc, 1));
    const std::vector<float> fifty = spread_of(m, grid, 50.F, true);
    ASSERT_FALSE(fifty.empty());
    // Spreads in the bands where the IDRAG 3 drag interpolates its
    // coefficients, those the grid's directions can reach.
    std::vector<std::vector<float>> bands;
    for (const float target : {40.F, 47.F, 53.F, 65.F}) {
        const std::vector<float> point = spread_of(m, grid, target, false);
        if (!point.empty()) {
            bands.push_back(point);
        }
    }
    ASSERT_FALSE(bands.empty());

    std::vector<float> port;
    std::vector<float> reference;
    std::vector<int> port_ints;
    std::vector<int> reference_ints;
    const int samples = 720;
    for (int sample = 0; sample < samples; ++sample) {
        model::Swcomm3& c = m.swcomm3;
        const Formulation& f =
            formulations.at(static_cast<std::size_t>(sample) % formulations.size());
        const int round = sample / static_cast<int>(formulations.size());
        c.iwind = f.iwind;
        c.idrag = f.idrag;
        m.swcomm2.varwi = uniform(rng, 0.F, 1.F) < 0.5F;
        c.icur = uniform(rng, 0.F, 1.F) < 0.5F ? 1 : 0;
        m.swcomm4.testfl = uniform(rng, 0.F, 1.F) < 0.5F;
        c.pwind(12) = round % 10 == 3 ? 0.F : log_uniform(rng, 0.5F, 2.F);
        c.pwind(13) = 0.13F * log_uniform(rng, 0.5F, 2.F);
        c.cdcap = uniform(rng, 0.F, 1.F) < 0.3F ? log_uniform(rng, 8.E-4F, 3.E-3F) : 99999.F;
        c.uscap = uniform(rng, 0.F, 1.F) < 0.3F ? log_uniform(rng, 0.3F, 2.F) : 99999.F;
        c.cdfac = uniform(rng, 0.F, 1.F) < 0.3F ? uniform(rng, 0.5F, 1.5F) : 1.F;
        // A NaN cap on the drag coefficient or on u* in some rounds, which
        // MIN(CDCAP,CDRAG) and MIN(USCAP,UFRIC) keep or drop by their order.
        if (round % 11 == 2) {
            c.cdcap = differential::kNaN;
        } else if (round % 11 == 9) {
            c.uscap = differential::kNaN;
        }
        c.fpi = uniform(rng, 0.F, 1.F) < 0.3F ? 1.F : log_uniform(rng, 0.05F, 1.F);
        for (int i = 1; i <= 100; ++i) {
            c.rdfsin(i) = round % 20 == 7 ? 0.F : uniform(rng, 0.3F, 1.F);
        }

        // The wind relative to the current, and the current.
        float speed = log_uniform(rng, 0.5F, c.idrag == 2 || c.idrag == 4 ? 80.F : 40.F);
        float direction = uniform(rng, 0.F, c.pi2);
        if (round % 9 == 4) {
            // Exactly on the switch of the drag formula, else calm.
            speed = c.idrag == 1 ? 7.5F : c.idrag == 2 ? 50.7F : c.idrag == 4 ? 50.33F : 0.F;
            direction = 0.F;
        } else if (round % 9 == 6) {
            speed = 0.F;
        } else if (round % 6 == 1) {
            const float side = round % 12 == 1 ? c.pi : -c.pi;
            direction = sdmean + side + uniform(rng, -1.E-2F, 1.E-2F);
        }
        float ux = 0.F;
        float uy = 0.F;
        if (c.idrag == 3 && round % 8 == 5) {
            // With a spread from one of the bands: strong enough that the
            // drag follows D*(1-(W/54)**E), whose coefficients interpolate in
            // the narrower bands either side of 50 degrees.
            speed = uniform(rng, 30.F, 40.F);
        }
        if (c.icur != 0 && direction != 0.F) {
            ux = uniform(rng, -2.F, 2.F);
            uy = uniform(rng, -2.F, 2.F);
        }
        const float wx = direction == 0.F ? speed : speed * math::cos(direction);
        const float wy = direction == 0.F ? 0.F : speed * math::sin(direction);
        std::vector<float> wx2(static_cast<std::size_t>(mcgrd));
        std::vector<float> wy2(static_cast<std::size_t>(mcgrd));
        std::vector<float> ux2(static_cast<std::size_t>(mcgrd));
        std::vector<float> uy2(static_cast<std::size_t>(mcgrd));
        for (std::size_t i = 0; i < wx2.size(); ++i) {
            wx2[i] = uniform(rng, -20.F, 20.F);
            wy2[i] = uniform(rng, -20.F, 20.F);
            ux2[i] = uniform(rng, -2.F, 2.F);
            uy2[i] = uniform(rng, -2.F, 2.F);
        }
        ux2[k1] = ux;
        uy2[k1] = uy;
        if (m.swcomm2.varwi) {
            wx2[k1] = c.icur != 0 ? wx + ux : wx;
            wy2[k1] = c.icur != 0 ? wy + uy : wy;
            c.u10 = uniform(rng, 0.F, 20.F);
            c.wdic = uniform(rng, 0.F, c.pi2);
        } else if (c.icur != 0 && direction != 0.F) {
            c.u10 = math::sqrt((wx + ux) * (wx + ux) + (wy + uy) * (wy + uy));
            c.wdic = math::atan2(wy + uy, wx + ux);
        } else {
            c.u10 = speed;
            c.wdic = direction;
        }
        differential::store(m);

        // The spectrum at KCGRD(1), among others WINDP1 must not read: for
        // IDRAG 3 one with a spread of 50 degrees or in one of the bands,
        // empty, or a sea with isotropic action added.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.1F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 0.3F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        if (round % 8 == 1) {
            point = fifty;
        } else if (round % 8 == 5) {
            point = bands[static_cast<std::size_t>(round / 8) % bands.size()];
        } else if (round % 8 == 2) {
            std::fill(point.begin(), point.end(), 0.F);
        } else if (round % 4 != 0) {
            float mean = 0.F;
            for (const float value : point) {
                mean += value / static_cast<float>(point.size());
            }
            const float level = mean * log_uniform(rng, 0.01F, 100.F);
            for (float& value : point) {
                value += level * uniform(rng, 0.F, 1.F);
            }
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        // Wave numbers at the point, then other points'.
        std::vector<float> kwave(columns);
        std::vector<float> cgo(nmsc);
        std::vector<float> n(nmsc);
        std::vector<float> nd(nmsc);
        const float depth = log_uniform(rng, 0.5F, 500.F);
        kscip1(m, io, msc, grid.spcsig.data(), depth, kwave.data(), cgo.data(), n.data(),
               nd.data());
        for (std::size_t i = nmsc; i < columns; ++i) {
            kwave[i] = uniform(rng, 0.F, 1.F);
        }

        // The friction velocity passed in, and for IDRAG 6 the wind input, a
        // sea in the wind direction, times cos**2 of the angle to the wind,
        // carrying a share of the stress of that friction velocity.
        float ufric = log_uniform(rng, 0.01F, 2.F);
        switch (round % 7) {
            case 1:
                ufric = 0.F;
                break;
            case 2:
                ufric = -0.F;
                break;
            case 3:
                ufric = 1.E-20F;
                break;
            case 4:
                ufric = std::numeric_limits<float>::quiet_NaN();
                break;
            default:
                break;
        }
        std::vector<float> genc0(spectrum);
        for (float& value : genc0) {
            value = uniform(rng, -1.F, 1.F);
        }
        if (c.idrag == 6) {
            ufric = speed * uniform(rng, 0.02F, 0.06F);
            if (round % 5 == 1) {
                ufric = uniform(rng, 0.01F, 0.5F);
            } else if (round % 5 == 2) {
                ufric = round % 10 == 2 ? 0.F : 1.E-10F;
            }
            physics_test::SeaState sea;
            sea.hs = log_uniform(rng, 0.1F, 8.F);
            sea.fp = log_uniform(rng, 0.06F, 0.5F);
            sea.dir = direction;
            genc0 = physics_test::jonswap(m, grid, sea, rng);
            const fortran::ArrayView<float, 2> input(genc0.data(), {mdc, msc});
            for (int is = 1; is <= msc; ++is) {
                for (int id = 1; id <= mdc; ++id) {
                    const float cosine = math::cos(dir(id, 1) - sea.dir);
                    const float sig = grid.spcsig[static_cast<std::size_t>(is - 1)];
                    input(id, is) = cosine > 0.F ? ((sig * cosine) * cosine) * input(id, is) : 0.F;
                }
            }
            const float share =
                round % 6 == 3 ? uniform(rng, 1.02F, 3.F) : uniform(rng, 0.F, 0.98F);
            const double stress = physics_test::wave_stress(m, genc0, grid.spcsig, kwave);
            const double scale =
                stress > 0. ? static_cast<double>(share * 1.28F * ufric * ufric) / stress : 0.;
            for (float& value : genc0) {
                value = static_cast<float>(static_cast<double>(value) * scale);
            }
        }

        const float fpm = log_uniform(rng, 0.1F, 10.F);
        float port_wind10 = -1.F;
        float port_thetaw = -1.F;
        int port_idwmin = -99;
        int port_idwmax = -99;
        float port_fpm = fpm;
        float port_ufric = ufric;
        float reference_wind10 = -1.F;
        float reference_thetaw = -1.F;
        int reference_idwmin = -99;
        int reference_idwmax = -99;
        float reference_fpm = fpm;
        float reference_ufric = ufric;
        physics_test::Logicals anywnd(bins);
        for (std::size_t id = 0; id < bins; ++id) {
            anywnd.set(id, id % 2 == 0);
        }
        windp1(m, io, port_wind10, port_thetaw, port_idwmin, port_idwmax, port_fpm, port_ufric,
               wx2.data(), wy2.data(), anywnd.port(), grid.spcdir.data(), ux2.data(), uy2.data(),
               grid.spcsig.data(), ac2.data(), genc0.data(), kwave.data());
        windp1_(&reference_wind10, &reference_thetaw, &reference_idwmin, &reference_idwmax,
                &reference_fpm, &reference_ufric, wx2.data(), wy2.data(), anywnd.reference(),
                grid.spcdir.data(), ux2.data(), uy2.data(), grid.spcsig.data(), ac2.data(),
                genc0.data(), kwave.data());
        port.insert(port.end(), {port_wind10, port_thetaw, port_fpm, port_ufric});
        reference.insert(reference.end(),
                         {reference_wind10, reference_thetaw, reference_fpm, reference_ufric});
        const std::vector<int> port_anywnd = anywnd.port_values();
        port_ints.insert(port_ints.end(), {port_idwmin, port_idwmax});
        port_ints.insert(port_ints.end(), port_anywnd.begin(), port_anywnd.end());
        reference_ints.insert(reference_ints.end(), {reference_idwmin, reference_idwmax});
        reference_ints.insert(reference_ints.end(), anywnd.reference_values().begin(),
                              anywnd.reference_values().end());
    }
    EXPECT_EQ(differential::mismatches<float>(port, reference), "");
    EXPECT_EQ(differential::mismatches<int>(port_ints, reference_ints), "");

    model::Modules after{};
    differential::load(after);
    EXPECT_TRUE(differential::differences(m, after).empty());
}

TEST(Windp1, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F, true, 0.F, 360.F);
    check_grid(10, 12, 0.05F, 0.6F, false, -60.F, 60.F);
    check_grid(3, 8, 0.05F, 0.5F, false, 300.F, 420.F);
}

}  // namespace
}  // namespace barracuda::swan
