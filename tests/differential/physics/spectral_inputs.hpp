#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Inputs shared by the source-term tests: SWAN's constants and spectral grids,
// JONSWAP-like action densities with noise, wave numbers and group velocities
// from the dispersion relation, and sweep ranges.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"

namespace barracuda::swan::test {

// SPCSIG(MSC) and SPCDIR(MDC,6).
struct SpectralGrid {
    int mdc = 0;
    int msc = 0;
    std::vector<float> spcsig;
    std::vector<float> spcdir;

    [[nodiscard]] float sigma(int is) const { return spcsig[static_cast<std::size_t>(is - 1)]; }
    [[nodiscard]] float dir(int id, int j) const {
        return spcdir[static_cast<std::size_t>((id - 1) + mdc * (j - 1))];
    }
};

// SSFILL's directions SPCDIR(MDC,6) from spdir1 at intervals of ddir.
inline void fill_spcdir(SpectralGrid& grid, float spdir1, float ddir) {
    const auto n = static_cast<std::size_t>(grid.mdc);
    grid.spcdir.resize(n * 6);
    for (std::size_t id = 0; id < n; ++id) {
        const float theta = spdir1 + static_cast<float>(id) * ddir;
        const float c = math::cos(theta);
        const float s = math::sin(theta);
        grid.spcdir[id] = theta;
        grid.spcdir[id + n] = c;
        grid.spcdir[id + (2 * n)] = s;
        grid.spcdir[id + (3 * n)] = c * c;
        grid.spcdir[id + (4 * n)] = c * s;
        grid.spcdir[id + (5 * n)] = s * s;
    }
}

// SWINIT's constants and SSFILL's spectral grid: msc frequencies from flow to
// fhigh (Hz) on a logarithmic grid and mdc directions over the full circle.
inline SpectralGrid spectral_grid(model::Modules& m, int mdc, int msc, float flow = 0.04F,
                                  float fhigh = 1.F) {
    auto& c3 = m.swcomm3;
    c3.grav = 9.81F;
    c3.pi = 4.F * math::atan(1.F);
    c3.pi2 = 2.F * c3.pi;
    c3.degrad = c3.pi / 180.F;
    c3.rho = 1025.F;
    c3.mdc = mdc;
    c3.msc = msc;
    c3.fulcir = true;
    c3.slow = c3.pi2 * flow;
    c3.shig = c3.pi2 * fhigh;
    c3.frintf = math::log(c3.shig / c3.slow) / static_cast<float>(msc - 1);
    const float sfac = math::exp(c3.frintf);
    c3.frinth = math::sqrt(sfac);
    c3.ddir = c3.pi2 / static_cast<float>(mdc);
    c3.spdir1 = 0.5F * c3.ddir;

    SpectralGrid grid;
    grid.mdc = mdc;
    grid.msc = msc;
    grid.spcsig.resize(static_cast<std::size_t>(msc));
    grid.spcsig[0] = c3.slow;
    for (std::size_t is = 1; is < grid.spcsig.size(); ++is) {
        grid.spcsig[is] = grid.spcsig[is - 1] * sfac;
    }
    fill_spcdir(grid, c3.spdir1, c3.ddir);
    return grid;
}

// As spectral_grid, but with the directional sector from dir1 to dir2
// (degrees) as CGRID ... dir1 dir2 mdc sets it up: mdc intervals and mdc + 1
// directions, both ends included.
inline SpectralGrid sector_grid(model::Modules& m, int mdc, int msc, float dir1, float dir2,
                                float flow = 0.04F, float fhigh = 1.F) {
    SpectralGrid grid = spectral_grid(m, mdc + 1, msc, flow, fhigh);
    auto& c3 = m.swcomm3;
    c3.fulcir = false;
    c3.spdir1 = dir1 * c3.pi / 180.F;
    c3.spdir2 = dir2 * c3.pi / 180.F;
    if (c3.spdir2 < c3.spdir1) {
        c3.spdir2 = c3.spdir2 + c3.pi2;
    }
    c3.ddir = (c3.spdir2 - c3.spdir1) / static_cast<float>(mdc);
    fill_spcdir(grid, c3.spdir1, c3.ddir);
    return grid;
}

// A JONSWAP action density AC2(MDC,MSC) with significant wave height hs (m),
// peak frequency fp (Hz), mean direction dir (radians) and cos**spread
// spreading, each bin scaled by a random factor in [1 - noise, 1 + noise].
inline std::vector<float> jonswap(const model::Modules& m, const SpectralGrid& grid, float hs,
                                  float fp, float dir, float spread, std::mt19937& rng,
                                  float noise = 0.2F) {
    const auto& c3 = m.swcomm3;
    std::uniform_real_distribution<float> factor(1.F - noise, 1.F + noise);
    const auto fpd = static_cast<double>(fp);
    const auto pi2 = static_cast<double>(c3.pi2);
    const auto dsigma = static_cast<double>(c3.frintf);
    const auto dtheta = static_cast<double>(c3.ddir);
    std::vector<double> e(static_cast<std::size_t>(grid.mdc * grid.msc));
    double m0 = 0.;
    for (int is = 1; is <= grid.msc; ++is) {
        const auto sigma = static_cast<double>(grid.sigma(is));
        const double f = sigma / pi2;
        const double width = f <= fpd ? 0.07 : 0.09;
        const double r = std::exp(-((f - fpd) * (f - fpd)) / (2. * width * width * fpd * fpd));
        const double ef =
            math::pow(f, -5.) * std::exp(-1.25 * math::pow(fpd / f, 4.)) * math::pow(3.3, r);
        for (int id = 1; id <= grid.mdc; ++id) {
            const double c = math::cos(static_cast<double>(grid.dir(id, 1) - dir));
            const double d = c > 0. ? math::pow(c, static_cast<double>(spread)) : 0.;
            const auto i = static_cast<std::size_t>((id - 1) + grid.mdc * (is - 1));
            e[i] = ef * d;
            m0 += e[i] * sigma * dsigma * dtheta;
        }
    }
    const double scale = static_cast<double>(hs) * static_cast<double>(hs) / (16. * m0);
    std::vector<float> ac2(e.size());
    for (int is = 1; is <= grid.msc; ++is) {
        const auto sigma = static_cast<double>(grid.sigma(is));
        for (int id = 1; id <= grid.mdc; ++id) {
            const auto i = static_cast<std::size_t>((id - 1) + grid.mdc * (is - 1));
            // A tiny floor keeps some energy in every bin.
            ac2[i] = static_cast<float>((e[i] * scale + 1.E-9) / sigma) * factor(rng);
        }
    }
    return ac2;
}

// Wave numbers and group velocities KWAVE(MSC,ICMAX) and CGO(MSC,ICMAX) at
// one depth per grid point of the stencil.
struct Dispersion {
    std::vector<float> kwave;
    std::vector<float> cgo;
};

inline Dispersion dispersion(model::Modules& m, fortran::Io& io, const SpectralGrid& grid,
                             const std::vector<float>& depths) {
    const auto msc = static_cast<std::size_t>(grid.msc);
    Dispersion result;
    result.kwave.resize(msc * depths.size());
    result.cgo.resize(msc * depths.size());
    std::vector<float> n(msc);
    std::vector<float> nd(msc);
    for (std::size_t ic = 0; ic < depths.size(); ++ic) {
        kscip1(m, io, grid.msc, grid.spcsig.data(), depths[ic], &result.kwave[ic * msc],
               &result.cgo[ic * msc], n.data(), nd.data());
    }
    return result;
}

// size values drawn uniformly from [lo, hi).
inline std::vector<float> uniform(std::mt19937& rng, std::size_t size, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> values(size);
    for (float& v : values) {
        v = dist(rng);
    }
    return values;
}

// A LOGICAL array: bool for the port, and 0 or 1 for the reference.
class Logicals {
public:
    explicit Logicals(std::size_t size) : port_(std::make_unique<bool[]>(size)), ref_(size) {}
    void set(std::size_t i, bool value) {
        port_[i] = value;
        ref_[i] = value ? 1 : 0;
    }
    [[nodiscard]] const bool* port() const { return port_.get(); }
    [[nodiscard]] const int* ref() const { return ref_.data(); }

private:
    std::unique_ptr<bool[]> port_;
    std::vector<int> ref_;
};

// The friction velocity of WINDP1 for a wind speed u10 (m/s), with Wu's drag
// coefficient.
inline float friction_velocity(float u10) {
    const float cdrag = u10 < 7.5F ? 0.0012875F : (0.8F + 0.065F * u10) * 0.001F;
    return u10 * math::sqrt(cdrag);
}

// Sweep ranges IDCMIN(MSC) and IDCMAX(MSC) as SWPSEL sets them: the full
// circle, a sector that may wrap around (IDCMIN <= 0), or empty (9, -9).
struct Sweep {
    std::vector<int> idcmin;
    std::vector<int> idcmax;
};

inline Sweep sweep(int mdc, int msc, std::mt19937& rng) {
    std::uniform_int_distribution<int> kind(0, 5);
    std::uniform_int_distribution<int> bin(1, mdc);
    Sweep result;
    for (int is = 1; is <= msc; ++is) {
        const int k = kind(rng);
        if (k == 0) {
            result.idcmin.push_back(1);
            result.idcmax.push_back(mdc);
        } else if (k == 1) {
            result.idcmin.push_back(9);
            result.idcmax.push_back(-9);
        } else {
            int low = bin(rng);
            const int high = bin(rng);
            if (low > high) {
                low -= mdc;
            }
            result.idcmin.push_back(low);
            result.idcmax.push_back(high);
        }
    }
    return result;
}

// Sweep ranges IDCMIN(MSC) and IDCMAX(MSC) and the range IDDLOW to IDDTOP
// that SWPSEL derives from them.
struct Directions {
    Sweep sweep;
    int iddlow = 9999;
    int iddtop = -9999;
    bool widened = false;
    bool reset = false;
};

// A sector of width directions from direction start as SWPSEL stores it: on
// the full circle with IDCMIN <= 0 when it covers both MDC and 1, on a sector
// grid cut off at MDC.
inline void add_sector(Sweep& sweep, int mdc, int start, int width, bool fulcir) {
    const int low = (((start - 1) % mdc) + mdc) % mdc + 1;
    const int high = low + width - 1;
    if (!fulcir) {
        sweep.idcmin.push_back(low);
        sweep.idcmax.push_back(std::min(high, mdc));
        return;
    }
    sweep.idcmin.push_back(high <= mdc ? low : low - mdc);
    sweep.idcmax.push_back(high <= mdc ? high : high - mdc);
}

// kind 0: all directions; 1: one sector for all frequencies, as without a
// current; with a current (ICUR = 1): 2: per frequency nothing or a sector
// around a common direction; 3: per frequency all directions, nothing or any
// sector; 4: nothing or the same sector of one or two directions. With a
// current, SWPSEL widens a range of fewer than three directions, which on a
// sector grid can reach direction 0 or MDC + 1.
inline Directions directions(int mdc, int msc, int kind, std::mt19937& rng, bool fulcir = true) {
    std::uniform_int_distribution<int> bin(1, mdc);
    std::uniform_int_distribution<int> any_width(1, mdc - 1);
    std::uniform_int_distribution<int> half_width(1, mdc / 2);
    std::uniform_int_distribution<int> shift(-3, 3);
    std::uniform_int_distribution<int> choice(0, 7);
    Directions result;
    Sweep& sweep = result.sweep;
    const int start = bin(rng);
    const int width = kind == 4 ? 1 + (choice(rng) & 1) : any_width(rng);
    for (int is = 1; is <= msc; ++is) {
        const int k = choice(rng);
        if (kind == 0 || (kind == 3 && k == 0)) {
            sweep.idcmin.push_back(1);
            sweep.idcmax.push_back(mdc);
        } else if (kind >= 2 && k == 1) {
            sweep.idcmin.push_back(9);
            sweep.idcmax.push_back(-9);
        } else if (kind == 2) {
            add_sector(sweep, mdc, start + shift(rng), half_width(rng), fulcir);
        } else if (kind == 3) {
            add_sector(sweep, mdc, bin(rng), any_width(rng), fulcir);
        } else {
            add_sector(sweep, mdc, start, width, fulcir);
        }
    }
    for (std::size_t i = 0; i < sweep.idcmin.size(); ++i) {
        if (sweep.idcmin[i] <= sweep.idcmax[i]) {
            result.iddlow = std::min(result.iddlow, sweep.idcmin[i]);
            result.iddtop = std::max(result.iddtop, sweep.idcmax[i]);
        }
    }
    int idtot = result.iddtop - result.iddlow + 1;
    if (kind >= 2 && idtot < 3) {
        result.iddtop += 1;
        if (idtot == 1) {
            result.iddlow -= 1;
        }
        idtot = 3;
        result.widened = true;
    }
    if (idtot > mdc) {
        result.iddlow = 1;
        result.iddtop = mdc;
        result.reset = true;
    }
    return result;
}

}  // namespace barracuda::swan::test
