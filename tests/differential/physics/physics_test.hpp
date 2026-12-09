#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Inputs shared by the source-term tests: SWAN's constants and spectral grid,
// set up as SWAN's main program and SSFILL set them, and JONSWAP-like action
// densities with noise.

#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <vector>

#include "fortran/array.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"

namespace barracuda::swan::physics_test {

// A value whose logarithm is uniform between log(lo) and log(hi).
inline float log_uniform(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> exponent(math::log10(lo), math::log10(hi));
    return math::pow(10.F, exponent(rng));
}

inline float uniform(std::mt19937& rng, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

// The constants SWINIT sets.
inline void set_constants(model::Modules& m) {
    m.swcomm3.grav = 9.81F;
    m.swcomm3.pi = 4.F * math::atan(1.F);
    m.swcomm3.pi2 = 2.F * m.swcomm3.pi;
    m.swcomm3.degrad = m.swcomm3.pi / 180.F;
    m.swcomm3.rho = 1025.F;
}

// SWAN's spectral grid: msc frequencies from flow to fhigh Hz and mdc
// directions over the full circle, or over [dir1, dir2) degrees for a
// sector, as SSFILL computes them. Also allocates and fills SIGPOW.
struct SpectralGrid {
    std::vector<float> spcsig;
    std::vector<float> spcdir;  // SPCDIR(MDC,6), column-major

    [[nodiscard]] fortran::ArrayView<const float, 2> dir() const {
        return {spcdir.data(), {static_cast<fortran::Index>(spcdir.size() / 6), 6}};
    }
    // SPCDIR(1,2) and SPCDIR(1,3) as SWAN passes them for ECOS and ESIN.
    [[nodiscard]] const float* ecos() const { return spcdir.data() + spcdir.size() / 6; }
    [[nodiscard]] const float* esin() const { return spcdir.data() + 2 * (spcdir.size() / 6); }
};

inline SpectralGrid spectral_grid(model::Modules& m, int msc, int mdc, float flow = 0.04F,
                                  float fhigh = 1.F, bool full_circle = true, float dir1 = 0.F,
                                  float dir2 = 360.F) {
    model::Swcomm3& c = m.swcomm3;
    c.msc = msc;
    c.mdc = mdc;
    c.slow = (2.F * c.pi) * flow;
    c.shig = (2.F * c.pi) * fhigh;
    c.fulcir = full_circle;
    if (full_circle) {
        c.spdir1 = 0.F;
        c.spdir2 = c.pi2;
        c.ddir = c.pi2 / static_cast<float>(mdc);
    } else {
        c.spdir1 = dir1 * c.degrad;
        c.spdir2 = dir2 * c.degrad;
        c.ddir = (c.spdir2 - c.spdir1) / static_cast<float>(mdc);
    }
    c.frintf = math::log(c.shig / c.slow) / static_cast<float>(msc - 1);
    const float sfac = math::exp(c.frintf);
    c.frinth = math::sqrt(sfac);

    SpectralGrid grid;
    grid.spcsig.resize(static_cast<std::size_t>(msc));
    grid.spcsig[0] = c.slow;
    for (std::size_t is = 1; is < grid.spcsig.size(); ++is) {
        grid.spcsig[is] = grid.spcsig[is - 1] * sfac;
    }
    m.m_wcap.sigpow.allocate({msc, 6});
    for (int is = 1; is <= msc; ++is) {
        const float sig = grid.spcsig[static_cast<std::size_t>(is - 1)];
        m.m_wcap.sigpow(is, 1) = sig;
        m.m_wcap.sigpow(is, 2) = sig * sig;
        for (int k = 3; k <= 6; ++k) {
            m.m_wcap.sigpow(is, k) = sig * m.m_wcap.sigpow(is, k - 1);
        }
    }

    grid.spcdir.resize(static_cast<std::size_t>(mdc) * 6);
    const fortran::ArrayView<float, 2> spcdir(grid.spcdir.data(), {mdc, 6});
    for (int id = 1; id <= mdc; ++id) {
        spcdir(id, 1) = c.spdir1 + static_cast<float>(id - 1) * c.ddir;
        spcdir(id, 2) = math::cos(spcdir(id, 1));
        spcdir(id, 3) = math::sin(spcdir(id, 1));
        spcdir(id, 4) = spcdir(id, 2) * spcdir(id, 2);
        spcdir(id, 5) = spcdir(id, 2) * spcdir(id, 3);
        spcdir(id, 6) = spcdir(id, 3) * spcdir(id, 3);
    }
    return grid;
}

// Sea state of one grid point: significant wave height hs (m), peak
// frequency fp (Hz), mean direction dir (radians) and cos**spread spreading.
struct SeaState {
    float hs = 1.F;
    float fp = 0.1F;
    float dir = 0.F;
    float spread = 4.F;
    float gamma = 3.3F;
};

// Action densities AC2(MDC,MSC) of a JONSWAP spectrum with sea state s,
// scaled to Hs, each value multiplied by 1 + noise * U(-1, 1).
inline std::vector<float> jonswap(const model::Modules& m, const SpectralGrid& grid,
                                  const SeaState& s, std::mt19937& rng, float noise = 0.1F) {
    const int mdc = m.swcomm3.mdc;
    const int msc = m.swcomm3.msc;
    const fortran::ArrayView<const float, 2> spcdir = grid.dir();
    std::vector<double> e(static_cast<std::size_t>(mdc) * static_cast<std::size_t>(msc));
    double total = 0.;
    const double pi2 = 2. * 3.14159265358979323846;
    for (int is = 1; is <= msc; ++is) {
        const auto sig = static_cast<double>(grid.spcsig[static_cast<std::size_t>(is - 1)]);
        const double f = sig / pi2;
        const auto fp = static_cast<double>(s.fp);
        const double width = f <= fp ? 0.07 : 0.09;
        const double ratio = (f - fp) / (width * fp);
        const double peak = math::pow(static_cast<double>(s.gamma), std::exp(-0.5 * ratio * ratio));
        const double ef = math::pow(f, -5.) * std::exp(-1.25 * math::pow(fp / f, 4.)) * peak;
        for (int id = 1; id <= mdc; ++id) {
            const double c =
                math::cos(static_cast<double>(spcdir(id, 1)) - static_cast<double>(s.dir));
            const double d = c > 0. ? math::pow(c, static_cast<double>(s.spread)) : 0.;
            const double value = (ef * d) / sig;
            e[static_cast<std::size_t>((is - 1) * mdc + (id - 1))] = value;
            total += value * sig * sig;
        }
    }
    // Scale so that 4*sqrt(m0) = Hs, with m0 the sum of N*sig*dsig*dtheta.
    const double m0 =
        (total * static_cast<double>(m.swcomm3.frintf)) * static_cast<double>(m.swcomm3.ddir);
    const auto hs = static_cast<double>(s.hs);
    const double scale = m0 > 0. ? ((hs * hs) / 16.) / m0 : 0.;
    std::uniform_real_distribution<float> u(-1.F, 1.F);
    std::vector<float> ac2(e.size());
    for (std::size_t i = 0; i < e.size(); ++i) {
        ac2[i] = static_cast<float>(e[i] * scale) * (1.F + noise * u(rng));
    }
    return ac2;
}

// A grid of mcgrd points with KCGRD(1..3) = 2, 3, 4: the point and its two
// upwave neighbours, point 1 being SWAN's dummy point.
inline void set_points(model::Modules& m, int mcgrd) {
    m.swcomm3.mcgrd = mcgrd;
    m.swcomm3.kcgrd(1) = 2;
    m.swcomm3.kcgrd(2) = 3;
    m.swcomm3.kcgrd(3) = 4;
}

// The wave-supported stress SURF_ROUGH_ECMWF computes from s_in, in double:
// enough to scale s_in to a chosen share of the total stress.
inline double wave_stress(const model::Modules& m, const std::vector<float>& s_in,
                          const std::vector<float>& spcsig, const std::vector<float>& kwave) {
    const model::Swcomm3& c = m.swcomm3;
    const fortran::ArrayView<const float, 2> s(s_in.data(), {c.mdc, c.msc});
    const auto frintf = static_cast<double>(c.frintf);
    const double frat = frintf + 1.;
    const auto sig_last = static_cast<double>(spcsig.back());
    double total = 0.;
    for (int id = 1; id <= c.mdc; ++id) {
        for (int is = 1; is <= c.msc; ++is) {
            const auto sig = static_cast<double>(spcsig[static_cast<std::size_t>(is - 1)]);
            const auto k = static_cast<double>(kwave[static_cast<std::size_t>(is - 1)]);
            total += static_cast<double>(s(id, is)) * k * sig * frintf;
        }
        double sig = sig_last;
        const auto rdfsin_last = static_cast<double>(c.rdfsin(c.msc));
        for (int is = c.msc + 1; sig / (2. * 3.141517) <= 10.; ++is) {
            sig *= frat;
            const double ratio = sig_last / sig;
            const double tail = static_cast<double>(s(id, c.msc)) / rdfsin_last * ratio * ratio *
                                ratio * static_cast<double>(c.rdfsin(is));
            total += tail * (sig * 0.102) * sig * (sig * frintf);
        }
    }
    return 1025. * 9.81 * total * static_cast<double>(c.ddir);
}

// A LOGICAL array: bool for the port, and gfortran's default LOGICAL, 0 or
// 1, for the reference.
class Logicals {
public:
    explicit Logicals(std::size_t size)
        : port_(std::make_unique<bool[]>(size)), reference_(size), size_(size) {}

    void set(std::size_t i, bool value) {
        port_[i] = value;
        reference_[i] = value ? 1 : 0;
    }
    [[nodiscard]] bool* port() { return port_.get(); }
    [[nodiscard]] int* reference() { return reference_.data(); }
    // The port's values as LOGICALs, to compare with the reference's.
    [[nodiscard]] std::vector<int> port_values() const {
        std::vector<int> values(size_);
        for (std::size_t i = 0; i < size_; ++i) {
            values[i] = port_[i] ? 1 : 0;
        }
        return values;
    }
    [[nodiscard]] const std::vector<int>& reference_values() const { return reference_; }

private:
    std::unique_ptr<bool[]> port_;
    std::vector<int> reference_;
    std::size_t size_;
};

}  // namespace barracuda::swan::physics_test
