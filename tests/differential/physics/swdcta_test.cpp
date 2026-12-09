// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWDCTA against the reference: the collinear triad source term of one
// sweep. The cases cover:
// - spectral grids of 4 to 40 frequencies and 4 to 72 directions, with the
//   interpolation weights FAC3WW works out and random coupling coefficients;
// - Ursell numbers below, at and above PTRIAD(5), and NaN;
// - sweeps over the full circle and over part of it, wrapped or not, from
//   1-MDC on, empty, or more than once around;
// - each frequency's directions within the sweep, beyond it, fewer or none,
//   and ISSTOP below MSC;
// - spectra with empty sectors, empty frequencies, signed zeros, negative
//   densities and densities at and below the 1.E-18 floor of the divisor;
// - biphases of either sign and zeros of either sign, so that the term is
//   zero of either sign, and matrices holding -0;
// - TESTFL, which stores the net term in PLTRI;
// - a grid of powers of 2, on which the difference of the lowest two
//   frequencies is exactly the lowest, with weights and coefficients for the
//   pairs SWDCTA must skip, and indices QTL1(:,2) with fractions to truncate.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "physics/swdcta.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void swdcta_(const float* ac2, const float* dep2, const float* cgo, const float* spcsig,
                        float* imatra, float* imatda, float* redc0, float* redc1, const int* iddlow,
                        const int* iddtop, const int* isstop, const int* idcmin, const int* idcmax,
                        const float* sigm, float* pltri, const float* ursell, const float* biphas,
                        const float* qtl1, const float* qtl2);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

int uniform_int(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

// What the arrays hold before SWDCTA sets or adds to them.
float initial(std::mt19937& rng) {
    const float u = uniform(rng, 0.F, 1.F);
    if (u < 0.05F) {
        return 0.F;
    }
    if (u < 0.1F) {
        return -0.F;
    }
    return uniform(rng, -10.F, 10.F);
}

// The arrays SWDCTA adds to or sets.
struct Arrays {
    std::vector<float> imatra;
    std::vector<float> imatda;
    std::vector<float> redc0;
    std::vector<float> redc1;
    std::vector<float> pltri;

    std::array<std::vector<float>*, 5> each() { return {&imatra, &imatda, &redc0, &redc1, &pltri}; }
};

constexpr std::array<const char*, 5> kNames{"IMATRA", "IMATDA", "REDC0", "REDC1", "PLTRI"};

// The directions of a sweep, IDDLOW..IDDTOP.
std::array<int, 2> sweep(std::mt19937& rng, int sample, int mdc) {
    const int length = uniform_int(rng, 1, mdc);
    switch (sample % 6) {
        case 0:
        case 1:
            return {1, mdc};
        case 2: {
            const int iddlow = uniform_int(rng, 1 - mdc, mdc);
            return {iddlow, iddlow + length - 1};
        }
        case 3:
            return {1 - mdc, 1 - mdc + length - 1};
        case 4: {
            const int iddlow = uniform_int(rng, 1 - mdc, 1);
            return {iddlow, iddlow - 1};
        }
        default: {
            const int iddlow = uniform_int(rng, 1 - mdc, 1);
            return {iddlow, iddlow + mdc + uniform_int(rng, 0, mdc)};
        }
    }
}

void check_grid(int msc, int mdc, float flow, float fhigh, int samples,
                bool powers_of_two = false) {
    model::Modules m{};
    physics_test::set_constants(m);
    const int mcgrd = 4;
    physics_test::set_points(m, mcgrd);
    physics_test::SpectralGrid grid = physics_test::spectral_grid(m, msc, mdc, flow, fhigh);
    model::Swcomm3& c = m.swcomm3;
    if (powers_of_two) {
        for (std::size_t is = 0; is < grid.spcsig.size(); ++is) {
            grid.spcsig[is] = std::ldexp(0.25F, static_cast<int>(is));
        }
        c.frintf = math::log(2.F);
    }
    c.itriad = 5;
    m.m_snl3.tcoll = true;
    m.m_snl3.msc4d = msc * (msc - 1) / 2;
    m.swcomm4.nptst = 3;
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const auto bins = static_cast<std::size_t>(mdc);
    const auto nmsc = static_cast<std::size_t>(msc);
    const std::size_t spectrum = bins * nmsc;
    const auto k1 = static_cast<std::size_t>(c.kcgrd(1) - 1);
    const auto msc4d = static_cast<std::size_t>(m.m_snl3.msc4d);

    // FAC3WW's interpolation weights of the difference frequencies, which
    // depend on the grid only. On the grid of powers of 2, the pairs that do
    // not interact get weights too, and the indices fractions.
    std::vector<float> qtl1(msc4d * 2, 0.F);
    std::vector<bool> interacts(msc4d, false);
    std::size_t j = 0;
    for (std::size_t is1 = 0; is1 < nmsc; ++is1) {
        for (std::size_t is2 = is1 + 1; is2 < nmsc; ++is2) {
            const float sig3 = grid.spcsig[is2] - grid.spcsig[is1];
            if (sig3 > grid.spcsig[0]) {
                const float isb = math::log(sig3 / grid.spcsig[0]) / c.frintf;
                const int is3 = static_cast<int>(isb);
                ASSERT_LT(is3 + 2, msc + 1);
                qtl1[j] = isb - static_cast<float>(is3);
                qtl1[msc4d + j] = static_cast<float>(is3 + 1);
                interacts[j] = true;
            } else if (powers_of_two) {
                qtl1[j] = uniform(rng, 0.F, 1.F);
                qtl1[msc4d + j] = static_cast<float>(uniform_int(rng, 1, msc - 1));
            }
            if (powers_of_two) {
                qtl1[msc4d + j] += uniform(rng, 0.F, 0.99F);
            }
            ++j;
        }
    }

    std::vector<float> pool(1U << 16U);
    for (float& value : pool) {
        value = initial(rng);
    }

    Arrays port_all;
    Arrays reference_all;
    std::string module_difference;
    for (int sample = 0; sample < samples; ++sample) {
        c.ptriad(1) = sample % 4 == 0 ? 0.05F : log_uniform(rng, 0.01F, 2.F);
        c.ptriad(2) = sample % 4 == 0 ? 4.F / 3.F : uniform(rng, 0.F, 3.F);
        c.ptriad(5) = sample % 4 == 0 ? 0.01F : log_uniform(rng, 0.001F, 1.F);
        m.swcomm4.testfl = sample % 3 == 1;
        m.swcomm4.iptst = 1 + (sample / 3) % m.swcomm4.nptst;
        differential::store(m);

        std::vector<float> ursell(static_cast<std::size_t>(mcgrd));
        std::vector<float> biphas(static_cast<std::size_t>(mcgrd));
        std::vector<float> dep2(static_cast<std::size_t>(mcgrd));
        for (std::size_t ip = 0; ip < ursell.size(); ++ip) {
            ursell[ip] = log_uniform(rng, 0.0001F, 10.F);
            biphas[ip] = uniform(rng, -3.F, 1.F);
            dep2[ip] = log_uniform(rng, 0.1F, 100.F);
        }
        switch (sample % 9) {
            case 1:
                ursell[k1] = 0.5F * c.ptriad(5);
                break;
            case 4:
                ursell[k1] = c.ptriad(5);
                break;
            case 7:
                ursell[k1] = std::numeric_limits<float>::quiet_NaN();
                break;
            default:
                break;
        }
        if (sample % 8 == 3) {
            biphas[k1] = sample % 16 == 3 ? 0.F : -0.F;
        }
        const float sigm = log_uniform(rng, 0.8F * grid.spcsig.front(), grid.spcsig.back());

        const std::array<int, 2> directions = sweep(rng, sample, mdc);
        const int iddlow = directions[0];
        const int iddtop = directions[1];
        std::vector<int> idcmin(nmsc);
        std::vector<int> idcmax(nmsc);
        for (std::size_t is = 0; is < nmsc; ++is) {
            int lo = iddlow;
            int hi = iddtop;
            switch (uniform_int(rng, 0, 9)) {
                case 0:
                    lo += uniform_int(rng, 0, 3);
                    hi -= uniform_int(rng, 0, 3);
                    break;
                case 1:
                    lo -= uniform_int(rng, 0, mdc);
                    hi += uniform_int(rng, 0, mdc);
                    break;
                case 2:
                    hi = lo - 1;
                    break;
                default:
                    break;
            }
            idcmin[is] = std::max(lo, 1 - mdc);
            idcmax[is] = hi;
        }
        const int isstop = sample % 5 == 0 ? uniform_int(rng, 0, msc - 1) : msc;

        // The coupling coefficients, zero where the pair does not interact.
        std::vector<float> qtl2(msc4d * 2, 0.F);
        for (std::size_t i = 0; i < msc4d; ++i) {
            if (interacts[i] || powers_of_two) {
                qtl2[i] = log_uniform(rng, 0.001F, 10.F);
                qtl2[msc4d + i] = log_uniform(rng, 0.001F, 10.F);
            }
        }
        std::vector<float> cgo(nmsc * model::Swcomm3::micmax);
        for (float& value : cgo) {
            value = uniform(rng, 0.5F, 20.F);
        }

        // The spectrum at KCGRD(1), among others SWDCTA must not read.
        std::vector<float> ac2(spectrum * static_cast<std::size_t>(mcgrd));
        for (float& value : ac2) {
            value = uniform(rng, 0.F, 1.F);
        }
        physics_test::SeaState s;
        s.hs = log_uniform(rng, 0.05F, 8.F);
        s.fp = log_uniform(rng, 0.8F * flow, 0.9F * fhigh);
        s.dir = uniform(rng, 0.F, c.pi2);
        s.spread = log_uniform(rng, 1.F, 40.F);
        std::vector<float> point = physics_test::jonswap(m, grid, s, rng);
        if (sample % 7 == 2) {
            const int first = uniform_int(rng, 0, mdc - 1);
            const int count = uniform_int(rng, 1, mdc);
            for (std::size_t is = 0; is < nmsc; ++is) {
                for (int i = 0; i < count; ++i) {
                    point[is * bins + static_cast<std::size_t>((first + i) % mdc)] = 0.F;
                }
            }
        }
        if (sample % 7 == 4) {
            for (std::size_t is = 0; is < nmsc; ++is) {
                if (uniform(rng, 0.F, 1.F) < 0.3F) {
                    std::fill_n(point.begin() + static_cast<std::ptrdiff_t>(is * bins), bins, 0.F);
                }
            }
        }
        if (sample % 13 == 6) {
            std::fill(point.begin(), point.end(), 0.F);
        }
        if (sample % 10 == 5) {
            for (float& value : point) {
                const float u = uniform(rng, 0.F, 1.F);
                if (u < 0.1F) {
                    value = -value;
                } else if (u < 0.2F) {
                    value = 1.E-18F;
                } else if (u < 0.3F) {
                    value = log_uniform(rng, 1.E-25F, 1.E-15F);
                }
            }
        }
        for (float& value : point) {
            if (value == 0.F && uniform(rng, 0.F, 1.F) < 0.3F) {
                value = -0.F;
            }
        }
        std::copy(point.begin(), point.end(),
                  ac2.begin() + static_cast<std::ptrdiff_t>(spectrum * k1));

        Arrays port;
        port.imatra.resize(spectrum);
        port.imatda.resize(spectrum);
        port.redc0.resize(spectrum * model::Swcomm3::mreds);
        port.redc1.resize(spectrum * model::Swcomm3::mreds);
        port.pltri.resize(spectrum * static_cast<std::size_t>(m.swcomm4.nptst));
        auto next = static_cast<std::size_t>(rng());
        for (std::vector<float>* array : port.each()) {
            for (float& value : *array) {
                value = pool[next++ % pool.size()];
            }
        }
        Arrays reference = port;

        swdcta(m, io, ac2.data(), dep2.data(), cgo.data(), grid.spcsig.data(), port.imatra.data(),
               port.imatda.data(), port.redc0.data(), port.redc1.data(), iddlow, iddtop, isstop,
               idcmin.data(), idcmax.data(), sigm, port.pltri.data(), ursell.data(), biphas.data(),
               qtl1.data(), qtl2.data());
        swdcta_(ac2.data(), dep2.data(), cgo.data(), grid.spcsig.data(), reference.imatra.data(),
                reference.imatda.data(), reference.redc0.data(), reference.redc1.data(), &iddlow,
                &iddtop, &isstop, idcmin.data(), idcmax.data(), &sigm, reference.pltri.data(),
                ursell.data(), biphas.data(), qtl1.data(), qtl2.data());
        for (std::size_t a = 0; a < kNames.size(); ++a) {
            std::vector<float>& to_port = *port_all.each().at(a);
            std::vector<float>& to_reference = *reference_all.each().at(a);
            const std::vector<float>& from_port = *port.each().at(a);
            const std::vector<float>& from_reference = *reference.each().at(a);
            to_port.insert(to_port.end(), from_port.begin(), from_port.end());
            to_reference.insert(to_reference.end(), from_reference.begin(), from_reference.end());
        }

        model::Modules after{};
        differential::load(after);
        const std::vector<std::string> differences = differential::differences(m, after);
        if (!differences.empty() && module_difference.empty()) {
            module_difference = differences.front();
        }
    }
    for (std::size_t a = 0; a < kNames.size(); ++a) {
        EXPECT_EQ(
            differential::mismatches<float>(*port_all.each().at(a), *reference_all.each().at(a)),
            "")
            << kNames.at(a) << ", MSC " << msc << " MDC " << mdc;
    }
    EXPECT_EQ(module_difference, "");
}

TEST(Swdcta, MatchesReference) {
    check_grid(32, 36, 0.04F, 1.F, 300);
    check_grid(24, 72, 0.05F, 0.8F, 150);
    check_grid(10, 8, 0.05F, 0.6F, 300);
    check_grid(40, 18, 0.03F, 2.F, 200);
    check_grid(4, 4, 0.05F, 0.5F, 200);
    check_grid(8, 12, 0.04F, 5.F, 200, true);
}

}  // namespace
}  // namespace barracuda::swan
