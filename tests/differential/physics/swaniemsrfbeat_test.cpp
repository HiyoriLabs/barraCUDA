// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWANIEMSRFBEAT against the reference: the bound infragravity energy on
// rectangular grids of 1 to 8 by 1 to 4 points, with land points, dry points
// (at DEPMIN and below) and wet points after them, from short-wave pairs
// selected in SWANIEMNCALC's order. A direction with a sine of zero gives
// pairs without shear forcing; frequencies on multiples of a resolution of
// few bits give pairs exactly NTF steps apart; calm points, and points with
// a moment at its limit, take the mean frequency 10 rad/s. EBIG is allocated
// by the routine, or beforehand with more frequencies. Every west point is
// wet: otherwise SWAN reads undefined values. The grid has one point more
// than KGRPNT uses, so that the share SWAN adds after the last direction of
// the last point stays inside EBIG. On directional sectors of 45 to 90
// degrees, direction indices outside 1 to MDC take SWAN to other elements of
// EBIG.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "physics/swaniemsrfbeat.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"

// NOLINTNEXTLINE(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern "C" void __swaniem_MOD_swaniemsrfbeat(const float* hs, const float* ac2, const float* dep2,
                                             const float* spcdir, const float* spcsig,
                                             const int* kgrpnt);

namespace barracuda::swan {
namespace {

constexpr float kPi = 3.1415927F;
constexpr float kTwoPi = 6.2831855F;
constexpr float kDepmin = 0.05F;
constexpr float kLimit = 1.E-8F;
constexpr std::size_t kMaxComponents = 24;

struct Case {
    int mxc = 0;
    int myc = 0;
    int mcgrd = 0;
    int msc = 0;
    int mdc = 0;
    int nf = 0;
    int ntf = 0;
    float ddir = 0.F;
    float frintf = 0.F;
    float dfiem = 0.F;
    float dx = 0.F;
    std::vector<int> kgrpnt;
    std::vector<float> dep2;
    std::vector<float> hs;
    std::vector<float> spcdir;
    std::vector<float> spcsig;
    std::vector<float> ac2;
    std::vector<float> freq;
    std::vector<float> e0;
    std::vector<int> iwt;
    std::vector<int> itt;
    std::vector<int> iss;
    int ebig_columns = 0;  // the second extent of EBIG beforehand, if not 0
    std::vector<float> ebig;  // EBIG beforehand
};

std::size_t extent(int n) {
    return static_cast<std::size_t>(n);
}

float spectral_direction(int mdc) {
    return kTwoPi / static_cast<float>(mdc);
}

// SPCDIR of the directions DIR0 + (ID-1) DDIR, if no sine is within 1E-4 of
// one in magnitude, where Snel's law gives no angle.
std::optional<std::vector<float>> directions(int mdc, float ddir, float dir0) {
    std::vector<float> spcdir(extent(mdc) * 6);
    for (int id = 0; id < mdc; ++id) {
        const float dir = dir0 + (static_cast<float>(id) * ddir);
        const float cs = std::cos(dir);
        const float sn = std::sin(dir);
        if (std::abs(sn) >= 0.9999F) {
            return std::nullopt;
        }
        const std::array<float, 6> columns = {dir, cs, sn, cs * cs, cs * sn, sn * sn};
        for (std::size_t column = 0; column < columns.size(); ++column) {
            spcdir[extent(id) + (extent(mdc) * column)] = columns[column];
        }
    }
    return spcdir;
}

// The action density in one bin that gives a point the zeroth moment M0
// exactly, if one does.
std::optional<float> action_for(float m0, float s, float frintf, float ddir) {
    const auto moment = [&](float a) { return ((a * (s * s)) * frintf) * ddir; };
    float a = m0 / (((s * s) * frintf) * ddir);
    for (int step = 0; step < 64; ++step) {
        const float got = moment(a);
        if (got == m0) {
            return a;
        }
        a = std::nextafter(a, got < m0 ? std::numeric_limits<float>::infinity() : 0.F);
    }
    return std::nullopt;
}

// Puts all action of point IND in one bin, at the highest frequency at which
// it gives the zeroth moment M0 exactly: above the limit there, the first
// moment is below it for frequencies above 1 rad/s.
void one_bin(Case& c, int ind, float m0, std::mt19937& rng) {
    const std::size_t per_point = extent(c.mdc) * extent(c.msc);
    const std::size_t first = extent(ind - 1) * per_point;
    std::fill_n(c.ac2.begin() + static_cast<std::ptrdiff_t>(first), per_point, 0.F);
    std::uniform_int_distribution<int> direction(0, c.mdc - 1);
    for (int is = c.msc - 1; is >= 0; --is) {
        const std::optional<float> a = action_for(m0, c.spcsig[extent(is)], c.frintf, c.ddir);
        if (a) {
            c.ac2[first + extent(direction(rng)) + (extent(c.mdc) * extent(is))] = *a;
            return;
        }
    }
}

// The infragravity frequencies, FREQ(1) + (I-1) 2 pi DFIEM. Half of the
// time 2 pi DFIEM is a number of few bits and so are the frequencies, which
// makes their differences exact.
void infragravity_frequencies(Case& c, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    static constexpr std::array<float, 6> kSteps = {5.F / 128.F, 3.F / 64.F,   9.F / 128.F,
                                                    5.F / 64.F,  11.F / 128.F, 3.F / 32.F};
    float df = 0.F;
    float fmin = 0.25F + (0.45F * uniform(rng));
    if (std::bernoulli_distribution(0.5)(rng)) {
        df = kSteps[std::uniform_int_distribution<std::size_t>(0, kSteps.size() - 1)(rng)];
        c.dfiem = df / kTwoPi;
        for (int step = 0; step < 64 && kTwoPi * c.dfiem != df; ++step) {
            c.dfiem = std::nextafter(c.dfiem, kTwoPi * c.dfiem < df ? 1.F : 0.F);
        }
        fmin = std::round(fmin * 1024.F) / 1024.F;
    } else {
        c.dfiem = 0.005F + (0.015F * uniform(rng));
    }
    df = kTwoPi * c.dfiem;
    c.freq.resize(extent(c.nf));
    for (int i = 0; i < c.nf; ++i) {
        c.freq[extent(i)] = fmin + (static_cast<float>(i) * df);
    }
    c.ntf = static_cast<int>(std::ceil((c.freq[0] / kTwoPi) / c.dfiem));
}

// The short-wave components, in SWANIEMNCALC's order, and their numbers per
// frequency. Two components on a direction with a sine of zero, if there is
// one, make a pair without shear forcing.
void components(Case& c, bool zero_sine, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    const float p = std::min(1.F, 12.F / static_cast<float>(c.mdc * c.nf));
    for (int id = 1; id <= c.mdc; ++id) {
        for (int is = 1; is <= c.nf; ++is) {
            const bool forced = zero_sine && id == 1 && is <= 2;
            if ((forced || uniform(rng) < p) && c.iwt.size() < kMaxComponents) {
                c.iwt.push_back(is);
                c.itt.push_back(id);
            }
        }
    }
    if (c.iwt.empty()) {
        c.iwt.push_back(std::uniform_int_distribution<int>(1, c.nf)(rng));
        c.itt.push_back(std::uniform_int_distribution<int>(1, c.mdc)(rng));
    }
    for (int is = 1; is <= c.nf; ++is) {
        const auto n = std::count(c.iwt.begin(), c.iwt.end(), is);
        if (n > 0) {
            c.iss.push_back(static_cast<int>(n));
        }
    }
}

// Grid points numbered from 2 in random order and land points 1, but not on
// the west side; depths that decrease from the west point, which is wet, and
// dry points, wet points possibly after them.
void grid(Case& c, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    std::bernoulli_distribution land(0.15);
    c.kgrpnt.assign(extent(c.mxc) * extent(c.myc), 1);
    std::vector<std::size_t> sea;
    for (int iy = 0; iy < c.myc; ++iy) {
        for (int ix = 0; ix < c.mxc; ++ix) {
            if (ix == 0 || !land(rng)) {
                sea.push_back(extent(ix) + (extent(c.mxc) * extent(iy)));
            }
        }
    }
    std::vector<int> numbers(sea.size());
    std::iota(numbers.begin(), numbers.end(), 2);
    std::shuffle(numbers.begin(), numbers.end(), rng);
    for (std::size_t i = 0; i < sea.size(); ++i) {
        c.kgrpnt[sea[i]] = numbers[i];
    }
    c.mcgrd = static_cast<int>(sea.size()) + 2;

    // the land point and the unused last point
    c.dep2.assign(extent(c.mcgrd), 0.F);
    c.hs.assign(extent(c.mcgrd), 0.F);
    for (const std::size_t i : {std::size_t{0}, extent(c.mcgrd - 1)}) {
        c.dep2[i] = -1.F + (21.F * uniform(rng));
        c.hs[i] = 3.F * uniform(rng);
    }
    for (int iy = 0; iy < c.myc; ++iy) {
        float wet = 1.F + (19.F * uniform(rng));
        for (int ix = 0; ix < c.mxc; ++ix) {
            const int ind = c.kgrpnt[extent(ix) + (extent(c.mxc) * extent(iy))];
            if (ind == 1) {
                continue;
            }
            float& dep = c.dep2[extent(ind - 1)];
            const float kind = uniform(rng);
            if (ix == 0) {
                dep = wet;
            } else if (kind < 0.08F) {
                dep = kDepmin;
            } else if (kind < 0.16F) {
                dep = -1.F + ((1.F + kDepmin) * uniform(rng));
            } else if (kind < 0.2F) {
                dep = std::nextafter(kDepmin, 1.F);
            } else {
                wet = wet * (0.5F + (0.5F * uniform(rng)));
                dep = wet;
            }
            c.hs[extent(ind - 1)] =
                dep > kDepmin ? 0.05F + (2.95F * uniform(rng)) : 3.F * uniform(rng);
        }
    }
}

// A random case on the full circle, or on a directional sector of SECTOR
// radians around direction 0 if SECTOR is not 0.
Case random_case(std::mt19937& rng, int mxc, int myc, float sector = 0.F) {
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    Case c;
    c.mxc = mxc;
    c.myc = myc;
    c.msc = std::uniform_int_distribution<int>(1, 30)(rng);
    c.mdc = std::uniform_int_distribution<int>(1, 36)(rng);
    c.nf = std::uniform_int_distribution<int>(1, 30)(rng);
    c.frintf = 0.05F + (0.15F * uniform(rng));
    c.dx = 5.F + (45.F * uniform(rng));

    const float sfac = std::exp(c.frintf);
    c.spcsig.resize(extent(c.msc));
    c.spcsig[0] = 0.2F + (0.4F * uniform(rng));
    for (std::size_t is = 1; is < c.spcsig.size(); ++is) {
        c.spcsig[is] = c.spcsig[is - 1] * sfac;
    }

    c.ddir = sector != 0.F ? sector / static_cast<float>(c.mdc) : spectral_direction(c.mdc);
    float dir0 = 0.F;
    if (sector != 0.F) {
        dir0 = (-0.5F * sector) + (c.ddir * uniform(rng));
    } else {
        dir0 = (c.mdc % 4 != 0 && uniform(rng) < 0.25F) ? 0.F : c.ddir * uniform(rng);
    }
    std::optional<std::vector<float>> spcdir = directions(c.mdc, c.ddir, dir0);
    while (!spcdir) {
        dir0 = c.ddir * uniform(rng);
        spcdir = directions(c.mdc, c.ddir, dir0);
    }
    c.spcdir = *spcdir;

    infragravity_frequencies(c, rng);
    c.e0.resize(extent(c.mdc) * extent(c.nf));
    for (float& e : c.e0) {
        e = 0.01F + (0.99F * uniform(rng));
    }
    components(c, dir0 == 0.F && c.nf >= 2, rng);
    grid(c, rng);

    // spectra, with calm points and moments at their limit and just above
    const std::size_t per_point = extent(c.mdc) * extent(c.msc);
    c.ac2.resize(per_point * extent(c.mcgrd));
    for (float& a : c.ac2) {
        a = 0.01F * uniform(rng);
    }
    for (int ind = 2; ind <= c.mcgrd; ++ind) {
        const float kind = uniform(rng);
        if (kind < 0.06F) {
            std::fill_n(c.ac2.begin() + static_cast<std::ptrdiff_t>(extent(ind - 1) * per_point),
                        per_point, 0.F);
        } else if (kind < 0.12F) {
            one_bin(c, ind, kLimit, rng);
        } else if (kind < 0.18F) {
            one_bin(c, ind, std::nextafter(kLimit, 1.F), rng);
        }
    }

    if (std::bernoulli_distribution(0.5)(rng)) {
        c.ebig_columns = c.ntf + std::uniform_int_distribution<int>(0, 2)(rng);
        c.ebig.resize(extent(c.mdc) * extent(c.ebig_columns) * extent(c.mcgrd));
        for (float& e : c.ebig) {
            e = -5.F + (10.F * uniform(rng));
        }
    }
    return c;
}

// Runs the port and the reference, compares the module state after them,
// EBIG included, and counts the cases with bound energy.
void compare(const Case& c, int& energetic, float gamma = 0.73F) {
    model::Modules m{};
    auto& c3 = m.swcomm3;
    c3.mxc = c.mxc;
    c3.myc = c.myc;
    c3.mcgrd = c.mcgrd;
    c3.msc = c.msc;
    c3.mdc = c.mdc;
    c3.frintf = c.frintf;
    c3.ddir = c.ddir;
    c3.dx = c.dx;
    c3.grav = 9.81F;
    c3.pi = kPi;
    c3.pi2 = kTwoPi;
    c3.depmin = kDepmin;
    c3.pwind(17) = 1025.F;
    c3.psurf(2) = gamma;
    auto& iem = m.swaniem;
    iem.nf = c.nf;
    iem.ntf = c.ntf;
    iem.dfiem = c.dfiem;
    iem.nif = static_cast<int>(c.iwt.size());
    iem.nff = static_cast<int>(c.iss.size());
    using fortran::Bounds;
    iem.freq.allocate({Bounds(c.nf)});
    std::copy(c.freq.begin(), c.freq.end(), iem.freq.data());
    iem.e0.allocate({Bounds(c.mdc), Bounds(c.nf)});
    std::copy(c.e0.begin(), c.e0.end(), iem.e0.data());
    iem.iwt.allocate({Bounds(iem.nif)});
    std::copy(c.iwt.begin(), c.iwt.end(), iem.iwt.data());
    iem.itt.allocate({Bounds(iem.nif)});
    std::copy(c.itt.begin(), c.itt.end(), iem.itt.data());
    iem.iss.allocate({Bounds(iem.nff)});
    std::copy(c.iss.begin(), c.iss.end(), iem.iss.data());
    if (c.ebig_columns > 0) {
        iem.ebig.allocate({Bounds(c.mdc), Bounds(c.ebig_columns), Bounds(c.mcgrd)});
        std::copy(c.ebig.begin(), c.ebig.end(), iem.ebig.data());
    }
    differential::store(m);
    fortran::Io io;

    swaniemsrfbeat(m, io, c.hs.data(), c.ac2.data(), c.dep2.data(), c.spcdir.data(),
                   c.spcsig.data(), c.kgrpnt.data());
    __swaniem_MOD_swaniemsrfbeat(c.hs.data(), c.ac2.data(), c.dep2.data(), c.spcdir.data(),
                                 c.spcsig.data(), c.kgrpnt.data());

    const std::string where = "mxc " + std::to_string(c.mxc) + " myc " + std::to_string(c.myc) +
                              " mdc " + std::to_string(c.mdc) + " nf " + std::to_string(c.nf) +
                              " nif " + std::to_string(iem.nif);
    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty())
        << (differences.empty() ? "" : differences[0]) << ", " << where;
    const float* const ebig = iem.ebig.data();
    if (std::any_of(ebig, ebig + iem.ebig.size(), [](float e) { return e != 0.F; })) {
        ++energetic;
    }
}

TEST(SwanIemSrfbeat, Grids) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> columns(1, 8);
    std::uniform_int_distribution<int> rows(1, 4);
    int energetic = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const int mxc = columns(rng);
        const int myc = rows(rng);
        compare(random_case(rng, mxc, myc), energetic);
    }
    EXPECT_GE(energetic, 40);
}

// NaN component energies make the bound waves NaN, whose energy
// MAX(...,0.) drops, and a NaN breaker index makes QB NaN, which
// MAX(1.-Qb,0.01) keeps.
TEST(SwanIemSrfbeat, NaNs) {
    std::mt19937 rng(1045);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> columns(2, 8);
    std::uniform_int_distribution<int> rows(1, 4);
    int energetic = 0;
    for (int trial = 0; trial < 20; ++trial) {
        const int mxc = columns(rng);
        const int myc = rows(rng);
        Case c = random_case(rng, mxc, myc);
        if (trial % 2 == 0) {
            std::fill(c.e0.begin(), c.e0.end(), differential::kNaN);
            compare(c, energetic);
        } else {
            compare(c, energetic, differential::kNaN);
        }
    }
}

// Sectors of 45 to 90 degrees, on which bound waves at larger angles take
// direction indices outside 1 to MDC: SWAN adds their energy to other
// elements of EBIG, all inside it when EBIG holds three frequencies or more.
TEST(SwanIemSrfbeat, Sectors) {
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_int_distribution<int> columns(1, 8);
    std::uniform_int_distribution<int> rows(1, 4);
    std::uniform_real_distribution<float> uniform(0.F, 1.F);
    int energetic = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const int mxc = columns(rng);
        const int myc = rows(rng);
        const float sector = (0.25F * kPi) * (1.F + uniform(rng));
        const Case c = random_case(rng, mxc, myc, sector);
        if ((c.ebig_columns > 0 ? c.ebig_columns : c.ntf) >= 3) {
            compare(c, energetic);
        }
    }
    EXPECT_GE(energetic, 30);
}

}  // namespace
}  // namespace barracuda::swan
