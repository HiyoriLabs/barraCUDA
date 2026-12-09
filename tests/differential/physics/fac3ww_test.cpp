// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// FAC3WW against the reference: the frequency- and space-dependent data of
// the triad interactions. The cases cover:
// - ITRIAD 1 and 11 (LTA), 2 and 3 (SPB), 5 (DCTA) with TCOLL or not, and
//   0, 4 and 6, for which FAC3WW only clears QTRI2;
// - spectral grids of 4 to 40 frequencies: geometric as SWAN makes them,
//   jittered but for ITRIAD 5, whose interpolation needs a geometric grid,
//   and powers of 2, on which the differences and sums of two frequencies
//   are exactly the lowest and the highest, and the middle ratio exactly 2;
// - 1 to 5 points, at depths below, at and just above DEPMIN, shallow,
//   intermediate and deep, and for ITRIAD 5 depths at which KM*DEP is
//   exactly 6;
// - PTRIAD(1), (6) and (7) over their ranges, PTRIAD(2) integer or not, and
//   each of TCOEF's transfer functions, PTRIAD(10) 0 to 4;
// - QTRI1, QTRI2 and the offsets and weights of ITRIAD 1 and 11 holding junk
//   beforehand, QTRI1 of no size or holding junk for ITRIAD 1 and 11, and a
//   DEP(1) of NaN, which FAC3WW must not read.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "physics/fac3ww.hpp"
#include "physics_test.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"

extern "C" void fac3ww_(const float* dep, const float* spcsig);

namespace barracuda::swan {
namespace {

using physics_test::log_uniform;
using physics_test::uniform;

int uniform_int(std::mt19937& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

enum class Grid : std::uint8_t { kGeometric, kJittered, kPowersOfTwo };

// The first array of the port and of the reference that differed after any
// call, and the offsets and weights of ITRIAD 1 and 11 after every call.
struct Results {
    std::string array_difference;
    std::string module_difference;
    std::vector<float> port;
    std::vector<float> reference;
    std::vector<int> port_ints;
    std::vector<int> reference_ints;
};

// The frequencies of one call, with MSC and FRINTF to match.
std::vector<float> frequencies(model::Modules& m, std::mt19937& rng, Grid kind, int msc) {
    if (kind == Grid::kPowersOfTwo) {
        std::vector<float> spcsig = physics_test::spectral_grid(m, msc, 4).spcsig;
        for (std::size_t is = 0; is < spcsig.size(); ++is) {
            spcsig[is] = std::ldexp(0.25F, static_cast<int>(is));
        }
        m.swcomm3.frintf = math::log(2.F);
        return spcsig;
    }
    const float flow = log_uniform(rng, 0.02F, 0.1F);
    const float fhigh = log_uniform(rng, 0.3F, 2.F);
    std::vector<float> spcsig = physics_test::spectral_grid(m, msc, 4, flow, fhigh).spcsig;
    if (kind == Grid::kJittered) {
        const float sfac = math::exp(m.swcomm3.frintf);
        for (float& sig : spcsig) {
            sig *= math::pow(sfac, uniform(rng, -0.3F, 0.3F));
        }
    }
    return spcsig;
}

// A depth below, at or just above DEPMIN, shallow, intermediate or deep.
float depth(std::mt19937& rng, float depmin) {
    switch (uniform_int(rng, 0, 7)) {
        case 0:
            return uniform(rng, -10.F, depmin);
        case 1:
            return depmin;
        case 2:
            return std::nextafter(depmin, 1.F);
        case 3:
            return uniform(rng, depmin, 1.F);
        case 4:
        case 5:
            return log_uniform(rng, 1.F, 30.F);
        default:
            return log_uniform(rng, 30.F, 4000.F);
    }
}

// KM*DEP of FAC3WW for ITRIAD 5, frequencies is1 and is2 and depth dep, in
// the same order.
float km_dep(model::Modules& m, fortran::Io& io, const std::vector<float>& spcsig, std::size_t is1,
             std::size_t is2, float dep) {
    std::vector<float> k(spcsig.size());
    std::vector<float> cg(spcsig.size());
    std::vector<float> arr(spcsig.size());
    kscip1(m, io, m.swcomm3.msc, spcsig.data(), dep, k.data(), cg.data(), arr.data(), arr.data());
    const float sig3 = std::abs(spcsig[is2] - spcsig[is1]);
    const float isb = math::log(sig3 / spcsig[0]) / m.swcomm3.frintf;
    const auto is3 = static_cast<std::size_t>(isb);
    const float wis = isb - static_cast<float>(is3);
    const float k3 = (1.F - wis) * k[is3] + wis * k[is3 + 1];
    const float km = ((k[is1] + k[is2]) + k3) / 3.F;
    return km * dep;
}

// A depth at which KM*DEP of FAC3WW for ITRIAD 5 is exactly 6 for some pair
// of frequencies, or 0 if there is none near the one tried.
float depth_at_six(model::Modules& m, fortran::Io& io, std::mt19937& rng,
                   const std::vector<float>& spcsig) {
    const std::size_t is1 = static_cast<std::size_t>(uniform_int(rng, 1, m.swcomm3.msc - 1)) - 1;
    std::size_t is2 = is1 + 1;
    while (is2 < spcsig.size() && !(spcsig[is2] - spcsig[is1] > spcsig[0])) {
        ++is2;
    }
    if (is2 == spcsig.size()) {
        return 0.F;
    }
    float lo = 1.E-3F;
    float hi = 1.E4F;
    for (int i = 0; i < 60; ++i) {
        const float mid = std::sqrt(lo * hi);
        if (km_dep(m, io, spcsig, is1, is2, mid) < 6.F) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    float dep = lo;
    for (int i = 0; i < 200; ++i) {
        dep = std::nextafter(dep, 0.F);
    }
    for (int i = 0; i <= 400; ++i) {
        if (km_dep(m, io, spcsig, is1, is2, dep) == 6.F) {
            return dep;
        }
        dep = std::nextafter(dep, 1.E30F);
    }
    return 0.F;
}

// QTRI1 and QTRI2 as SWAN's main program allocates them for ITRIAD, holding
// junk, and junk offsets and weights.
void allocate(model::Modules& m, std::mt19937& rng) {
    const model::Swcomm3& c = m.swcomm3;
    model::MSnl3& t = m.m_snl3;
    const int msc = c.msc;
    int columns = 2;
    switch (c.itriad) {
        case 1:
        case 11:
            t.msc4d = msc;
            break;
        case 2:
        case 3:
            t.msc4d = msc * msc + msc * (msc - 1) / 2;
            columns = 4;
            break;
        case 5:
            t.msc4d = t.tcoll ? msc * (msc - 1) / 2 : msc * msc;
            break;
        default:
            t.msc4d = uniform_int(rng, 0, 3);
            break;
    }
    if (c.itriad == 1 || c.itriad == 11) {
        const int rows = uniform_int(rng, 0, 1) * 5;
        t.qtri1.allocate({rows, rows == 0 ? 0 : 2});
    } else if (c.itriad == 2 || c.itriad == 3 || c.itriad == 5) {
        t.qtri1.allocate({t.msc4d, 2});
    } else {
        t.qtri1.allocate({0, 0});
    }
    t.qtri2.allocate({t.msc4d, t.msc4d == 0 ? 0 : c.mcgrd, columns});
    std::span<float> qtri1(t.qtri1.data(), static_cast<std::size_t>(t.qtri1.size()));
    for (float& value : qtri1) {
        value = uniform(rng, -5.F, 5.F);
    }
    std::span<float> qtri2(t.qtri2.data(), static_cast<std::size_t>(t.qtri2.size()));
    for (float& value : qtri2) {
        value = uniform(rng, -5.F, 5.F);
    }
    for (fortran::Fixed<int, 3, 2>* ism : {&t.ism, &t.ism1}) {
        for (int& value : std::span<int>(ism->data(), fortran::Fixed<int, 3, 2>::kSize)) {
            value = uniform_int(rng, -50, 50);
        }
    }
    for (fortran::Fixed<int, 3>* isp : {&t.isp, &t.isp1}) {
        for (int& value : std::span<int>(isp->data(), fortran::Fixed<int, 3>::kSize)) {
            value = uniform_int(rng, -50, 50);
        }
    }
    for (fortran::Fixed<float, 3, 2>* wism : {&t.wism, &t.wism1}) {
        for (float& value : std::span<float>(wism->data(), fortran::Fixed<float, 3, 2>::kSize)) {
            value = uniform(rng, -5.F, 5.F);
        }
    }
    for (fortran::Fixed<float, 3>* wisp : {&t.wisp, &t.wisp1}) {
        for (float& value : std::span<float>(wisp->data(), fortran::Fixed<float, 3>::kSize)) {
            value = uniform(rng, -5.F, 5.F);
        }
    }
}

template <typename T, auto... E>
void append(std::vector<T>& to, const fortran::Fixed<T, E...>& from) {
    to.insert(to.end(), from.data(), from.data() + fortran::Fixed<T, E...>::kSize);
}

void check(model::Modules& m, fortran::Io& io, const std::vector<float>& dep,
           const std::vector<float>& spcsig, Results& r) {
    differential::store(m);
    fac3ww_(dep.data(), spcsig.data());
    fac3ww(m, io, dep.data(), spcsig.data());
    model::Modules after{};
    differential::load(after);

    const model::MSnl3& port = m.m_snl3;
    const model::MSnl3& reference = after.m_snl3;
    const std::string where = "ITRIAD " + std::to_string(m.swcomm3.itriad) + " MSC " +
                              std::to_string(m.swcomm3.msc) + " MCGRD " +
                              std::to_string(m.swcomm3.mcgrd) + ": ";
    const std::array<std::string, 2> arrays{
        differential::mismatches<float>(
            {port.qtri1.data(), static_cast<std::size_t>(port.qtri1.size())},
            {reference.qtri1.data(), static_cast<std::size_t>(reference.qtri1.size())}),
        differential::mismatches<float>(
            {port.qtri2.data(), static_cast<std::size_t>(port.qtri2.size())},
            {reference.qtri2.data(), static_cast<std::size_t>(reference.qtri2.size())})};
    for (std::size_t a = 0; a < arrays.size(); ++a) {
        if (!arrays.at(a).empty() && r.array_difference.empty()) {
            r.array_difference = where + (a == 0 ? "QTRI1: " : "QTRI2: ") + arrays.at(a);
        }
    }
    append(r.port, port.wisp);
    append(r.port, port.wisp1);
    append(r.port, port.wism);
    append(r.port, port.wism1);
    append(r.reference, reference.wisp);
    append(r.reference, reference.wisp1);
    append(r.reference, reference.wism);
    append(r.reference, reference.wism1);
    append(r.port_ints, port.isp);
    append(r.port_ints, port.isp1);
    append(r.port_ints, port.ism);
    append(r.port_ints, port.ism1);
    append(r.reference_ints, reference.isp);
    append(r.reference_ints, reference.isp1);
    append(r.reference_ints, reference.ism);
    append(r.reference_ints, reference.ism1);

    const std::vector<std::string> differences = differential::differences(m, after);
    if (!differences.empty() && r.module_difference.empty()) {
        r.module_difference = where + differences.front();
    }
}

TEST(Fac3ww, MatchesReference) {
    model::Modules m{};
    physics_test::set_constants(m);
    model::Swcomm3& c = m.swcomm3;
    fortran::Io io;
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Results r;
    int ties = 0;

    constexpr std::array<int, 9> kItriads{1, 11, 2, 3, 5, 5, 0, 4, 6};
    for (int sample = 0; sample < 540; ++sample) {
        c.itriad = kItriads.at(static_cast<std::size_t>(sample) % kItriads.size());
        m.m_snl3.tcoll = c.itriad == 5 ? sample % 9 == 4 : uniform(rng, 0.F, 1.F) < 0.5F;
        Grid kind = Grid::kGeometric;
        if (sample % 5 == 0) {
            kind = Grid::kPowersOfTwo;
        } else if (c.itriad != 5 && uniform(rng, 0.F, 1.F) < 0.3F) {
            kind = Grid::kJittered;
        }
        const int msc =
            kind == Grid::kPowersOfTwo ? uniform_int(rng, 4, 10) : uniform_int(rng, 4, 40);
        const std::vector<float> spcsig = frequencies(m, rng, kind, msc);
        c.mcgrd = uniform_int(rng, 1, 5);
        c.depmin = log_uniform(rng, 0.01F, 0.1F);
        std::vector<float> dep(static_cast<std::size_t>(c.mcgrd));
        dep[0] = std::numeric_limits<float>::quiet_NaN();
        for (std::size_t ip = 1; ip < dep.size(); ++ip) {
            dep[ip] = depth(rng, c.depmin);
        }
        if (c.itriad == 5 && c.mcgrd >= 2 && sample % 4 < 2) {
            const float six = depth_at_six(m, io, rng, spcsig);
            if (six > c.depmin) {
                dep[1] = six;
                ++ties;
            }
        }

        c.ptriad(1) = log_uniform(rng, 0.01F, 2.F);
        switch (sample % 4) {
            case 0:
                c.ptriad(2) = 4.F / 3.F;
                break;
            case 1:
                c.ptriad(2) = static_cast<float>(uniform_int(rng, 1, 2));
                break;
            default:
                c.ptriad(2) = uniform(rng, 0.F, 3.F);
                break;
        }
        c.ptriad(6) = uniform(rng, 0.F, 2.F);
        // In half of the samples, ITRIAD 2's among them, from half PTRIAD(6) to
        // 2.5 times it, so that KB at a dry point, where K is -1, takes either
        // sign, and with it a zero coefficient there.
        c.ptriad(7) =
            sample % 2 == 0 ? c.ptriad(6) * uniform(rng, 0.5F, 2.5F) : uniform(rng, -1.F, 0.5F);
        // TCOEF's transfer function: 1 to 4, or 0 for none, which makes every
        // coefficient zero.
        c.ptriad(10) = static_cast<float>(uniform_int(rng, 0, 4));
        allocate(m, rng);
        check(m, io, dep, spcsig, r);
    }
    EXPECT_EQ(r.array_difference, "");
    EXPECT_EQ(r.module_difference, "");
    EXPECT_EQ(differential::mismatches<float>(r.port, r.reference), "");
    EXPECT_EQ(differential::mismatches<int>(r.port_ints, r.reference_ints), "");
    EXPECT_GT(ties, 20);
}

}  // namespace
}  // namespace barracuda::swan
