// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// PLTSRC against the reference: the source terms at the test points written
// to the PAR, S1D and S2D files, each on or off, on a regular grid and an
// unstructured one (OPTG 5), with SWAN's planes for swell dissipation shared
// with the wind's (JPSWEL 1), as SWINIT sets them, and apart (12), with the
// quadruplets semi-implicit (IQUAD 1) and not, at wet points, a calm one
// that gets exception values and a dry one that gets NODATA; twice in a
// row, so the second call starts from the planes the first cleared; and
// with the trace. The planes after the calls and the module state, IPTST,
// LXDMP and LYDMP among it, are compared too.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/pltsrc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void pltsrc_(float* plwnds, float* plwndd, float* plwcap, float* plbtfr, float* plwbrk,
                        float* plnl4s, float* plnl4d, float* pltri, float* plvegt, float* plturb,
                        float* plmud, float* plice, float* plbrag, float* plqcs, float* plswel,
                        const float* ac2, const float* spcsig, const float* dep2, const int* xytst,
                        const int* kgrpnt);

namespace barracuda::swan {
namespace {

constexpr int kMxc = 5;
constexpr int kMyc = 4;

struct Case {
    bool par = true;
    bool s1d = true;
    bool s2d = true;
    int optg = 1;
    int jpswel = 1;
    int iquad = 2;
    bool trace = false;
    int calls = 1;
};

std::string compare(const std::string& name, const Case& c, std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    constexpr int mdc = 12;
    constexpr int msc = 9;
    constexpr int nptst = 4;
    constexpr int mtsvar = 15;
    const int mcgrd = c.optg == 5 ? 14 : (kMxc * kMyc) + 1;

    // The grid's points: on a regular grid point 1 is SWAN's dummy point, of
    // depth 0. The test points: wet ones, a dry one and a calm one.
    std::vector<int> kgrpnt(static_cast<std::size_t>(kMxc * kMyc));
    for (std::size_t k = 0; k < kgrpnt.size(); ++k) {
        kgrpnt[k] = static_cast<int>(k) + 2;
    }
    std::vector<float> dep2(static_cast<std::size_t>(mcgrd));
    for (float& d : dep2) {
        d = 0.5F + (30.F * unit(rng));
    }
    std::vector<int> xytst;
    std::vector<int> index;
    if (c.optg == 5) {
        xytst = {3, 7, 11, 2};
        index = xytst;
    } else {
        xytst = {1, 1, 4, 2, 2, 3, 5, 4};
        for (std::size_t ip = 0; ip < nptst; ++ip) {
            const int ix = xytst[2 * ip];
            const int iy = xytst[(2 * ip) + 1];
            index.push_back(kgrpnt[static_cast<std::size_t>(ix - 1) +
                                   (static_cast<std::size_t>(iy - 1) * kMxc)]);
        }
    }
    const int dry = index[1];
    const int calm = index[2];
    dep2[static_cast<std::size_t>(dry - 1)] = -1.F;

    std::vector<float> spcsig(msc);
    for (int is = 0; is < msc; ++is) {
        spcsig[static_cast<std::size_t>(is)] = 0.3F * std::pow(1.25F, static_cast<float>(is));
    }
    std::vector<float> ac2(static_cast<std::size_t>(mdc * msc * mcgrd));
    for (std::size_t k = 0; k < ac2.size(); ++k) {
        const auto ip = static_cast<int>(k / (static_cast<std::size_t>(mdc) * msc)) + 1;
        ac2[k] = ip == calm ? 0.F : 0.01F * unit(rng);
    }
    // SWTSDA (MDC, MSC, NPTST, MTSVAR): the source terms of both signs.
    std::vector<float> swtsda(static_cast<std::size_t>(mdc * msc * nptst * mtsvar));
    for (float& s : swtsda) {
        s = (2.F * unit(rng)) - 1.F;
    }
    std::vector<float> swtsda_ref = swtsda;
    std::vector<float> swtsda_port = swtsda;

    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    differential::sides::Case sides;
    sides.setup = [&] {
        m = differential::sides::swan_defaults();
        auto& c3 = m.swcomm3;
        auto& c4 = m.swcomm4;
        c3.mdc = mdc;
        c3.msc = msc;
        c3.mcgrd = mcgrd;
        c3.mxc = c.optg == 5 ? mcgrd : kMxc;
        c3.myc = c.optg == 5 ? 1 : kMyc;
        c3.frintf = 0.25F;
        c3.ddir = 0.5235988F;
        c3.pi2 = 6.2831855F;
        c3.iquad = c.iquad;
        c3.jpswel = c.jpswel;
        m.swcomm2.optg = c.optg;
        c4.nptst = nptst;
        c4.iptst = 7;
        c4.ifpar = c.par ? 51 : 0;
        c4.ifs1d = c.s1d ? 52 : 0;
        c4.ifs2d = c.s2d ? 53 : 0;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 3 : 0;
    };
    const auto planes = [&](std::vector<float>& s, const model::Swcomm3& c3) {
        const auto at = [&](int jp) {
            return &s[static_cast<std::size_t>(mdc) * msc * nptst *
                      static_cast<std::size_t>(jp - 1)];
        };
        return std::vector<float*>{at(c3.jpwnds), at(c3.jpwndd), at(c3.jpwcap), at(c3.jpbtfr),
                                   at(c3.jpwbrk), at(c3.jp4s),   at(c3.jp4d),   at(c3.jptri),
                                   at(c3.jpvegt), at(c3.jpturb), at(c3.jpmud),  at(c3.jpice),
                                   at(c3.jpbrag), at(c3.jpqcs),  at(c3.jpswel)};
    };
    sides.reference = [&] {
        differential::store(m);
        const std::vector<float*> p = planes(swtsda_ref, m.swcomm3);
        for (int call = 0; call < c.calls; ++call) {
            pltsrc_(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12],
                    p[13], p[14], ac2.data(), spcsig.data(), dep2.data(), xytst.data(),
                    kgrpnt.data());
        }
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        port_after = m;
        const std::vector<float*> p = planes(swtsda_port, port_after.swcomm3);
        for (int call = 0; call < c.calls; ++call) {
            pltsrc(port_after, io, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                   p[10], p[11], p[12], p[13], p[14], ac2.data(), spcsig.data(), dep2.data(),
                   xytst.data(), kgrpnt.data());
        }
    };
    sides.differences = [&] {
        return differential::mismatches<float>(swtsda_port, swtsda_ref) +
               differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(Pltsrc, MatchesReference) {
    std::mt19937 rng(77);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::pair<std::string, Case>> cases = {
        {"every file", {.trace = true}},
        {"swell apart, semi-implicit quadruplets", {.s1d = false, .jpswel = 12, .iquad = 1}},
        {"unstructured", {.par = false, .s2d = false, .optg = 5}},
        {"unstructured, every file, swell apart", {.optg = 5, .jpswel = 12, .iquad = 1}},
        {"twice", {.calls = 2}},
        {"no file", {.par = false, .s1d = false, .s2d = false}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare(name, c, rng), "") << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
