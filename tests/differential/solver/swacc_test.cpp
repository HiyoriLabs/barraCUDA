// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWACC against the reference, over the points of a sweep: at each point in
// turn the bins of the sweep, up to frequencies from the first to the last,
// in sectors that wrap round the circle, every direction or none, into norms
// that start as SwanCompUnstruc starts them, at -9999, or where earlier
// points left them: bins that have converged exactly, changes of a relative
// 1.E-7 and large ones, densities of either sign and zero, with large values
// outside the bins of the sweep, which must not count; densities and
// changes about 1.E-20, the threshold of SwanCompUnstruc's stopping
// criterion, down to subnormal numbers; points that come back with other
// bins; a NaN, which never replaces a norm; and the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/swacc.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/sides.hpp"

extern "C" void swacc_(const float* ac2, const float* ac2old, float* acnrms, const int* isstop,
                       const int* idcmin, const int* idcmax);

namespace barracuda::swan {
namespace {

constexpr int mcgrd = 7;

// A call of SWACC at grid point KCGRD(1).
struct Point {
    int kcgrd = 0;
    int isstop = 0;
    std::vector<int> idcmin{};
    std::vector<int> idcmax{};
    // The densities before the solver, (mdc, msc).
    std::vector<float> ac2old{};
};

// The points of a sweep, and the densities at every point.
struct Points {
    int mdc = 0;
    int msc = 0;
    std::vector<float> ac2{};  // (mdc, msc, mcgrd)
    std::vector<Point> points{};
};

std::size_t bins(const Points& s) {
    return static_cast<std::size_t>(s.mdc) * static_cast<std::size_t>(s.msc);
}

// The directions of each frequency, as SwanSweepSel sets them: none (9 to
// -9), all, or a sector, which may wrap below the first direction.
void sectors(Point& p, int mdc, int msc, std::mt19937& rng) {
    std::uniform_int_distribution<int> kind(0, 7);
    p.idcmin.assign(static_cast<std::size_t>(msc), 0);
    p.idcmax.assign(static_cast<std::size_t>(msc), 0);
    for (std::size_t is = 0; is < p.idcmin.size(); ++is) {
        const int k = kind(rng);
        if (k == 0) {
            p.idcmin[is] = 9;
            p.idcmax[is] = -9;
        } else if (k == 1) {
            p.idcmin[is] = 1;
            p.idcmax[is] = mdc;
        } else {
            const int lo = std::uniform_int_distribution<int>(2 - mdc, mdc)(rng);
            const int hi = std::uniform_int_distribution<int>(std::max(lo, 1),
                                                              std::min(lo + mdc - 1, mdc))(rng);
            p.idcmin[is] = lo;
            p.idcmax[is] = hi;
        }
    }
}

// Whether each bin, (mdc, msc), is in the sweep at point p.
std::vector<int> in_sweep(const Point& p, int mdc, int msc) {
    const auto ndir = static_cast<std::size_t>(mdc);
    std::vector<int> marks(ndir * static_cast<std::size_t>(msc), 0);
    for (int is = 1; is <= p.isstop; ++is) {
        const auto k = static_cast<std::size_t>(is - 1);
        for (int iddum = p.idcmin[k]; iddum <= p.idcmax[k]; ++iddum) {
            const auto id = static_cast<std::size_t>((iddum - 1 + mdc) % mdc);
            marks[id + (ndir * k)] = 1;
        }
    }
    return marks;
}

// The points of a sweep: every grid point once, or some twice, with other
// bins. Densities of sizes from smallest to largest, a few negative or
// zero, and before the solver the same, changed by a relative 1.E-7,
// doubled or zero. With every point once, densities of 1.E30 outside each
// point's bins, which must not count.
Points make_points(std::mt19937& rng, bool once, float smallest, float largest) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    Points s;
    s.mdc = std::uniform_int_distribution<int>(12, 36)(rng);
    s.msc = std::uniform_int_distribution<int>(10, 36)(rng);
    const std::size_t n = bins(s);
    const float lo = std::log10(smallest);
    const float hi = std::log10(largest);
    s.ac2.resize(n * mcgrd);
    for (float& x : s.ac2) {
        const float u = unit(rng);
        const float e = lo + ((hi - lo) * unit(rng));
        float value = std::pow(10.F, e);
        if (u < 0.05F) {
            value = 0.F;
        } else if (u < 0.08F) {
            value = -0.F;
        } else if (u < 0.15F) {
            value = -value;
        }
        x = value;
    }

    std::vector<int> order(mcgrd);
    std::iota(order.begin(), order.end(), 1);
    std::shuffle(order.begin(), order.end(), rng);
    if (!once) {
        for (int k = 0; k < mcgrd; k += 2) {
            order.push_back(order[static_cast<std::size_t>(k)]);
        }
    }
    for (const int kcgrd : order) {
        Point p;
        p.kcgrd = kcgrd;
        p.isstop = std::uniform_int_distribution<int>(1, s.msc)(rng);
        sectors(p, s.mdc, s.msc, rng);
        p.ac2old.resize(n);
        const std::size_t at = n * static_cast<std::size_t>(kcgrd - 1);
        for (std::size_t i = 0; i < n; ++i) {
            const float base = s.ac2[at + i];
            const int kind = std::uniform_int_distribution<int>(0, 3)(rng);
            if (kind == 0) {
                p.ac2old[i] = base;
            } else if (kind == 1) {
                const float relative = 1.E-7F * ((2.F * unit(rng)) - 1.F);
                p.ac2old[i] = base * (1.F + relative);
            } else if (kind == 2) {
                p.ac2old[i] = 2.F * base;
            } else {
                p.ac2old[i] = 0.F;
            }
        }
        s.points.push_back(p);
    }
    if (once) {
        for (const Point& p : s.points) {
            const std::vector<int> marks = in_sweep(p, s.mdc, s.msc);
            const std::size_t at = n * static_cast<std::size_t>(p.kcgrd - 1);
            for (std::size_t i = 0; i < n; ++i) {
                if (marks[i] == 0) {
                    s.ac2[at + i] = 1.E30F;
                }
            }
        }
    }
    return s;
}

// How often the reference raised each norm.
struct Rises {
    int change = 0;
    int density = 0;
};

// Runs both sides at the points in turn, in this process, from the norms
// start: empty when they agree.
std::string run(const Points& s, std::array<float, 2> start, Rises& rises) {
    model::Modules m{};
    m.swcomm3.mdc = s.mdc;
    m.swcomm3.msc = s.msc;
    m.swcomm3.mcgrd = mcgrd;
    fortran::Io io;
    std::array<float, 2> port_norms = start;
    std::array<float, 2> ref_norms = start;
    for (std::size_t k = 0; k < s.points.size(); ++k) {
        const Point& p = s.points[k];
        m.swcomm3.kcgrd(1) = p.kcgrd;
        differential::store(m);
        const std::array<float, 2> before = ref_norms;
        swacc(m, io, s.ac2.data(), p.ac2old.data(), port_norms.data(), p.isstop, p.idcmin.data(),
              p.idcmax.data());
        swacc_(s.ac2.data(), p.ac2old.data(), ref_norms.data(), &p.isstop, p.idcmin.data(),
               p.idcmax.data());
        rises.change += differential::bits(ref_norms[0]) != differential::bits(before[0]) ? 1 : 0;
        rises.density += differential::bits(ref_norms[1]) != differential::bits(before[1]) ? 1 : 0;
        const std::string diff = differential::mismatches<float>(port_norms, ref_norms);
        if (!diff.empty()) {
            return "point " + std::to_string(k) + ", KCGRD(1) " + std::to_string(p.kcgrd) +
                   ", MDC " + std::to_string(s.mdc) + ", MSC " + std::to_string(s.msc) +
                   ": ACNRMS" + diff;
        }
        model::Modules after{};
        differential::load(after);
        const std::vector<std::string> state = differential::differences(m, after);
        if (!state.empty()) {
            return "module state: " + state.front();
        }
    }
    return {};
}

TEST(Swacc, Sweeps) {
    // Densities from 1.E-6 to 10, each point once, and points that come
    // back with other bins, from the norms SwanCompUnstruc starts with.
    std::mt19937 rng(2002);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Rises rises;
    for (int trial = 0; trial < 80; ++trial) {
        const Points s = make_points(rng, trial % 2 == 0, 1.E-6F, 10.F);
        EXPECT_EQ(run(s, {-9999.F, -9999.F}, rises), "") << "trial " << trial;
    }
    EXPECT_GT(rises.change, 100);
    EXPECT_GT(rises.density, 100);
}

TEST(Swacc, Thresholds) {
    // Densities and changes about 1.E-20, down to subnormal numbers, from
    // SwanCompUnstruc's norms and from norms of 1.E-20 that earlier points
    // left.
    std::mt19937 rng(2020);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Rises rises;
    for (int trial = 0; trial < 60; ++trial) {
        const float smallest = trial % 3 == 0 ? 1.E-40F : 1.E-25F;
        const Points s = make_points(rng, trial % 2 == 0, smallest, 1.E-15F);
        const std::array<float, 2> start = trial % 4 < 2 ? std::array<float, 2>{-9999.F, -9999.F}
                                                         : std::array<float, 2>{1.E-20F, 1.E-20F};
        EXPECT_EQ(run(s, start, rises), "") << "trial " << trial;
    }
    EXPECT_GT(rises.change, 50);
    EXPECT_GT(rises.density, 50);
}

TEST(Swacc, NaN) {
    // A NaN density, or old density, in the first bin of every point's
    // sweep fails both tests: it never replaces a norm.
    std::mt19937 rng(7);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    Rises rises;
    for (int trial = 0; trial < 20; ++trial) {
        Points s = make_points(rng, false, 1.E-6F, 10.F);
        const std::size_t n = bins(s);
        for (Point& p : s.points) {
            p.idcmin[0] = 1;
            p.idcmax[0] = s.mdc;
            if (trial % 2 == 0) {
                s.ac2[n * static_cast<std::size_t>(p.kcgrd - 1)] = differential::kNaN;
            } else {
                p.ac2old[0] = differential::kNaN;
            }
        }
        EXPECT_EQ(run(s, {-9999.F, -9999.F}, rises), "") << "trial " << trial;
    }
}

TEST(Swacc, Trace) {
    // ITRACE 1 traces the first two calls.
    std::mt19937 rng(8);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const Points s = make_points(rng, true, 1.E-6F, 10.F);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::array<float, 2> port_norms{-9999.F, -9999.F};
    std::array<float, 2> ref_norms = port_norms;
    differential::sides::Case c;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.swcomm3.mdc = s.mdc;
        m.swcomm3.msc = s.msc;
        m.swcomm3.mcgrd = mcgrd;
        m.ocpcomm4.itrace = 1;
        m.ocpcomm4.ltrace = true;
    };
    c.reference = [&] {
        model::Modules ref_m = m;
        for (const Point& p : s.points) {
            ref_m.swcomm3.kcgrd(1) = p.kcgrd;
            differential::store(ref_m);
            swacc_(s.ac2.data(), p.ac2old.data(), ref_norms.data(), &p.isstop, p.idcmin.data(),
                   p.idcmax.data());
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        for (const Point& p : s.points) {
            port_after.swcomm3.kcgrd(1) = p.kcgrd;
            swacc(port_after, io, s.ac2.data(), p.ac2old.data(), port_norms.data(), p.isstop,
                  p.idcmin.data(), p.idcmax.data());
        }
    };
    c.differences = [&] {
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string norms = differential::mismatches<float>(port_norms, ref_norms);
        if (!norms.empty()) {
            out += "ACNRMS:" + norms + "\n";
        }
        return out;
    };
    EXPECT_EQ(differential::sides::compare("trace", c), "");
}

}  // namespace
}  // namespace barracuda::swan
