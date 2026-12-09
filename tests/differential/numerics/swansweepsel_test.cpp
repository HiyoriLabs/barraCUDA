// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanSweepSel against the reference, at a vertex of an unstructured grid,
// for the velocities of spectra that reach it through one of its cells:
// - full circles of 12 to 36 directions and 10 to 36 frequencies, through
//   cells of every shape and orientation, without and with currents that
//   turn or block the high frequencies, which then reach the vertex in every
//   direction, in none, or in a sector of their own;
// - directional sectors wholly inside the cell's upwave cone, partly inside
//   it and wholly outside it, where no bin reaches the vertex;
// - cones of one or two directions, which a current widens to three, and
//   sectors narrower than that;
// - velocities of random sign, which split a frequency into several sectors,
//   wrap them round the circle, leave directions without frequencies and
//   widen the range of directions beyond the circle;
// - velocities that are exactly zero, of either sign;
// - 10000 directions or frequencies, of which only the last reach the
//   vertex, so that the lowest bin keeps its sentinel, 9999, and
//   SwanSweepSel stops;
// - the trace.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <numbers>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "fortran/io.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "numerics/swansweepsel.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swansweepsel_(int* idcmin, int* idcmax, int* anybin, int* iscmin, int* iscmax,
                              int* iddlow, int* iddtop, int* idtot, int* isslow, int* isstop,
                              int* istot, const float* cax, const float* cay, const float* rdx,
                              const float* rdy, const float* spcsig);

namespace barracuda::swan {
namespace {

constexpr float pi = std::numbers::pi_v<float>;
constexpr float degree = pi / 180.F;
// SwanCompUnstruc's stencil: the vertex and its two upwave vertices.
constexpr int icmax = 3;

struct Case {
    int mdc = 0;
    int msc = 0;
    bool fulcir = true;
    int icur = 0;
    // CAX(:,:,1) and CAY(:,:,1), the velocities at the vertex.
    std::vector<float> cax{};
    std::vector<float> cay{};
    std::array<float, 2> rdx{};
    std::array<float, 2> rdy{};
};

Case make(int mdc, int msc, bool fulcir, int icur) {
    Case c;
    c.mdc = mdc;
    c.msc = msc;
    c.fulcir = fulcir;
    c.icur = icur;
    return c;
}

std::size_t bins(const Case& c) {
    return static_cast<std::size_t>(c.mdc) * static_cast<std::size_t>(c.msc);
}

// The contravariant base vectors at a vertex P of a cell whose upwave
// vertices lie l1 and l2 from P in the directions a1 and a1 + opening, as
// SwanGridCell computes them from a_(1) = P - vu(1) and a_(2) = P - vu(2).
// Waves reach P through the cell in the directions from a1 + pi to
// a1 + opening + pi.
void geometry(Case& c, float a1, float opening, float l1, float l2) {
    const float a2 = a1 + opening;
    const float dx1 = -(l1 * math::cos(a1));
    const float dy1 = -(l1 * math::sin(a1));
    const float dx2 = -(l2 * math::cos(a2));
    const float dy2 = -(l2 * math::sin(a2));
    const float rdet = 1.F / ((dy2 * dx1) - (dy1 * dx2));
    c.rdx = {dy2 * rdet, -(dy1 * rdet)};
    c.rdy = {-(dx2 * rdet), dx1 * rdet};
}

// A cell in any orientation, with an angle at the vertex between the
// openings given (degrees) and sides between the lengths given (m).
void random_cell(Case& c, std::mt19937& rng, float opening1, float opening2, float side1,
                 float side2) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const float a1 = (2.F * pi) * unit(rng);
    const float opening = (opening1 + ((opening2 - opening1) * unit(rng))) * degree;
    const float l1 = side1 + ((side2 - side1) * unit(rng));
    const float l2 = side1 + ((side2 - side1) * unit(rng));
    geometry(c, a1, opening, l1, l2);
}

// The velocities at the vertex of mdc directions from dir1, ddir apart, and
// msc frequencies on SWAN's logarithmic grid from 0.04 to 1 Hz, in water d
// deep with the current (ux, uy).
void spectrum(Case& c, float dir1, float ddir, float d, float ux, float uy) {
    model::Modules m{};
    m.swcomm3.grav = 9.81F;
    fortran::Io io;
    const auto ns = static_cast<std::size_t>(c.msc);
    const auto ndir = static_cast<std::size_t>(c.mdc);
    std::vector<float> sig(ns);
    const float frintf = math::log(1.F / 0.04F) / static_cast<float>(c.msc - 1);
    for (std::size_t is = 0; is < ns; ++is) {
        sig[is] = ((2.F * pi) * 0.04F) * math::exp(frintf * static_cast<float>(is));
    }
    std::vector<float> k(ns);
    std::vector<float> cg(ns);
    std::vector<float> n(ns);
    std::vector<float> dnd(ns);
    kscip1(m, io, c.msc, sig.data(), d, k.data(), cg.data(), n.data(), dnd.data());
    c.cax.assign(ns * ndir, 0.F);
    c.cay.assign(ns * ndir, 0.F);
    for (std::size_t is = 0; is < ns; ++is) {
        for (std::size_t id = 0; id < ndir; ++id) {
            const float dir = dir1 + (static_cast<float>(id) * ddir);
            c.cax[id + (ndir * is)] = (cg[is] * math::cos(dir)) + ux;
            c.cay[id + (ndir * is)] = (cg[is] * math::sin(dir)) + uy;
        }
    }
}

// The arrays SwanSweepSel reads: the velocities, with those at the upwave
// vertices, which it ignores, and SPCSIG, which it does not use.
struct Inputs {
    std::vector<float> cax{};
    std::vector<float> cay{};
    std::vector<float> spcsig{};
};

Inputs inputs(const Case& c) {
    const std::size_t n = bins(c);
    Inputs in;
    in.cax.assign(n * icmax, 99.F);
    in.cay.assign(n * icmax, -99.F);
    std::copy(c.cax.begin(), c.cax.end(), in.cax.begin());
    std::copy(c.cay.begin(), c.cay.end(), in.cay.begin());
    in.spcsig.assign(static_cast<std::size_t>(c.msc), 1.F);
    return in;
}

// What SwanSweepSel sets: ANYBIN (0 or 1), IDCMIN, IDCMAX, ISCMIN and
// ISCMAX, and IDDLOW, IDDTOP, IDTOT, ISSLOW, ISSTOP and ISTOT.
struct Selection {
    std::vector<int> anybin{};
    std::vector<int> idcmin{};
    std::vector<int> idcmax{};
    std::vector<int> iscmin{};
    std::vector<int> iscmax{};
    std::array<int, 6> scalars{};
};

// Garbage in every output, which SwanSweepSel overwrites.
Selection garbage(const Case& c) {
    Selection s;
    s.anybin.assign(bins(c), 1);
    s.idcmin.assign(static_cast<std::size_t>(c.msc), -77);
    s.idcmax.assign(static_cast<std::size_t>(c.msc), -77);
    s.iscmin.assign(static_cast<std::size_t>(c.mdc), -77);
    s.iscmax.assign(static_cast<std::size_t>(c.mdc), -77);
    s.scalars.fill(-55);
    return s;
}

void reference(const Case& c, const Inputs& in, Selection& s) {
    swansweepsel_(s.idcmin.data(), s.idcmax.data(), s.anybin.data(), s.iscmin.data(),
                  s.iscmax.data(), &s.scalars[0], &s.scalars[1], &s.scalars[2], &s.scalars[3],
                  &s.scalars[4], &s.scalars[5], in.cax.data(), in.cay.data(), c.rdx.data(),
                  c.rdy.data(), in.spcsig.data());
}

void port(model::Modules& m, fortran::Io& io, const Case& c, const Inputs& in, Selection& s) {
    const auto anybin = std::make_unique<bool[]>(s.anybin.size());
    for (std::size_t i = 0; i < s.anybin.size(); ++i) {
        anybin[i] = s.anybin[i] != 0;
    }
    swansweepsel(m, io, s.idcmin.data(), s.idcmax.data(), anybin.get(), s.iscmin.data(),
                 s.iscmax.data(), s.scalars[0], s.scalars[1], s.scalars[2], s.scalars[3],
                 s.scalars[4], s.scalars[5], in.cax.data(), in.cay.data(), c.rdx.data(),
                 c.rdy.data(), in.spcsig.data());
    for (std::size_t i = 0; i < s.anybin.size(); ++i) {
        s.anybin[i] = anybin[i] ? 1 : 0;
    }
}

std::string differences(const Selection& port_selection, const Selection& ref_selection) {
    std::ostringstream report;
    const auto check = [&report](const char* name, std::span<const int> p, std::span<const int> r) {
        const std::string diff = differential::mismatches<int>(p, r);
        if (!diff.empty()) {
            report << name << ":" << diff << "\n";
        }
    };
    check("ANYBIN", port_selection.anybin, ref_selection.anybin);
    check("IDCMIN", port_selection.idcmin, ref_selection.idcmin);
    check("IDCMAX", port_selection.idcmax, ref_selection.idcmax);
    check("ISCMIN", port_selection.iscmin, ref_selection.iscmin);
    check("ISCMAX", port_selection.iscmax, ref_selection.iscmax);
    check("IDDLOW IDDTOP IDTOT ISSLOW ISSTOP ISTOT", port_selection.scalars, ref_selection.scalars);
    return report.str();
}

void set_modules(model::Modules& m, const Case& c) {
    m.swcomm3.mdc = c.mdc;
    m.swcomm3.msc = c.msc;
    m.swcomm3.icmax = icmax;
    m.swcomm3.icur = c.icur;
    m.swcomm3.fulcir = c.fulcir;
}

// How often the reference took the branches a test is meant to reach.
struct Tally {
    int none = 0;  // frequencies without a direction
    int all = 0;  // frequencies with every direction
    int wrapped = 0;  // frequencies whose sector wraps past direction 1
    int empty = 0;  // no bin at all
    int no_frequencies = 0;  // directions in the range without a frequency
    int widened = 0;  // fewer than three directions, widened by a current
    int clipped = 0;  // a range of directions wider than the circle
};

void tally(Tally& t, const Case& c, const Selection& s) {
    int lowest = 9999;
    int highest = -9999;
    for (std::size_t is = 0; is < s.idcmin.size(); ++is) {
        if (s.idcmin[is] == 9) {
            ++t.none;
        } else {
            lowest = std::min(lowest, s.idcmin[is]);
            highest = std::max(highest, s.idcmax[is]);
            if (s.idcmin[is] == 1 && s.idcmax[is] == c.mdc) {
                ++t.all;
            } else if (s.idcmin[is] < 1) {
                ++t.wrapped;
            }
        }
    }
    if (s.scalars[2] == 0) {
        ++t.empty;
    }
    if (lowest != 9999 && (highest - lowest) + 1 > c.mdc) {
        ++t.clipped;
    }
    if (c.icur > 0 && lowest != 9999 && (highest - lowest) + 1 < 3) {
        ++t.widened;
    }
    for (const int iscmin : s.iscmin) {
        if (iscmin == 0) {
            ++t.no_frequencies;
        }
    }
}

// Runs both sides on a case in this process: empty when they agree.
std::string compare(const Case& c, Tally* t = nullptr) {
    model::Modules m{};
    set_modules(m, c);
    differential::store(m);
    fortran::Io io;
    const Inputs in = inputs(c);
    Selection port_selection = garbage(c);
    Selection ref_selection = port_selection;
    port(m, io, c, in, port_selection);
    reference(c, in, ref_selection);
    if (t != nullptr) {
        tally(*t, c, ref_selection);
    }
    model::Modules after{};
    differential::load(after);
    return differences(port_selection, ref_selection) +
           differential::sides::joined(differential::differences(m, after));
}

std::string describe(const Case& c) {
    std::ostringstream text;
    text << "MDC " << c.mdc << ", MSC " << c.msc << ", FULCIR " << c.fulcir << ", ICUR " << c.icur;
    return text.str();
}

TEST(SwanSweepSel, FullCircle) {
    // Cells with angles of 5 to 150 degrees at the vertex, in any
    // orientation, and currents up to 3 m/s in water 1 to 100 m deep.
    std::mt19937 rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::array<int, 4> mdcs{12, 18, 24, 36};
    const std::array<int, 4> mscs{10, 21, 32, 36};
    Tally t;
    for (int trial = 0; trial < 400; ++trial) {
        const int icur = trial % 2;
        Case c = make(mdcs.at(static_cast<std::size_t>((trial / 2) % 4)),
                      mscs.at(static_cast<std::size_t>((trial / 8) % 4)), true, icur);
        random_cell(c, rng, 5.F, 150.F, 20.F, 500.F);
        const float ddir = (2.F * pi) / static_cast<float>(c.mdc);
        const float speed = icur == 0 ? 0.F : 3.F * unit(rng);
        const float towards = (2.F * pi) * unit(rng);
        const float depth = 1.F + (99.F * unit(rng));
        const float dir1 = ((2.F * pi) * unit(rng)) + (0.5F * ddir);
        spectrum(c, dir1, ddir, depth, speed * math::cos(towards), speed * math::sin(towards));
        EXPECT_EQ(compare(c, &t), "") << describe(c) << ", trial " << trial;
    }
    EXPECT_GT(t.none, 0);
    EXPECT_GT(t.all, 0);
    EXPECT_GT(t.wrapped, 0);
}

TEST(SwanSweepSel, Sectors) {
    // Sectors of 20 to 270 degrees anywhere on the circle, through cells of
    // any shape and orientation.
    std::mt19937 rng(853);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> directions(12, 36);
    std::uniform_int_distribution<int> frequencies(10, 36);
    Tally t;
    for (int trial = 0; trial < 300; ++trial) {
        const int icur = trial % 2;
        const int mdc = directions(rng);
        const int msc = frequencies(rng);
        Case c = make(mdc, msc, false, icur);
        random_cell(c, rng, 10.F, 150.F, 50.F, 500.F);
        const float ddir = ((20.F + (250.F * unit(rng))) * degree) / static_cast<float>(mdc);
        const float speed = icur == 0 ? 0.F : 2.F * unit(rng);
        const float towards = (2.F * pi) * unit(rng);
        const float dir1 = ((2.F * pi) * unit(rng)) + (0.5F * ddir);
        const float depth = 5.F + (45.F * unit(rng));
        spectrum(c, dir1, ddir, depth, speed * math::cos(towards), speed * math::sin(towards));
        EXPECT_EQ(compare(c, &t), "") << describe(c) << ", trial " << trial;
    }
    EXPECT_GT(t.empty, 0);
}

TEST(SwanSweepSel, SectorsAroundTheCone) {
    // Waves reach the vertex from 200 to 290 degrees: sectors of 60 degrees
    // wholly inside that cone, across either of its edges, and wholly
    // outside it, where no bin reaches the vertex, without and with a
    // current along the cone.
    const std::array<float, 5> starts{215.F, 170.F, 260.F, 20.F, 100.F};
    for (const float start : starts) {
        for (int icur = 0; icur <= 1; ++icur) {
            Case c = make(15, 24, false, icur);
            geometry(c, 20.F * degree, 90.F * degree, 150.F, 110.F);
            const float ddir = (60.F * degree) / 15.F;
            const float speed = icur == 0 ? 0.F : 1.2F;
            spectrum(c, (start * degree) + (0.5F * ddir), ddir, 12.F,
                     speed * math::cos(245.F * degree), speed * math::sin(245.F * degree));
            EXPECT_EQ(compare(c), "") << describe(c) << ", sector from " << start;
        }
    }
}

TEST(SwanSweepSel, NarrowCones) {
    // Cones of 1 to 21 degrees hold up to two directions of 10 degrees,
    // which a current widens to three. Sectors of two and three directions
    // with a current: three is wider than the first, which then takes all.
    std::mt19937 rng(17);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    const std::array<float, 7> openings{1.F, 4.F, 9.F, 11.F, 14.F, 19.F, 21.F};
    Tally t;
    for (int trial = 0; trial < 140; ++trial) {
        const int icur = (trial / 7) % 2;
        Case c = make(36, 18, true, icur);
        const float opening = openings.at(static_cast<std::size_t>(trial % 7));
        random_cell(c, rng, opening, opening, 50.F, 150.F);
        const float ddir = (2.F * pi) / 36.F;
        // A weak current, which leaves the cone as it is.
        const float speed = icur == 0 ? 0.F : 0.05F * unit(rng);
        const float dir1 = (2.F * pi) * unit(rng);
        spectrum(c, dir1, ddir, 30.F, speed, -speed);
        EXPECT_EQ(compare(c, &t), "") << describe(c) << ", trial " << trial;
    }
    for (const int mdc : {2, 3}) {
        for (int trial = 0; trial < 20; ++trial) {
            Case c = make(mdc, 12, false, 1);
            random_cell(c, rng, 20.F, 120.F, 80.F, 120.F);
            const float ddir = 10.F * degree;
            const float dir1 = (2.F * pi) * unit(rng);
            spectrum(c, dir1, ddir, 20.F, 0.F, 0.F);
            EXPECT_EQ(compare(c, &t), "") << describe(c) << ", trial " << trial;
        }
    }
    EXPECT_GT(t.widened, 0);
    EXPECT_GT(t.no_frequencies, 0);
}

TEST(SwanSweepSel, RandomVelocities) {
    // Velocities of random sign, up to 30 m/s, split each frequency into
    // several sectors, which wrap round a full circle; the union of the
    // sectors can be wider than the circle and miss directions.
    std::mt19937 rng(5);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::uniform_real_distribution<float> velocity(-1.F, 1.F);
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::uniform_int_distribution<int> directions(12, 36);
    std::uniform_int_distribution<int> frequencies(10, 36);
    // A random velocity component, positive with probability positive.
    const auto component = [&](float positive) {
        const float v = velocity(rng);
        return 15.F * (v + (unit(rng) < positive ? 1.F : -1.F));
    };
    Tally t;
    for (int trial = 0; trial < 300; ++trial) {
        const int mdc = directions(rng);
        const int msc = frequencies(rng);
        Case c = make(mdc, msc, trial % 3 != 0, (trial / 3) % 2);
        random_cell(c, rng, 10.F, 170.F, 30.F, 330.F);
        const float positive = 0.2F + (0.6F * unit(rng));
        for (std::size_t i = 0; i < bins(c); ++i) {
            const float x = component(positive);
            const float y = component(positive);
            c.cax.push_back(x);
            c.cay.push_back(y);
        }
        EXPECT_EQ(compare(c, &t), "") << describe(c) << ", trial " << trial;
    }
    EXPECT_GT(t.wrapped, 0);
    EXPECT_GT(t.clipped, 0);
    EXPECT_GT(t.no_frequencies, 0);
}

TEST(SwanSweepSel, ZeroVelocities) {
    // Velocities of +0 and -0 make both components zero, of either sign,
    // which counts as reaching the vertex.
    for (const bool fulcir : {true, false}) {
        for (int icur = 0; icur <= 1; ++icur) {
            Case c = make(12, 10, fulcir, icur);
            geometry(c, 1.F, 60.F * degree, 100.F, 100.F);
            for (std::size_t i = 0; i < bins(c); ++i) {
                c.cax.push_back(i % 2 == 0 ? 0.F : -0.F);
                c.cay.push_back(i % 3 == 0 ? -0.F : (i % 3 == 1 ? 0.F : -1.F));
            }
            EXPECT_EQ(compare(c), "") << describe(c);
        }
    }
}

// Velocities of 5 m/s into the cell's upwave cone of 180 to 270 degrees, for
// the bins (direction, frequency, from 1) that reach the vertex, and out of
// it elsewhere.
void reaching(Case& c, const std::function<bool(int, int)>& reaches) {
    const float in = 225.F * degree;
    const float out = 45.F * degree;
    geometry(c, 0.F, 90.F * degree, 100.F, 100.F);
    for (int is = 1; is <= c.msc; ++is) {
        for (int id = 1; id <= c.mdc; ++id) {
            const float dir = reaches(id, is) ? in : out;
            c.cax.push_back(5.F * math::cos(dir));
            c.cay.push_back(5.F * math::sin(dir));
        }
    }
}

// SwanSweepSel once on a case in the sides' directories, which compare what
// each side writes to PRINT, as MSGERR does; and what check finds wrong with
// the reference's selection.
std::string compare_written(const std::string& name, const Case& c,
                            const std::function<std::string(const Selection&)>& check) {
    const Inputs in = inputs(c);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Selection port_selection = garbage(c);
    Selection ref_selection = port_selection;
    differential::sides::Case s;
    s.setup = [&] {
        m = differential::sides::swan_defaults();
        set_modules(m, c);
    };
    s.reference = [&] {
        differential::store(m);
        reference(c, in, ref_selection);
        differential::load(ref_after);
    };
    s.port = [&](fortran::Io& io) {
        port_after = m;
        port(port_after, io, c, in, port_selection);
    };
    s.differences = [&] {
        return differences(port_selection, ref_selection) +
               differential::sides::joined(differential::differences(port_after, ref_after)) +
               check(ref_selection);
    };
    return differential::sides::compare(name, s);
}

TEST(SwanSweepSel, SentinelBins) {
    // 9999 and -9999 start the lowest and highest bins. With 10000
    // directions, of which only the last two reach the vertex, the lowest
    // direction bin stays 9999, so SwanSweepSel finds none and stops.
    Case directions = make(10000, 2, true, 0);
    reaching(directions, [](int id, int is) { return is == 1 && id >= 9999; });
    EXPECT_EQ(compare_written("directions", directions,
                              [](const Selection& s) {
                                  return s.scalars[0] == 9999 && s.scalars[1] == 10000
                                             ? std::string()
                                             : std::string("IDDLOW isn't the sentinel\n");
                              }),
              "");
    // With 10000 frequencies and a current, of which only those from 9999
    // reach it, so does the lowest frequency bin.
    Case frequencies = make(4, 10000, true, 1);
    reaching(frequencies, [](int id, int is) { return id == 1 && is >= 9999; });
    EXPECT_EQ(compare_written("frequencies", frequencies,
                              [](const Selection& s) {
                                  return s.scalars[3] == 9999 && s.scalars[4] == 10000
                                             ? std::string()
                                             : std::string("ISSLOW isn't the sentinel\n");
                              }),
              "");
}

TEST(SwanSweepSel, Trace) {
    // ITRACE 1 traces the first two of three calls.
    Case c = make(24, 12, true, 1);
    geometry(c, 0.3F, 70.F * degree, 120.F, 90.F);
    spectrum(c, 0.F, (2.F * pi) / 24.F, 15.F, 1.F, -0.5F);
    const Inputs in = inputs(c);
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    Selection port_selection = garbage(c);
    Selection ref_selection = port_selection;
    differential::sides::Case s;
    s.setup = [&] {
        m = differential::sides::swan_defaults();
        set_modules(m, c);
        m.ocpcomm4.itrace = 1;
        m.ocpcomm4.ltrace = true;
    };
    s.reference = [&] {
        differential::store(m);
        for (int call = 0; call < 3; ++call) {
            reference(c, in, ref_selection);
        }
        differential::load(ref_after);
    };
    s.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < 3; ++call) {
            port(port_after, io, c, in, port_selection);
        }
    };
    s.differences = [&] {
        return differences(port_selection, ref_selection) +
               differential::sides::joined(differential::differences(port_after, ref_after));
    };
    EXPECT_EQ(differential::sides::compare("trace", s), "");
}

}  // namespace
}  // namespace barracuda::swan
