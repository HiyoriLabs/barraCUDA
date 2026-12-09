// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPRCON against the reference: a regular computational grid in two
// dimensions and in one on a regular bottom grid, a curvilinear grid and an
// unstructured grid, each with shuffled lists of output point sets. Every
// point SPRCON checks lies in both grids, since the messages for the others
// need the I/O runtime. The points it must skip lie far outside, so checking
// one makes the port abort: the frames of the grids it skips, frames on a
// grid that is not regular, the inner points of a curve, the rays after the
// first, unmarked vertices, the far side of a one-dimensional frame, and the
// computational grid when it is not regular.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <numbers>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "fortran/io.hpp"
#include "grid/sprcon.hpp"
#include "mathlib/math.hpp"
#include "support/modules_bridge.hpp"

extern "C" void sprcon_(const float* xcgrid, const float* ycgrid, const int* kgrpnt,
                        const int* kgrbnd);

namespace barracuda::swan {
namespace {

using Rng = std::mt19937;

struct Point {
    float x;
    float y;
};

struct Frame {
    float xp;
    float yp;
    float xlen;
    float ylen;
    float alp;
};

// The regular bottom grid of 1000 m by 1200 m turned by 0.4 rad; an x-axis
// angle of the computational grid; its origin and lengths.
void set_bottom(model::Modules& m, int igtype) {
    model::Swcomm2& c2 = m.swcomm2;
    c2.igtype(1) = igtype;
    c2.mxg(1) = 11;
    c2.myg(1) = 31;
    c2.dxg(1) = 100.F;
    c2.dyg(1) = 40.F;
    c2.xpg(1) = 500.F;
    c2.ypg(1) = -200.F;
    c2.alpg(1) = 0.4F;
    c2.cospg(1) = math::cos(0.4F);
    c2.sinpg(1) = math::sin(0.4F);
    c2.xoffs = 1000.F;
    c2.yoffs = 2000.F;
}

void set_comp(model::Modules& m, float xpc, float ypc, float alpc, float xclen, float yclen) {
    model::Swcomm3& c3 = m.swcomm3;
    c3.xpc = xpc;
    c3.ypc = ypc;
    c3.alpc = alpc;
    c3.cospc = math::cos(alpc);
    c3.sinpc = math::sin(alpc);
    c3.xclen = xclen;
    c3.yclen = yclen;
    c3.oned = yclen == 0.F;
    c3.mxc = 13;
    c3.myc = c3.oned ? 1 : 11;
}

Point comp_point(const model::Swcomm3& c3, float u, float v) {
    return {c3.xpc + ((u * c3.cospc) - (v * c3.sinpc)), c3.ypc + ((u * c3.sinpc) + (v * c3.cospc))};
}

Point inside(const model::Swcomm3& c3, Rng& rng) {
    std::uniform_real_distribution<float> along(0.F, 1.F);
    const float u = along(rng) * c3.xclen;
    const float v = c3.oned ? 0.F : along(rng) * c3.yclen;
    return comp_point(c3, u, v);
}

Point far_away(Rng& rng) {
    std::uniform_real_distribution<float> d(-4000.F, -3000.F);
    return {d(rng), d(rng)};
}

// A frame inside the computational grid. In one dimension it lies along the
// grid, and its far side would be outside.
Frame frame(const model::Swcomm3& c3, Rng& rng) {
    std::uniform_real_distribution<float> along(0.F, 1.F);
    if (c3.oned) {
        const Point origin = comp_point(c3, 0.5F * along(rng) * c3.xclen, 0.F);
        return {origin.x, origin.y, (0.1F + (0.4F * along(rng))) * c3.xclen, 500.F, c3.alpc};
    }
    const float size = std::min(c3.xclen, c3.yclen);
    const Point origin = comp_point(c3, (0.35F + (0.3F * along(rng))) * c3.xclen,
                                    (0.35F + (0.3F * along(rng))) * c3.yclen);
    std::uniform_real_distribution<float> angle(-std::numbers::pi_v<float>,
                                                std::numbers::pi_v<float>);
    return {origin.x, origin.y, (0.05F + (0.15F * along(rng))) * size,
            (0.05F + (0.15F * along(rng))) * size, angle(rng)};
}

model::Opsdat node(std::string_view type, std::string_view name) {
    model::Opsdat n{};
    n.pstype = type;
    n.psname = name;
    return n;
}

model::Opsdat frame_node(std::string_view name, const Frame& f) {
    model::Opsdat n = node("F", name);
    n.opr(1) = f.xp;
    n.opr(2) = f.yp;
    n.opr(3) = f.xlen;
    n.opr(4) = f.ylen;
    n.opr(5) = f.alp;
    n.opi(1) = 11;
    n.opi(2) = 11;
    n.mip = 121;
    return n;
}

void set_points(model::Opsdat& n, const std::vector<Point>& points) {
    const int mip = static_cast<int>(points.size());
    n.mip = mip;
    n.xp.allocate({mip});
    n.yp.allocate({mip});
    for (int ip = 1; ip <= mip; ++ip) {
        n.xp(ip) = points[ip - 1].x;
        n.yp(ip) = points[ip - 1].y;
    }
}

// The point sets that need no point checked, whatever the grid: the frames
// of the grids SPRCON skips, empty sets, and a curvilinear frame ('H').
std::vector<model::Opsdat> unchecked_sets(Rng& rng) {
    std::vector<model::Opsdat> sets;
    for (const std::string_view name :
         {"BOTTGRID", "COMPGRID", "WXGRID", "WYGRID", "VXGRID", "VYGRID", "WLEVGRID", "FRICGRID"}) {
        const Point corner = far_away(rng);
        sets.push_back(frame_node(name, {corner.x, corner.y, 100.F, 100.F, 0.F}));
    }
    sets.push_back(node("C", "NOCURVE"));
    sets.push_back(node("P", "NOPOINTS"));
    sets.push_back(node("U", "NOVERTS"));
    model::Opsdat nest = node("N", "NONEST");
    nest.opr(1) = -999.F;
    sets.push_back(nest);
    model::Opsdat curvilinear = node("H", "HFRAME");
    curvilinear.opr(1) = 12.F;
    curvilinear.opr(2) = 10.F;
    curvilinear.opi(1) = 13;
    curvilinear.opi(2) = 11;
    curvilinear.mip = 143;
    sets.push_back(curvilinear);
    return sets;
}

// Point sets of every type, with all the points SPRCON checks in both grids.
std::vector<model::Opsdat> regular_sets(const model::Swcomm3& c3, Rng& rng) {
    std::vector<model::Opsdat> sets = unchecked_sets(rng);
    sets.push_back(frame_node("FRAME", frame(c3, rng)));
    Frame f = frame(c3, rng);
    if (c3.oned) {
        f.ylen = 0.F;
    }
    model::Opsdat nest = node("N", "NEST");
    nest.opr(1) = f.xlen;
    nest.opr(2) = f.ylen;
    nest.opr(3) = f.xp;
    nest.opr(4) = f.yp;
    nest.opr(5) = f.alp;
    sets.push_back(nest);
    model::Opsdat nestpts = node("N", "NESTPTS");
    nestpts.opr(1) = -999.F;
    set_points(nestpts, {inside(c3, rng), inside(c3, rng), inside(c3, rng)});
    sets.push_back(nestpts);
    model::Opsdat curve = node("C", "CURVE");
    set_points(curve, {inside(c3, rng), far_away(rng), far_away(rng), inside(c3, rng)});
    sets.push_back(curve);
    model::Opsdat single = node("C", "SINGLE");
    set_points(single, {inside(c3, rng)});
    sets.push_back(single);
    for (const std::string_view type : {"P", "U"}) {
        model::Opsdat points = node(type, type == "P" ? "POINTS" : "VERTICES");
        std::vector<Point> xy;
        xy.reserve(6);
        for (int ip = 0; ip < 6; ++ip) {
            xy.push_back(inside(c3, rng));
        }
        set_points(points, xy);
        sets.push_back(points);
    }
    model::Opsdat ray = node("R", "RAY");
    set_points(ray, {inside(c3, rng), far_away(rng), far_away(rng)});
    ray.xq.allocate({3});
    ray.yq.allocate({3});
    const Point end = inside(c3, rng);
    ray.xq(1) = end.x;
    ray.yq(1) = end.y;
    for (int ip = 2; ip <= 3; ++ip) {
        const Point beyond = far_away(rng);
        ray.xq(ip) = beyond.x;
        ray.yq(ip) = beyond.y;
    }
    sets.push_back(ray);
    return sets;
}

void compare(model::Modules& m, const std::string& what) {
    const model::Swcomm3& c3 = m.swcomm3;
    const std::size_t mcgrd = static_cast<std::size_t>(c3.mxc) * static_cast<std::size_t>(c3.myc);
    const std::vector<float> xcgrid(mcgrd, 0.F);
    const std::vector<float> ycgrid(mcgrd, 0.F);
    const std::vector<int> kgrpnt(mcgrd, 1);
    const std::vector<int> kgrbnd(4, 0);
    differential::store(m);
    fortran::Io io;
    sprcon(m, io, xcgrid.data(), ycgrid.data(), kgrpnt.data(), kgrbnd.data());
    sprcon_(xcgrid.data(), ycgrid.data(), kgrpnt.data(), kgrbnd.data());
    model::Modules after{};
    differential::load(after);
    const std::vector<std::string> differences = differential::differences(m, after);
    EXPECT_TRUE(differences.empty()) << what << ": " << differences[0];
    if (m.outp_data.lops) {
        EXPECT_EQ(m.swcomm1.sname.view(), m.outp_data.fops.back().psname.view()) << what;
    }
}

// Runs SPRCON without point sets, then with the sets in several orders.
void run(model::Modules& m, const std::vector<model::Opsdat>& sets, Rng& rng,
         const std::string& what) {
    compare(m, what + ", no point sets");
    std::vector<model::Opsdat> shuffled = sets;
    for (int order = 0; order < 6; ++order) {
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        model::Modules with = m;
        with.outp_data.fops = shuffled;
        with.outp_data.lops = true;
        compare(with, what + ", order " + std::to_string(order));
    }
}

TEST(Sprcon, RegularGrids) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    for (const int igtype : {1, 2}) {
        model::Modules m{};
        m.swcomm2.optg = 1;
        set_bottom(m, igtype);
        set_comp(m, 300.F, 500.F, -0.3F, 600.F, 500.F);
        run(m, regular_sets(m.swcomm3, rng), rng, "igtype " + std::to_string(igtype));
    }
    model::Modules m{};
    m.swcomm2.optg = 1;
    set_bottom(m, 1);
    set_comp(m, 300.F, 500.F, 0.401F, 800.F, 0.F);
    ASSERT_TRUE(m.swcomm3.oned);
    run(m, regular_sets(m.swcomm3, rng), rng, "one dimension");
}

TEST(Sprcon, OtherGrids) {
    Rng rng(4151);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    model::Modules m{};
    m.swcomm2.optg = 3;
    set_bottom(m, 1);
    set_comp(m, -3500.F, -3500.F, 0.2F, 600.F, 500.F);
    std::vector<model::Opsdat> sets = unchecked_sets(rng);
    const Point corner = far_away(rng);
    sets.push_back(frame_node("FRAME", {corner.x, corner.y, 100.F, 100.F, 0.F}));
    run(m, sets, rng, "curvilinear");

    m.swcomm2.optg = 5;
    model::SwanGriddata& gd = m.swangriddata;
    gd.nverts = 40;
    gd.vmark.allocate({gd.nverts});
    gd.xcugrd.allocate({gd.nverts});
    gd.ycugrd.allocate({gd.nverts});
    std::uniform_real_distribution<float> along(0.F, 1.F);
    std::uniform_int_distribution<int> mark(0, 3);
    const model::Swcomm2& c2 = m.swcomm2;
    for (int i = 1; i <= gd.nverts; ++i) {
        gd.vmark(i) = mark(rng);
        const float xb = along(rng) * static_cast<float>(c2.mxg(1) - 1) * c2.dxg(1);
        const float yb = along(rng) * static_cast<float>(c2.myg(1) - 1) * c2.dyg(1);
        const Point vertex = gd.vmark(i) == 0
                                 ? far_away(rng)
                                 : Point{c2.xpg(1) + ((xb * c2.cospg(1)) - (yb * c2.sinpg(1))),
                                         c2.ypg(1) + ((xb * c2.sinpg(1)) + (yb * c2.cospg(1)))};
        gd.xcugrd(i) = vertex.x;
        gd.ycugrd(i) = vertex.y;
    }
    run(m, sets, rng, "unstructured");
}

}  // namespace
}  // namespace barracuda::swan
