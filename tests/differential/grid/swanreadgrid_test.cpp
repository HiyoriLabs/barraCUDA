// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanReadGrid against the reference, with each of its readers: Triangle's
// .node and .ele files with and without attributes and with six nodes to a
// triangle, Easymesh's .n and .e files, and ADCIRC's fort.14 with its depths
// and open and land boundaries, those of types 4 and 24 in pairs; the shift
// to the first vertex and to an offset set before; and the messages: vertices
// and triangles numbered out of order, no boundary markers, a file that ends
// early or holds a word, a missing file, an unknown grid generator, and the
// trace. Where a reader stops with arrays half read, both sides start with
// them allocated, which SWAN then keeps, so no value is undefined.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "grid/swanreadgrid.hpp"
#include "model/modules.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" {
void swanreadgrid_(const char* basenm, const int* lenfnm, std::size_t basenm_len);
void swanreadadcgrid_();
void swanreadtrianglegrid_(const char* basenm, const int* lenfnm, std::size_t basenm_len);
void swanreadeasymeshgrid_(const char* basenm, const int* lenfnm, std::size_t basenm_len);
}

namespace barracuda::swan {
namespace {

constexpr int kLenfnm = model::Ocpcomm2::lenfnm;

// A grid of nx by ny vertices, jittered, each square cut along a random
// diagonal into two counterclockwise triangles, with boundary markers: 1 on
// the side x = 0, 2 on the other sides, 0 inside.
struct Mesh {
    std::vector<std::array<double, 2>> xy;
    std::vector<int> marker;
    std::vector<std::array<int, 3>> cells;
};

Mesh mesh(int nx, int ny, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(-0.3, 0.3);
    Mesh m;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const bool edge = i == 0 || j == 0 || i == nx - 1 || j == ny - 1;
            const double dx = edge ? 0. : jitter(rng);
            const double dy = edge ? 0. : jitter(rng);
            m.xy.push_back({123456.75 + (250. * (i + dx)), 4.5e6 + (180. * (j + dy))});
            m.marker.push_back(i == 0 ? 1 : edge ? 2 : 0);
        }
    }
    const auto at = [nx](int i, int j) { return 1 + i + (nx * j); };
    for (int j = 0; j + 1 < ny; ++j) {
        for (int i = 0; i + 1 < nx; ++i) {
            if (std::uniform_int_distribution<int>(0, 1)(rng) == 0) {
                m.cells.push_back({at(i, j), at(i + 1, j), at(i + 1, j + 1)});
                m.cells.push_back({at(i, j), at(i + 1, j + 1), at(i, j + 1)});
            } else {
                m.cells.push_back({at(i, j), at(i + 1, j), at(i, j + 1)});
                m.cells.push_back({at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)});
            }
        }
    }
    return m;
}

// NOLINTNEXTLINE(cert-dcl50-cpp): a printf format, which the attribute checks
[[gnu::format(printf, 1, 2)]] std::string printed(const char* format, ...) {
    std::array<char, 256> line{};
    std::va_list args;
    va_start(args, format);
    (void)std::vsnprintf(line.data(), line.size(), format, args);
    va_end(args);
    return line.data();
}

// Triangle's files. nattr adds an attribute to each vertex, and nodes and
// attributes add nodes and an attribute to each triangle. order gives the
// numbers the vertices' lines carry, in place of 1, 2, ...
struct Triangle {
    int nattr = 0;
    int nodes = 3;
    int attributes = 0;
    int nbmark = 1;
    std::vector<int> order;
};

Triangle with(int nattr, int nodes, int attributes, int nbmark = 1) {
    Triangle t;
    t.nattr = nattr;
    t.nodes = nodes;
    t.attributes = attributes;
    t.nbmark = nbmark;
    return t;
}

std::string node_file(const Mesh& g, const Triangle& t) {
    std::string out = printed("%zu  2  %d  %d\n", g.xy.size(), t.nattr, t.nbmark);
    for (std::size_t k = 0; k < g.xy.size(); ++k) {
        const int n = t.order.empty() ? static_cast<int>(k) + 1 : t.order[k];
        const auto v = static_cast<std::size_t>(n - 1);
        out += printed("%d %.4f %.4f", n, g.xy[v][0], g.xy[v][1]);
        if (t.nattr > 0) {
            out += printed(" %.2f", 0.5 * static_cast<double>(n));
        }
        out += printed(" %d\n", g.marker[v]);
    }
    return out;
}

std::string ele_file(const Mesh& g, const Triangle& t) {
    std::string out = printed("%zu %d %d\n", g.cells.size(), t.nodes, t.attributes);
    for (std::size_t k = 0; k < g.cells.size(); ++k) {
        const auto& c = g.cells[k];
        out += printed("%zu %d %d %d", k + 1, c[0], c[1], c[2]);
        for (int extra = 3; extra < t.nodes; ++extra) {
            out += printed(" %d", c[static_cast<std::size_t>(extra % 3)]);
        }
        if (t.attributes > 0) {
            out += " -1.5";
        }
        out += "\n";
    }
    return out;
}

// Easymesh's files, which number vertices from 0, in their fixed formats.
std::string n_file(const Mesh& g) {
    std::string out = printed("%zu\n", g.xy.size());
    for (std::size_t k = 0; k < g.xy.size(); ++k) {
        out += printed("%5zu:%22.15E%22.15E%3d\n", k, g.xy[k][0], g.xy[k][1], g.marker[k]);
    }
    return out;
}

std::string e_file(const Mesh& g) {
    std::string out = printed("%zu\n", g.cells.size());
    for (std::size_t k = 0; k < g.cells.size(); ++k) {
        const auto& c = g.cells[k];
        out += printed("%4zu:%5d%5d%5d   neighbours %zu\n", k, c[0] - 1, c[1] - 1, c[2] - 1, k);
    }
    return out;
}

// ADCIRC's fort.14: the vertices with their depths, the triangles, then two
// open boundaries along x = 0 and land boundaries of types 0, 20, 4 and 24.
std::string fort14(const Mesh& g, int nx, int ny) {
    std::string out = "a grid for SwanReadADCGrid's test\n";
    out += printed("%zu %zu\n", g.cells.size(), g.xy.size());
    for (std::size_t k = 0; k < g.xy.size(); ++k) {
        out += printed("%zu %.6f %.6f %.3f\n", k + 1, g.xy[k][0], g.xy[k][1],
                       2. + static_cast<double>(k % 7));
    }
    for (std::size_t k = 0; k < g.cells.size(); ++k) {
        const auto& c = g.cells[k];
        out += printed("%zu 3 %d %d %d\n", k + 1, c[0], c[1], c[2]);
    }
    const auto at = [nx](int i, int j) { return 1 + i + (nx * j); };
    const int half = ny / 2;
    out += "2 = number of open boundaries\n";
    out += printed("%d = total number of open boundary nodes\n", ny);
    out += printed("%d\n", half);
    for (int j = 0; j < half; ++j) {
        out += printed("%d\n", at(0, j));
    }
    out += printed("%d\n", ny - half);
    for (int j = half; j < ny; ++j) {
        out += printed("%d\n", at(0, j));
    }
    out += "4 = number of land boundaries\n";
    out += "99 = total number of land boundary nodes\n";
    out += printed("%d 0\n", nx - 1);
    for (int i = 1; i < nx; ++i) {
        out += printed("%d\n", at(i, 0));
    }
    out += printed("%d 20\n", ny - 1);
    for (int j = 1; j < ny; ++j) {
        out += printed("%d\n", at(nx - 1, j));
    }
    out += printed("%d 4\n", (nx - 2) / 2);
    for (int i = 1; i + 1 < nx - 1; i += 2) {
        out += printed("%d %d\n", at(i, ny - 1), at(i + 1, ny - 1));
    }
    out += "1 24\n";
    out += printed("%d %d   -1.0 0.5 0.5\n", at(nx - 2, ny - 1), at(1, 1));
    return out;
}

// Which reader to call: SwanReadGrid, or one of its readers directly.
enum class Call : std::uint8_t { readgrid, adcirc, triangle, easymesh };

struct Read {
    int generator = model::SwanGriddata::meth_triangle;
    Call call = Call::readgrid;
    std::string basenm = "mesh";
    std::map<std::string, std::string> files;
    // An offset set before, as an earlier grid would have.
    bool offset = false;
    // Arrays already allocated, holding these values.
    int nverts = 0;
    int ncells = 0;
    int itest = 0;
    int itrace = 0;
};

std::string compare(const std::string& name, const Read& r) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const fortran::Character<kLenfnm> basenm(r.basenm);

    differential::sides::Case c;
    c.files = r.files;
    c.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm4.itest = r.itest;
        m.ocpcomm4.itrace = r.itrace;
        m.ocpcomm4.ltrace = r.itrace > 0;
        auto& g = m.swangriddata;
        g.grid_generator = r.generator;
        if (r.offset) {
            m.swcomm2.lxoffs = true;
            m.swcomm2.xoffs = 123000.5F;
            m.swcomm2.yoffs = 4.4e6F;
        }
        if (r.nverts > 0) {
            g.xcugrd.allocate({r.nverts}, 7.25F);
            g.ycugrd.allocate({r.nverts}, -3.5F);
            g.vmark.allocate({r.nverts}, 9);
            m.m_genarr.depth.allocate({r.nverts}, 12.F);
        }
        if (r.ncells > 0) {
            g.kvertc.allocate({3, r.ncells}, 4);
        }
    };
    c.reference = [&] {
        differential::store(m);
        switch (r.call) {
            case Call::readgrid:
                swanreadgrid_(basenm.data(), &kLenfnm, kLenfnm);
                break;
            case Call::adcirc:
                swanreadadcgrid_();
                break;
            case Call::triangle:
                swanreadtrianglegrid_(basenm.data(), &kLenfnm, kLenfnm);
                break;
            case Call::easymesh:
                swanreadeasymeshgrid_(basenm.data(), &kLenfnm, kLenfnm);
                break;
        }
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        switch (r.call) {
            case Call::readgrid:
                swanreadgrid(port_after, io, basenm);
                break;
            case Call::adcirc:
                swanreadadcgrid(port_after, io);
                break;
            case Call::triangle:
                swanreadtrianglegrid(port_after, io, basenm);
                break;
            case Call::easymesh:
                swanreadeasymeshgrid(port_after, io, basenm);
                break;
        }
    };
    c.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, c);
}

Read triangle(const Mesh& g, const Triangle& t) {
    Read r;
    r.files["mesh.node"] = node_file(g, t);
    r.files["mesh.ele"] = ele_file(g, t);
    return r;
}

TEST(SwanReadGrid, Triangle) {
    const Mesh g = mesh(6, 4, 1);
    EXPECT_EQ(compare("plain", triangle(g, {})), "");
    EXPECT_EQ(compare("attributes", triangle(g, with(1, 3, 1))), "");
    EXPECT_EQ(compare("six-nodes", triangle(g, with(0, 6, 0))), "");
    Read r = triangle(g, {});
    r.offset = true;
    EXPECT_EQ(compare("offset", r), "");
    r.offset = false;
    r.basenm = "dir/mesh";
    r.files = {{"dir/mesh.node", node_file(g, {})}, {"dir/mesh.ele", ele_file(g, {})}};
    EXPECT_EQ(compare("path", r), "");
    // SwanReadTriangleGrid alone, without the shift.
    r = triangle(g, with(1, 3, 0));
    r.call = Call::triangle;
    EXPECT_EQ(compare("reader", r), "");
}

TEST(SwanReadGrid, Easymesh) {
    const Mesh g = mesh(5, 5, 2);
    Read r;
    r.generator = model::SwanGriddata::meth_easy;
    r.files["mesh.n"] = n_file(g);
    r.files["mesh.e"] = e_file(g);
    EXPECT_EQ(compare("plain", r), "");
    r.call = Call::easymesh;
    EXPECT_EQ(compare("reader", r), "");
}

TEST(SwanReadGrid, Adcirc) {
    const int nx = 7;
    const int ny = 5;
    const Mesh g = mesh(nx, ny, 3);
    Read r;
    r.generator = model::SwanGriddata::meth_adcirc;
    r.files["fort.14"] = fort14(g, nx, ny);
    EXPECT_EQ(compare("plain", r), "");
    r.call = Call::adcirc;
    EXPECT_EQ(compare("reader", r), "");
}

TEST(SwanReadGrid, Messages) {
    const Mesh g = mesh(4, 3, 4);
    // Vertices and triangles numbered out of order.
    Triangle shuffled;
    shuffled.order = {1, 2, 4, 3, 5, 6, 7, 8, 9, 10, 11, 12};
    Read r = triangle(g, shuffled);
    std::string ele = ele_file(g, {});
    std::swap(ele[ele.find("\n1 ") + 1], ele[ele.find("\n2 ") + 1]);
    r.files["mesh.ele"] = ele;
    EXPECT_EQ(compare("out-of-order", r), "");
    // No boundary markers: SWAN stops after allocating the arrays.
    r = triangle(g, with(0, 3, 0, 0));
    r.nverts = 12;
    EXPECT_EQ(compare("no-markers", r), "");
    // A node file that ends early, and an element file that holds a word.
    r = triangle(g, {});
    r.files["mesh.node"].resize(r.files["mesh.node"].size() / 2);
    r.nverts = 12;
    EXPECT_EQ(compare("node-end", r), "");
    r = triangle(g, {});
    r.files["mesh.ele"].replace(r.files["mesh.ele"].find("\n3 ") + 1, 1, "three");
    r.ncells = 12;
    EXPECT_EQ(compare("ele-error", r), "");
    // A missing file.
    r = triangle(g, {});
    r.files.erase("mesh.ele");
    r.ncells = 12;
    EXPECT_EQ(compare("missing", r), "");
    // Easymesh and ADCIRC files that end early.
    r = Read{};
    r.generator = model::SwanGriddata::meth_easy;
    r.files["mesh.n"] = n_file(g);
    r.files["mesh.e"] = e_file(g).substr(0, 40);
    r.ncells = 12;
    EXPECT_EQ(compare("easymesh-end", r), "");
    r = Read{};
    r.generator = model::SwanGriddata::meth_adcirc;
    r.files["fort.14"] = fort14(g, 4, 3);
    r.files["fort.14"].resize(r.files["fort.14"].find("4 = number of land"));
    EXPECT_EQ(compare("adcirc-end", r), "");
    r.files["fort.14"] = "header\n6 12\n1 2.5 x 4\n";
    r.nverts = 12;
    EXPECT_EQ(compare("adcirc-error", r), "");
    // An unknown grid generator.
    r = Read{};
    r.generator = 7;
    EXPECT_EQ(compare("unknown", r), "");
    // The trace.
    r = triangle(g, {});
    r.itrace = 1;
    EXPECT_EQ(compare("trace", r), "");
}

}  // namespace
}  // namespace barracuda::swan
