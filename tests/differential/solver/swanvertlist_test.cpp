// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVertlist against the reference: the vertex and front lists of random
// grids with islands, numbered at random and mirrored, and of a regular grid,
// whose vertices tie in distance, for 1 to 8 sweeps; the first sweep along
// ASORT, along x, and along the mean direction of a varying wind, at the
// vertices of the right markers, or of no wind at all, which makes ASORT
// NaN; the print at ITEST 40, the trace, and a second COMPUTE, at which the
// reference stops because NFRONT or FPTR is still allocated. FPTR is compared
// where SWAN sets it.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "grid/meshes.hpp"
#include "model/modules.hpp"
#include "solver/swanvertlist.hpp"
#include "support/compare.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanvertlist_(float* compda);

namespace barracuda::swan {
namespace {

namespace meshes = differential::meshes;

enum class Wind : std::uint8_t { kNone, kRandom, kCalm };

struct List {
    meshes::Spec spec;
    int nsweep = 4;
    float asort = -999.F;
    bool varwi = false;
    Wind wind = Wind::kNone;
    // Vertices and the markers they get.
    std::vector<std::pair<int, int>> marks;
    int itest = 0;
    int itrace = 0;
    // NFRONT or FPTR still allocated, from an earlier COMPUTE.
    bool nfront = false;
    bool fptr = false;
};

constexpr int kMcmvar = 5;
constexpr int kJwx2 = 2;
constexpr int kJwy2 = 4;

// The modules and COMPDA both sides start from.
void prepare(const List& l, model::Modules& m, std::vector<float>& compda) {
    m = differential::sides::swan_defaults();
    meshes::load(m, meshes::mesh(l.spec), l.spec.generator);
    meshes::reference_topology(m);
    (void)differential::io::reference_close(differential::sides::kPrintUnit);
    auto& g = m.swangriddata;
    g.nsweep = l.nsweep;
    g.asort = l.asort;
    g.excmark = 3;
    for (const auto& [ivert, mark] : l.marks) {
        g.vmark(ivert) = mark;
    }
    m.swcomm2.varwi = l.varwi;
    m.swcomm3.nstatm = 0;
    m.swcomm3.mcmvar = kMcmvar;
    m.swcomm3.jwx2 = kJwx2;
    m.swcomm3.jwy2 = kJwy2;
    m.ocpcomm4.itest = l.itest;
    m.ocpcomm4.itrace = l.itrace;
    m.ocpcomm4.ltrace = l.itrace > 0;
    if (l.nfront) {
        m.swancompdata.nfront.allocate({l.nsweep}, 0);
    }
    if (l.fptr) {
        m.swancompdata.fptr.allocate({2, l.nsweep}, 0);
    }
    compda.assign(static_cast<std::size_t>(g.nverts) * static_cast<std::size_t>(kMcmvar), 0.F);
    std::mt19937 rng(l.spec.seed + 100);
    std::uniform_real_distribution<float> speed(-15.F, 15.F);
    for (std::size_t j = 0; j < static_cast<std::size_t>(g.nverts); ++j) {
        for (int col = 1; col <= kMcmvar; ++col) {
            const auto at =
                j + (static_cast<std::size_t>(col - 1) * static_cast<std::size_t>(g.nverts));
            const bool wind = col == kJwx2 || col == kJwy2;
            // Some vertices calm.
            if (!wind || (l.wind == Wind::kRandom && j % 5 != 3)) {
                compda[at] = speed(rng);
            }
        }
    }
}

// Zero for FPTR past each sweep's last front, which SWAN leaves unset when
// another sweep has more fronts, and which nothing reads.
void defined_fronts(model::Modules& m) {
    auto& cd = m.swancompdata;
    if (!cd.fptr.allocated() || !cd.nfront.allocated()) {
        return;
    }
    for (int swpdir = 1; swpdir <= cd.fptr.ubound(1); ++swpdir) {
        for (int i = cd.nfront(swpdir) + 2; i <= cd.fptr.ubound(0); ++i) {
            cd.fptr(i, swpdir) = 0;
        }
    }
}

std::string compare(const std::string& name, const List& l) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    std::vector<float> compda;
    std::vector<float> port_compda;
    std::vector<float> ref_compda;
    differential::sides::Case c;
    c.setup = [&] {
        prepare(l, m, compda);
        port_compda = compda;
        ref_compda = compda;
    };
    c.reference = [&] {
        differential::store(m);
        swanvertlist_(ref_compda.data());
        differential::load(ref_after);
    };
    c.port = [&](fortran::Io& io) {
        port_after = m;
        swanvertlist(port_after, io, port_compda.data());
    };
    c.differences = [&] {
        meshes::defined_topology(port_after);
        meshes::defined_topology(ref_after);
        defined_fronts(port_after);
        defined_fronts(ref_after);
        std::string out =
            differential::sides::joined(differential::differences(port_after, ref_after));
        const std::string field = differential::mismatches<float>(port_compda, ref_compda);
        if (!field.empty()) {
            out += "compda:" + field + "\n";
        }
        return out;
    };
    return differential::sides::compare(name, c);
}

const std::vector<meshes::Spec>& specs() {
    static const std::vector<meshes::Spec> all = {
        {.nx = 9, .ny = 6, .seed = 21},
        {.nx = 9, .ny = 6, .seed = 22, .holes = {{3, 5, 2, 4}}, .shuffled = true},
        {.nx = 8, .ny = 7, .seed = 23, .holes = {{0, 2, 0, 2}, {6, 7, 4, 6}}, .mirrored = true},
        {.nx = 12,
         .ny = 3,
         .seed = 24,
         .shuffled = true,
         .generator = model::SwanGriddata::meth_easy},
    };
    return all;
}

TEST(SwanVertlist, Sweeps) {
    for (std::size_t k = 0; k < specs().size(); ++k) {
        for (const int nsweep : {1, 2, 3, 4, 8}) {
            List l;
            l.spec = specs()[k];
            l.nsweep = nsweep;
            l.asort = 0.37F * static_cast<float>(k + 1);
            EXPECT_EQ(compare("grid-" + std::to_string(k) + "-" + std::to_string(nsweep), l), "")
                << k << " " << nsweep;
        }
    }
}

// A regular grid, whose vertices lie at the same distance along x and y.
TEST(SwanVertlist, Ties) {
    for (const float asort : {-999.F, 0.F, 1.5707964F, 0.7853982F}) {
        List l;
        l.spec = {.nx = 6, .ny = 5, .jitter = 0.F, .seed = 25};
        l.asort = asort;
        l.itest = 40;
        EXPECT_EQ(compare("regular-" + std::to_string(asort), l), "") << asort;
    }
}

TEST(SwanVertlist, VaryingWind) {
    List l;
    l.spec = specs()[1];
    l.varwi = true;
    l.wind = Wind::kRandom;
    // Boundary vertices other than ghost and exception vertices, which the
    // mean leaves out, and exception vertices.
    l.marks = {{1, 1}, {2, 2}, {9, 3}, {10, 7}};
    l.itest = 40;
    EXPECT_EQ(compare("random", l), "");
    l.asort = -1000.F;
    EXPECT_EQ(compare("below", l), "");
    l.wind = Wind::kCalm;
    l.asort = -999.F;
    EXPECT_EQ(compare("calm", l), "");
    l.varwi = false;
    EXPECT_EQ(compare("constant", l), "");
}

TEST(SwanVertlist, Trace) {
    List l;
    l.spec = {.nx = 3, .ny = 2, .seed = 26};
    l.itrace = 1;
    EXPECT_EQ(compare("trace", l), "");
}

// A second COMPUTE: the reference stops at the ALLOCATE of NFRONT or FPTR.
differential::io::Exit second(const List& l, bool reference) {
    return differential::io::run_child([&] {
        const std::filesystem::path dir =
            std::filesystem::path("sides_test") / "SwanVertlist.SecondCompute" /
            ((l.fptr ? "fptr-" : "nfront-") + std::string(reference ? "gfortran" : "port"));
        std::filesystem::create_directories(dir);
        std::filesystem::current_path(dir);
        model::Modules m;
        std::vector<float> compda;
        prepare(l, m, compda);
        if (reference) {
            differential::store(m);
            swanvertlist_(compda.data());
        } else {
            fortran::Io io;
            swanvertlist(m, io, compda.data());
        }
    });
}

std::string line(const std::string& err) {
    return err.substr(0, err.find(" of file"));
}

TEST(SwanVertlist, SecondCompute) {
    for (const bool fptr : {false, true}) {
        List l;
        l.spec = {.nx = 4, .ny = 3, .seed = 27};
        l.nfront = !fptr;
        l.fptr = fptr;
        const differential::io::Exit reference = second(l, true);
        const differential::io::Exit port = second(l, false);
        EXPECT_EQ(port.status, reference.status) << fptr;
        EXPECT_EQ(line(port.err), line(reference.err)) << fptr;
        EXPECT_EQ(differential::io::runtime_error_message(port.err),
                  differential::io::runtime_error_message(reference.err))
            << fptr;
        EXPECT_NE(reference.err.find("already allocated"), std::string::npos) << reference.err;
    }
    std::filesystem::remove_all(std::filesystem::path("sides_test") / "SwanVertlist.SecondCompute");
}

}  // namespace
}  // namespace barracuda::swan
