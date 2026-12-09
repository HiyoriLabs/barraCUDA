// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKWriteData against the reference: the appended data of a VTK file,
// each block after its length in bytes: scalars, and vectors with a third
// component of zero, then the coordinates, at the output points of this
// process (IONOD equal to INODE) and not the others; on an unstructured
// grid (pstype U) also the cells' connectivity, numbered from zero, their
// offsets and their types, one byte each; no quantities; values that are
// negative zeros or NaNs, written as they are; and the trace. The data go to
// a file connected for unformatted stream access, as SWBLKV connects it; to
// a unit that nothing connected, which both runtimes connect to fort.41 for
// sequential access, a record per write; and to a file connected for
// formatted access, whose first write fails, so that the data stop there
// and the error message gives its IOSTAT. The module state after it,
// VTKLINE among it, is compared too.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "output/swanvtkwritedata.hpp"
#include "support/modules_bridge.hpp"
#include "support/nan.hpp"
#include "support/sides.hpp"

extern "C" void swanvtkwritedata_(const int* uvtk, const char* pstype, const int* nvar,
                                  const int* ivtyp, const int* voqr, const float* data,
                                  const int* lenp, const int* mxk, const int* myk, const int* ionod,
                                  std::size_t pstype_len);

namespace barracuda::swan {
namespace {

constexpr int kUnit = 41;

// How the data's unit is connected when the routine starts.
enum class Connection : std::uint8_t { kStream, kNone, kFormatted };

struct Case {
    std::string pstype = "F";
    std::vector<int> ivtyp = {10, 26};
    int mxk = 5;
    int myk = 4;
    // The process, and every how many points one is another process's.
    int inode = 1;
    int others = 0;
    int ncells = 0;
    bool trace = false;
    Connection connection = Connection::kStream;
};

fortran::OpenSpec connection_spec(Connection connection) {
    if (connection == Connection::kFormatted) {
        return {.unit = kUnit, .file = "data.vts", .status = "REPLACE", .form = "FORMATTED"};
    }
    return {.unit = kUnit,
            .file = "data.vts",
            .status = "REPLACE",
            .form = "UNFORMATTED",
            .access = "STREAM"};
}

// The quantities written as two columns.
bool vector(int ivtype) {
    return ivtype == 5 || ivtype == 19 || ivtype == 21 || ivtype == 26 || ivtype == 29;
}

std::string compare(const std::string& name, const Case& c, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(-50.F, 3000.F);
    std::uniform_int_distribution<int> vertex(1, 999);
    const int npoints = c.mxk * c.myk;

    // VOQR, with the coordinates first, then each quantity's columns.
    std::vector<int> voqr(model::Swcomm1::nmovar, 0);
    voqr[0] = 1;
    voqr[1] = 2;
    int ncol = 2;
    for (const int ivtype : c.ivtyp) {
        if (voqr[ivtype - 1] == 0) {
            voqr[ivtype - 1] = ncol + 1;
            ncol += vector(ivtype) ? 2 : 1;
        }
    }
    std::vector<float> data(static_cast<std::size_t>(npoints) * static_cast<std::size_t>(ncol));
    for (float& value : data) {
        value = uniform(rng);
    }
    if (data.size() > 4) {
        data[3] = -0.F;
        data[data.size() - 2] = differential::kNaN;
    }
    std::vector<int> ionod(static_cast<std::size_t>(npoints), c.inode);
    int lenp = npoints;
    if (c.others > 0) {
        for (std::size_t ip = 0; ip < ionod.size(); ip += static_cast<std::size_t>(c.others)) {
            ionod[ip] = c.inode + 1;
            --lenp;
        }
    }

    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const int nvar = static_cast<int>(c.ivtyp.size());
    differential::sides::Case sides;
    sides.setup = [&] {
        m = differential::sides::swan_defaults();
        m.m_parall.inode = c.inode;
        m.swangriddata.ncells = c.ncells;
        if (c.ncells > 0) {
            auto& cells = m.swangridobjects.gridobject.cell_grid;
            cells.allocate({c.ncells});
            for (int j = 1; j <= c.ncells; ++j) {
                for (int k = 1; k <= 3; ++k) {
                    cells(j).face(k).atti(model::SwanGridobjects::facev1) = vertex(rng);
                }
            }
        }
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 5 : 0;
    };
    sides.reference = [&] {
        if (c.connection != Connection::kNone) {
            (void)differential::io::reference_open(connection_spec(c.connection));
        }
        differential::store(m);
        swanvtkwritedata_(&kUnit, c.pstype.data(), &nvar, c.ivtyp.data(), voqr.data(), data.data(),
                          &lenp, &c.mxk, &c.myk, ionod.data(), c.pstype.size());
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        if (c.connection != Connection::kNone) {
            (void)io.open(connection_spec(c.connection));
        }
        port_after = m;
        swanvtkwritedata(port_after, io, kUnit, c.pstype, nvar, c.ivtyp.data(), voqr.data(),
                         data.data(), lenp, c.mxk, c.myk, ionod.data());
    };
    sides.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(SwanVTKWriteData, MatchesReference) {
    std::mt19937 rng(41);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::pair<std::string, Case>> cases = {
        {"frame", {.pstype = "F", .ivtyp = {10, 26, 13, 5}, .mxk = 6}},
        {"node", {.pstype = "H", .ivtyp = {52, 19}, .inode = 2, .others = 3, .trace = true}},
        {"mesh", {.pstype = "U", .ivtyp = {10, 21, 4}, .mxk = 30, .myk = 1, .ncells = 41}},
        {"empty", {.pstype = "F", .ivtyp = {}, .mxk = 0, .myk = 0}},
        {"coordinates", {.pstype = "F", .ivtyp = {}, .mxk = 3, .myk = 2}},
        {"unconnected",
         {.pstype = "U",
          .ivtyp = {16, 26},
          .mxk = 7,
          .myk = 1,
          .ncells = 5,
          .connection = Connection::kNone}},
        {"formatted", {.pstype = "F", .ivtyp = {10}, .connection = Connection::kFormatted}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare(name, c, rng), "") << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
