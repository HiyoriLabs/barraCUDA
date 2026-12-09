// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKWriteHeader against the reference: the header of a structured grid
// (pstype F or H), with the whole extent and the piece's from the indices
// given, and of an unstructured one (U), with its vertices and cells, whose
// cells add their offsets after the coordinates'; scalars and vectors,
// whose offsets count three components each; no quantities; a point set of
// another type, which gets neither a grid nor cells; and the trace. The
// header goes to a file connected for unformatted stream access, as SWBLKV
// connects it; to a unit that nothing connected, which both runtimes connect
// to fort.41 for sequential access, a record per write; and to a file
// connected for formatted access, whose first write fails, so that the
// header stops there and the error message gives its IOSTAT. The module
// state after it, VTKLINE among it, is compared too.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "fortran/io_probe.hpp"
#include "output/swanvtkwriteheader.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanvtkwriteheader_(const int* uvtk, const char* pstype, const int* nvar,
                                    const int* ivtyp, const int* mxkf, const int* mxkl,
                                    const int* mykf, const int* mykl, std::size_t pstype_len);

namespace barracuda::swan {
namespace {

constexpr int kUnit = 41;

// How the header's unit is connected when the routine starts.
enum class Connection : std::uint8_t { kStream, kNone, kFormatted };

struct Case {
    std::string pstype = "F";
    std::vector<int> ivtyp = {10, 26};
    int mxkf = 1;
    int mxkl = 5;
    int mykf = 1;
    int mykl = 4;
    int nverts = 0;
    int ncells = 0;
    bool trace = false;
    Connection connection = Connection::kStream;
};

fortran::OpenSpec connection_spec(Connection connection) {
    if (connection == Connection::kFormatted) {
        return {.unit = kUnit, .file = "header.vts", .status = "REPLACE", .form = "FORMATTED"};
    }
    return {.unit = kUnit,
            .file = "header.vts",
            .status = "REPLACE",
            .form = "UNFORMATTED",
            .access = "STREAM"};
}

std::string compare(const std::string& name, const Case& c) {
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const int nvar = static_cast<int>(c.ivtyp.size());
    differential::sides::Case sides;
    sides.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm2.projid = "BARRA";
        m.ocpcomm2.projnr = "V1";
        m.swangriddata.nverts = c.nverts;
        m.swangriddata.ncells = c.ncells;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 5 : 0;
    };
    sides.reference = [&] {
        if (c.connection != Connection::kNone) {
            (void)differential::io::reference_open(connection_spec(c.connection));
        }
        differential::store(m);
        swanvtkwriteheader_(&kUnit, c.pstype.data(), &nvar, c.ivtyp.data(), &c.mxkf, &c.mxkl,
                            &c.mykf, &c.mykl, c.pstype.size());
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        if (c.connection != Connection::kNone) {
            (void)io.open(connection_spec(c.connection));
        }
        port_after = m;
        swanvtkwriteheader(port_after, io, kUnit, c.pstype, nvar, c.ivtyp.data(), c.mxkf, c.mxkl,
                           c.mykf, c.mykl);
    };
    sides.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(SwanVTKWriteHeader, MatchesReference) {
    const std::vector<std::pair<std::string, Case>> cases = {
        {"frame", {.pstype = "F", .ivtyp = {10, 26, 13, 5, 1}, .mxkl = 6}},
        {"piece",
         {.pstype = "H",
          .ivtyp = {52},
          .mxkf = 3,
          .mxkl = 12,
          .mykf = 7,
          .mykl = 11,
          .trace = true}},
        {"mesh",
         {.pstype = "U", .ivtyp = {10, 21, 4}, .mxkl = 30, .mykl = 1, .nverts = 30, .ncells = 41}},
        {"empty", {.pstype = "F", .ivtyp = {}, .mxkf = 1, .mxkl = 0, .mykf = 1, .mykl = 0}},
        {"curve", {.pstype = "C", .ivtyp = {10, 19}, .nverts = 7, .ncells = 2}},
        {"unconnected", {.pstype = "F", .ivtyp = {16, 26}, .connection = Connection::kNone}},
        {"formatted", {.pstype = "U", .ivtyp = {10}, .connection = Connection::kFormatted}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare(name, c), "") << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
