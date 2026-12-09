// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanVTKPDataSets against the reference: the parallel VTK file of a
// structured grid (pstype F or H) of mxk by myk points split among NPROC
// processes in x, whose pieces must abut, in y, or neither, which is a
// severe error; pieces that do not abut, each an error; an empty piece,
// which a nonstationary run warns of once, so a second call does not warn
// again, and a stationary run every time; an unstructured grid (U), whose
// pieces name only their files; the files of the pieces in the processes'
// directories of the collection file (upvd above 0), named in lower or
// upper case as the file's extension is, or in the current directory; a
// file name without _001, whose start the process's number replaces; no
// quantities; and the trace. The file goes to fort.41, which both runtimes
// connect for formatted access, as FOR connects it, and the messages to the
// print file. The module state after it, VTKLINE among it, is compared too.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "output/swanvtkpdatasets.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swanvtkpdatasets_(const int* upvt, const char* pstype, const int* nvar,
                                  const int* ivtyp, const int* mxk, const int* myk,
                                  const char* vtkfile, const int* upvd, const char* psname,
                                  const int* iarr, std::size_t pstype_len, std::size_t vtkfile_len,
                                  std::size_t psname_len);

namespace barracuda::swan {
namespace {

constexpr int kUnit = 41;

struct Case {
    std::string pstype = "F";
    std::vector<int> ivtyp = {10, 26};
    int mxk = 12;
    int myk = 8;
    std::string vtkfile = "frame_007_001.vts";
    int upvd = 0;
    // The first and last indices in x and y of each process's piece.
    std::vector<std::vector<int>> iarr = {{1, 5, 1, 8}, {4, 9, 1, 8}, {8, 12, 1, 8}};
    int nstatc = 0;
    int calls = 1;
    bool trace = false;
};

std::string compare(const std::string& name, const Case& c) {
    const int nproc = static_cast<int>(c.iarr.size());
    std::vector<int> iarr;
    for (const std::vector<int>& piece : c.iarr) {
        iarr.insert(iarr.end(), piece.begin(), piece.end());
    }
    const fortran::Character<model::Ocpcomm2::lenfnm> vtkfile{std::string_view(c.vtkfile)};
    const std::string psname = "OUTGRID ";
    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    const int nvar = static_cast<int>(c.ivtyp.size());
    differential::sides::Case sides;
    sides.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm2.projid = "BARRA";
        m.ocpcomm2.projnr = "P2";
        m.m_parall.nproc = nproc;
        m.m_parall.parll = true;
        m.swcomm3.nstatc = c.nstatc;
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 5 : 0;
    };
    sides.reference = [&] {
        differential::store(m);
        for (int call = 0; call < c.calls; ++call) {
            swanvtkpdatasets_(&kUnit, c.pstype.data(), &nvar, c.ivtyp.data(), &c.mxk, &c.myk,
                              vtkfile.data(), &c.upvd, psname.data(), iarr.data(), c.pstype.size(),
                              vtkfile.len(), psname.size());
        }
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        port_after = m;
        for (int call = 0; call < c.calls; ++call) {
            swanvtkpdatasets(port_after, io, kUnit, c.pstype, nvar, c.ivtyp.data(), c.mxk, c.myk,
                             vtkfile, c.upvd, psname, iarr.data());
        }
    };
    sides.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(SwanVTKPDataSets, MatchesReference) {
    const std::vector<std::pair<std::string, Case>> cases = {
        {"columns", {.trace = true}},
        {"rows",
         {.pstype = "H",
          .ivtyp = {52, 5, 13},
          .vtkfile = "FRAME_001.VTS",
          .upvd = 44,
          .iarr = {{1, 12, 1, 3}, {1, 12, 2, 6}, {1, 0, 1, 0}, {1, 12, 5, 8}}}},
        {"apart", {.iarr = {{1, 4, 1, 8}, {6, 9, 1, 8}, {9, 12, 1, 8}, {11, 12, 1, 8}}}},
        {"rows apart", {.upvd = 3, .iarr = {{1, 12, 1, 3}, {1, 12, 5, 8}}}},
        {"blocks", {.iarr = {{1, 6, 1, 4}, {7, 12, 1, 4}, {1, 6, 5, 8}, {7, 12, 5, 8}}}},
        {"empty, nonstationary",
         {.iarr = {{1, 6, 1, 8}, {7, 6, 1, 8}, {5, 12, 1, 8}, {1, 0, 1, 0}},
          .nstatc = 1,
          .calls = 2}},
        {"empty, stationary",
         {.vtkfile = "frame.vts", .iarr = {{1, 0, 1, 0}, {1, 12, 1, 8}}, .calls = 2}},
        {"mesh", {.pstype = "U", .ivtyp = {10, 21}, .vtkfile = "mesh_001.vtu", .upvd = 9}},
        {"mesh, upper case", {.pstype = "U", .ivtyp = {}, .vtkfile = "MESH_001.VTU", .upvd = 9}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare(name, c), "") << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
