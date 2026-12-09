// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWBLKV against the reference: block output to VTK files, named after the
// request's file with a structured grid's extension (.vts or .VTS) for a
// frame (pstype F or H) or an unstructured one's (.vtu or .VTU) for the mesh
// (U), lower or upper case as the request's extension is; with a collection
// file, the time step's counter in the name, the file in the request's
// directory, and the step's data set, at the time OQR(1) - OQR(2), in the
// collection; and without one. A parallel node other than the master writes
// its own part of the grid, the points IONOD gives it, to a file named with
// its number, or the empty part when its points span fewer than three rows
// or columns, of which an unstructured mesh checks only the columns. The
// trace, and a run already stopped, which returns before it writes. FOR
// connects each file for formatted access, and SWBLKV again for unformatted
// stream access, leaving it open; the collection file is fort.77, which
// both runtimes connect when SWBLKV first writes to it. The module state
// after it, such as FILENM and HIOPEN, is compared too.
//
// The master of a parallel run also writes a parallel VTK file, but first
// SWGATHER reads the nodes' counts undefined (service/swgather.cpp), so no
// case runs it; swanvtkpdatasets_test.cpp checks that file.

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "output/swblkv.hpp"
#include "support/modules_bridge.hpp"
#include "support/sides.hpp"

extern "C" void swblkv_(const int* oqi, const double* oqr, const int* ivtyp, const int* mxk,
                        const int* myk, const int* voqr, const float* voq, const char* pstype,
                        const char* psname, const int* ionod, std::size_t pstype_len,
                        std::size_t psname_len);

namespace barracuda::swan {
namespace {

constexpr int kRequest = 3;
constexpr int kCollection = 77;

struct Case {
    std::string pstype = "F";
    std::string file = "frame.vtk";
    std::vector<int> ivtyp = {10, 26, 13};
    int mxk = 5;
    int myk = 4;
    std::vector<double> oqr = {3600., 600.};
    // The collection file's unit, or 0, and the time step's counter.
    int upvd = 0;
    int ntvtk = 0;
    int ncells = 0;
    // A parallel node other than the master, with the box of the grid that
    // is its part.
    bool node = false;
    std::vector<int> part = {1, 0, 1, 0};
    int optg = 1;
    bool trace = false;
    int leverr = 0;
};

// The quantities written as two columns.
bool vector(int ivtype) {
    return ivtype == 5 || ivtype == 19 || ivtype == 21 || ivtype == 26 || ivtype == 29;
}

std::string compare(const std::string& name, const Case& c, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(-20.F, 5000.F);
    std::uniform_int_distribution<int> vertex(1, 99);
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
    std::vector<float> voq(static_cast<std::size_t>(npoints) * static_cast<std::size_t>(ncol));
    for (float& value : voq) {
        value = uniform(rng);
    }
    // Each point's node: the node's box, or, serially, all but every
    // seventh point, which lies outside the computational grid.
    const int inode = c.node ? 2 : 1;
    std::vector<int> ionod(static_cast<std::size_t>(npoints), c.node ? 1 : inode);
    for (int iyk = 1; iyk <= c.myk; ++iyk) {
        for (int ixk = 1; ixk <= c.mxk; ++ixk) {
            const auto ip = static_cast<std::size_t>(((iyk - 1) * c.mxk) + ixk - 1);
            if (c.node) {
                if (ixk >= c.part[0] && ixk <= c.part[1] && iyk >= c.part[2] && iyk <= c.part[3]) {
                    ionod[ip] = inode;
                }
            } else if (ip % 7 == 6) {
                ionod[ip] = -1;
            }
        }
    }
    const std::vector<int> oqi = {0, kRequest, static_cast<int>(c.ivtyp.size()), 1};
    const std::string psname = "OUTFRAME";

    model::Modules m;
    model::Modules port_after;
    model::Modules ref_after;
    differential::sides::Case sides;
    sides.setup = [&] {
        m = differential::sides::swan_defaults();
        m.ocpcomm2.projid = "BARRA";
        m.ocpcomm2.projnr = "K3";
        auto& od = m.outp_data;
        od.outp_files(kRequest) = c.file;
        od.upvdf(kRequest) = c.upvd;
        od.vtkdir(kRequest) = ".";
        od.ntvtk(kRequest) = c.ntvtk;
        m.swangriddata.nverts = c.pstype == "U" ? npoints : 0;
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
        m.swcomm2.optg = c.optg;
        if (c.node) {
            m.m_parall.parll = true;
            m.m_parall.iammaster = false;
            m.m_parall.inode = inode;
            m.m_parall.nproc = 3;
        }
        m.ocpcomm4.ltrace = c.trace;
        m.ocpcomm4.itrace = c.trace ? 9 : 0;
        m.ocpcomm4.leverr = c.leverr;
    };
    sides.reference = [&] {
        differential::store(m);
        swblkv_(oqi.data(), c.oqr.data(), c.ivtyp.data(), &c.mxk, &c.myk, voqr.data(), voq.data(),
                c.pstype.data(), psname.data(), ionod.data(), c.pstype.size(), psname.size());
        differential::load(ref_after);
    };
    sides.port = [&](fortran::Io& io) {
        port_after = m;
        swblkv(port_after, io, oqi.data(), c.oqr.data(), c.ivtyp.data(), c.mxk, c.myk, voqr.data(),
               voq.data(), c.pstype, psname, ionod.data());
    };
    sides.differences = [&] {
        return differential::sides::joined(differential::differences(port_after, ref_after));
    };
    return differential::sides::compare(name, sides);
}

TEST(Swblkv, MatchesReference) {
    std::mt19937 rng(8);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<std::pair<std::string, Case>> cases = {
        {"frame", {}},
        {"collection",
         {.pstype = "H",
          .file = "Frame.VTK",
          .ivtyp = {10, 5, 52, 21},
          .oqr = {7200., 600.},
          .upvd = kCollection,
          .ntvtk = 12,
          .trace = true}},
        {"mesh",
         {.pstype = "U",
          .file = "mesh.vtk",
          .ivtyp = {4, 26},
          .mxk = 9,
          .myk = 1,
          .oqr = {1.234567E6, 0.5},
          .upvd = kCollection,
          .ncells = 8}},
        {"MESH",
         {.pstype = "U", .file = "MESH.VTK", .ivtyp = {16}, .mxk = 6, .myk = 1, .ncells = 4}},
        {"node",
         {.file = "node.vtk",
          .mxk = 9,
          .myk = 7,
          .upvd = kCollection,
          .node = true,
          .part = {3, 6, 2, 5}}},
        {"NODE", {.file = "NODE.VTK", .ivtyp = {13}, .node = true, .part = {1, 5, 2, 4}}},
        {"thin node", {.mxk = 9, .myk = 7, .node = true, .part = {3, 4, 1, 7}}},
        {"flat node", {.mxk = 9, .myk = 7, .node = true, .part = {1, 9, 6, 7}}},
        {"mesh node",
         {.pstype = "U",
          .file = "mesh.vtk",
          .ivtyp = {10},
          .mxk = 12,
          .myk = 1,
          .ncells = 6,
          .node = true,
          .part = {4, 8, 1, 1},
          .optg = 5}},
        {"stopped", {.trace = true, .leverr = 9}},
    };
    for (const auto& [name, c] : cases) {
        EXPECT_EQ(compare(name, c, rng), "") << name;
    }
}

}  // namespace
}  // namespace barracuda::swan
