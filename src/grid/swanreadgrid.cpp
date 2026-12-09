// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanReadGrid.ftn90, SwanReadADCGrid.ftn90,
// SwanReadTriangleGrid.ftn90 and SwanReadEasymeshGrid.ftn90.

#include "grid/swanreadgrid.hpp"

#include <new>
#include <string>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"

namespace barracuda::swan {
namespace {

// The readers' statement labels: the normal end, and where a READ's ERR= and
// END= branches go.
constexpr int kDone = 900;
constexpr int kReadError = 910;
constexpr int kEndOfFile = 950;

// ALLOCATE's STAT= when an allocation fails.
constexpr int kAllocationFailure = 1;

constexpr fortran::Handles kEndAndError{.end = true, .error = true};

// Ends a READ with END=950 and ERR=910, and returns the label it branches
// to, or 0 when it completed.
int branch(fortran::Transfer& read) {
    const int iostat = read.finish();
    if (iostat == 0) {
        return 0;
    }
    return iostat == fortran::kIostatEnd ? kEndOfFile : kReadError;
}

// IF (.NOT.ALLOCATED(a)) ALLOCATE (a(extents), STAT = istat)
template <typename A, typename... Extents>
void allocate_once(A& a, int& istat, Extents... extents) {
    if (!a.allocated()) {
        try {
            a.allocate({extents...});
            istat = 0;
        } catch (const std::bad_alloc&) {
            istat = kAllocationFailure;
        }
    }
}

// INQUIRE (UNIT=ndsd, NAME=filenm), then the message of a failed READ.
void read_failed(model::Modules& m, fortran::Io& io, int label, int ndsd, GridFileName& filenm,
                 const char* format) {
    const fortran::Inquiry inquiry = io.inquire_unit(ndsd);
    if (inquiry.named) {
        filenm = inquiry.name;
    }
    const std::string what =
        label == kReadError ? "error reading data from " : "unexpected end of file in ";
    msgerr(m, io, 4, what + format + " file " + filenm.str());
}

}  // namespace

void swanreadgrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanReadGrid");
    }
    auto& g = m.swangriddata;
    auto& c2 = m.swcomm2;
    auto& c3 = m.swcomm3;

    // read the grid with the reader of its grid generator
    if (g.grid_generator == model::SwanGriddata::meth_adcirc) {
        swanreadadcgrid(m, io);
    } else if (g.grid_generator == model::SwanGriddata::meth_triangle) {
        swanreadtrianglegrid(m, io, basenm);
    } else if (g.grid_generator == model::SwanGriddata::meth_easy) {
        swanreadeasymeshgrid(m, io, basenm);
    } else {
        msgerr(m, io, 4, "Unknown grid generator");
        return;
    }

    // shift the vertices so that the first one is the origin
    for (int i = 1; i <= g.nverts; ++i) {
        if (!c2.lxoffs) {
            c2.xoffs = g.xcugrd(i);
            c2.yoffs = g.ycugrd(i);
            c2.lxoffs = true;
            g.xcugrd(i) = 0.F;
            g.ycugrd(i) = 0.F;
        } else {
            g.xcugrd(i) = static_cast<float>(static_cast<double>(g.xcugrd(i)) -
                                             static_cast<double>(c2.xoffs));
            g.ycugrd(i) = static_cast<float>(static_cast<double>(g.ycugrd(i)) -
                                             static_cast<double>(c2.yoffs));
        }
    }

    // the extent of the grid
    c3.xcgmin = 1.e9F;
    c3.ycgmin = 1.e9F;
    c3.xcgmax = -1.e9F;
    c3.ycgmax = -1.e9F;
    for (int i = 1; i <= g.nverts; ++i) {
        if (g.xcugrd(i) < c3.xcgmin) {
            c3.xcgmin = g.xcugrd(i);
        }
        if (g.ycugrd(i) < c3.ycgmin) {
            c3.ycgmin = g.ycugrd(i);
        }
        if (g.xcugrd(i) > c3.xcgmax) {
            c3.xcgmax = g.xcugrd(i);
        }
        if (g.ycugrd(i) > c3.ycgmax) {
            c3.ycgmax = g.ycugrd(i);
        }
    }
    c3.xclen = c3.xcgmax - c3.xcgmin;
    c3.yclen = c3.ycgmax - c3.ycgmin;
}

void swanreadadcgrid(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanReadADCGrid");
    }
    auto& g = m.swangriddata;
    auto& depth = m.m_genarr.depth;
    int ndsd = 0;
    int iostat = 0;
    int istat = 0;
    int ii = 0;
    int idum = 0;
    int nopbc = 0;
    int n1 = 0;
    int n2 = 0;
    int itype = 0;
    int ivert = 0;
    int ivert1 = 0;
    fortran::Character<80> line;

    const int label = [&] {
        GridFileName grdfil("fort.14");
        for_(m, io, ndsd, grdfil, "OF", iostat);
        if (stpnow(m, io)) {
            return kDone;
        }

        // the header
        {
            fortran::Transfer read = io.read(ndsd, "(a80)", kEndAndError);
            read >> line;
            if (const int to = branch(read)) {
                return to;
            }
        }

        // the numbers of cells and vertices
        {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> g.ncells >> g.nverts;
            if (const int to = branch(read)) {
                return to;
            }
        }
        istat = 0;
        allocate_once(g.xcugrd, istat, g.nverts);
        if (istat == 0) {
            allocate_once(g.ycugrd, istat, g.nverts);
        }
        if (istat == 0) {
            allocate_once(depth, istat, g.nverts);
        }
        if (istat != 0) {
            msgerr(m, io, 4,
                   "Allocation problem in SwanReadADCGrid: array xcugrd, ycugrd or depth ");
            return kDone;
        }

        // the coordinates and depth of each vertex
        for (int j = 1; j <= g.nverts; ++j) {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> ii >> g.xcugrd(ii) >> g.ycugrd(ii) >> depth(ii);
            if (const int to = branch(read)) {
                return to;
            }
            if (ii != j) {
                msgerr(m, io, 1, "numbering of vertices is not sequential in grid file fort.14 ");
            }
        }

        // the vertices of each cell
        allocate_once(g.kvertc, istat, 3, g.ncells);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanReadADCGrid: array kvertc ");
            return kDone;
        }
        for (int j = 1; j <= g.ncells; ++j) {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> ii >> idum >> g.kvertc(1, ii) >> g.kvertc(2, ii) >> g.kvertc(3, ii);
            if (const int to = branch(read)) {
                return to;
            }
            if (ii != j) {
                msgerr(m, io, 1, "numbering of triangles is not sequential in grid file fort.14 ");
            }
        }

        // the boundary markers: the open boundaries first, then the land
        // boundaries
        allocate_once(g.vmark, istat, g.nverts);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanReadADCGrid: array vmark ");
            return kDone;
        }
        g.vmark.fill(0);

        const auto read_one = [&](int& value) {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> value;
            return branch(read);
        };
        if (const int to = read_one(nopbc)) {
            return to;
        }
        if (const int to = read_one(idum)) {
            return to;
        }
        for (int j = 1; j <= nopbc; ++j) {
            const int vm = j;
            if (const int to = read_one(n2)) {
                return to;
            }
            for (int k = 1; k <= n2; ++k) {
                if (const int to = read_one(ivert)) {
                    return to;
                }
                g.vmark(ivert) = vm;
            }
        }

        if (const int to = read_one(n1)) {
            return to;
        }
        if (const int to = read_one(idum)) {
            return to;
        }
        for (int j = 1; j <= n1; ++j) {
            const int vm = nopbc + j;
            {
                fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                read >> n2 >> itype;
                if (const int to = branch(read)) {
                    return to;
                }
            }
            if (itype != 4 && itype != 24) {
                for (int k = 1; k <= n2; ++k) {
                    if (const int to = read_one(ivert)) {
                        return to;
                    }
                    g.vmark(ivert) = vm;
                }
            } else {
                for (int k = 1; k <= n2; ++k) {
                    fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
                    read >> ivert >> ivert1;
                    if (const int to = branch(read)) {
                        return to;
                    }
                    g.vmark(ivert) = vm;
                    g.vmark(ivert1) = vm;
                }
            }
        }

        io.close(ndsd);
        return kDone;
    }();

    if (label == kReadError) {
        msgerr(m, io, 4, "error reading data from grid file fort.14");
    } else if (label == kEndOfFile) {
        msgerr(m, io, 4, "unexpected end of file in grid file fort.14");
    }
}

void swanreadtrianglegrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanReadTriangleGrid");
    }
    auto& g = m.swangriddata;
    GridFileName filenm;
    int ndsd = 0;
    int iostat = 0;
    int istat = 0;
    int ii = 0;
    int ndim = 0;
    int nattr = 0;
    int nbmark = 0;
    int nnodes = 0;
    float rdum = 0.F;
    fortran::Character<80> line;

    const int label = [&] {
        // the vertices, from the .node file
        filenm = std::string(basenm.trimmed()) + ".node";
        ndsd = 0;
        iostat = 0;
        for_(m, io, ndsd, filenm, "OF", iostat);
        if (stpnow(m, io)) {
            return kDone;
        }
        {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> g.nverts >> ndim >> nattr >> nbmark;
            if (const int to = branch(read)) {
                return to;
            }
        }
        istat = 0;
        allocate_once(g.xcugrd, istat, g.nverts);
        if (istat == 0) {
            allocate_once(g.ycugrd, istat, g.nverts);
        }
        if (istat == 0) {
            allocate_once(g.vmark, istat, g.nverts);
        }
        if (istat != 0) {
            msgerr(m, io, 4,
                   "Allocation problem in SwanReadTriangleGrid: array xcugrd, ycugrd or vmark ");
            return kDone;
        }

        // the vertices need boundary markers
        if (nbmark == 0) {
            msgerr(m, io, 4, "boundary marker for vertices/faces must be specified ");
            return kDone;
        }

        for (int j = 1; j <= g.nverts; ++j) {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            if (nattr == 0) {
                read >> ii >> g.xcugrd(ii) >> g.ycugrd(ii) >> g.vmark(ii);
            } else {
                read >> ii >> g.xcugrd(ii) >> g.ycugrd(ii) >> rdum >> g.vmark(ii);
            }
            if (const int to = branch(read)) {
                return to;
            }
            if (ii != j) {
                msgerr(m, io, 1,
                       "numbering of vertices is not sequential in Triangle file " + filenm.str());
            }
        }
        io.close(ndsd);

        // the cells, from the .ele file
        filenm = std::string(basenm.trimmed()) + ".ele";
        ndsd = 0;
        iostat = 0;
        for_(m, io, ndsd, filenm, "OF", iostat);
        if (stpnow(m, io)) {
            return kDone;
        }
        {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> g.ncells >> nnodes >> nattr;
            if (const int to = branch(read)) {
                return to;
            }
        }
        allocate_once(g.kvertc, istat, 3, g.ncells);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanReadTriangleGrid: array kvertc ");
            return kDone;
        }
        for (int j = 1; j <= g.ncells; ++j) {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            if (nnodes == 3 && nattr == 0) {
                read >> ii >> g.kvertc(1, ii) >> g.kvertc(2, ii) >> g.kvertc(3, ii);
            } else {
                read >> ii >> g.kvertc(1, ii) >> g.kvertc(2, ii) >> g.kvertc(3, ii) >> line;
            }
            if (const int to = branch(read)) {
                return to;
            }
            if (ii != j) {
                msgerr(m, io, 1,
                       "numbering of triangles is not sequential in Triangle file " + filenm.str());
            }
        }
        io.close(ndsd);
        return kDone;
    }();

    if (label != kDone) {
        read_failed(m, io, label, ndsd, filenm, "Triangle");
    }
}

void swanreadeasymeshgrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanReadEasymeshGrid");
    }
    auto& g = m.swangriddata;
    GridFileName filenm;
    int ndsd = 0;
    int iostat = 0;
    int istat = 0;
    fortran::Character<80> line;

    const int label = [&] {
        // the vertices, from the .n file
        filenm = std::string(basenm.trimmed()) + ".n";
        ndsd = 0;
        iostat = 0;
        for_(m, io, ndsd, filenm, "OF", iostat);
        if (stpnow(m, io)) {
            return kDone;
        }
        {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> g.nverts;
            if (const int to = branch(read)) {
                return to;
            }
        }
        istat = 0;
        allocate_once(g.xcugrd, istat, g.nverts);
        if (istat == 0) {
            allocate_once(g.ycugrd, istat, g.nverts);
        }
        if (istat == 0) {
            allocate_once(g.vmark, istat, g.nverts);
        }
        if (istat != 0) {
            msgerr(m, io, 4,
                   "Allocation problem in SwanReadEasymeshGrid: array xcugrd, ycugrd or vmark ");
            return kDone;
        }
        for (int j = 1; j <= g.nverts; ++j) {
            fortran::Transfer read = io.read(ndsd, "((6x,2e22.15,i3))", kEndAndError);
            read >> g.xcugrd(j) >> g.ycugrd(j) >> g.vmark(j);
            if (const int to = branch(read)) {
                return to;
            }
        }
        io.close(ndsd);

        // the cells, from the .e file
        filenm = std::string(basenm.trimmed()) + ".e";
        ndsd = 0;
        iostat = 0;
        for_(m, io, ndsd, filenm, "OF", iostat);
        if (stpnow(m, io)) {
            return kDone;
        }
        {
            fortran::Transfer read = io.read(ndsd, "*", kEndAndError);
            read >> g.ncells;
            if (const int to = branch(read)) {
                return to;
            }
        }
        allocate_once(g.kvertc, istat, 3, g.ncells);
        if (istat != 0) {
            msgerr(m, io, 4, "Allocation problem in SwanReadEasymeshGrid: array kvertc ");
            return kDone;
        }
        for (int j = 1; j <= g.ncells; ++j) {
            fortran::Transfer read = io.read(ndsd, "((5x,3i5,a))", kEndAndError);
            read >> g.kvertc(1, j) >> g.kvertc(2, j) >> g.kvertc(3, j) >> line;
            if (const int to = branch(read)) {
                return to;
            }
        }
        io.close(ndsd);

        // Easymesh numbers the vertices from 0
        int* const kvertc = g.kvertc.data();
        for (fortran::Index k = 0; k < g.kvertc.size(); ++k) {
            kvertc[k] = kvertc[k] + 1;
        }
        return kDone;
    }();

    if (label != kDone) {
        read_failed(m, io, label, ndsd, filenm, "Easymesh");
    }
}

}  // namespace barracuda::swan
