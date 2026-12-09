// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanVertlist.ftn90, as switch.pl -unix makes it: with graph
// levels.

#include "solver/swanvertlist.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "input/flfile.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {
namespace {

using model::SwanGridobjects;

// ALLOCATE without STAT= of an array already allocated: gfortran's runtime
// error, which a second COMPUTE on an unstructured grid meets.
template <typename T, std::size_t Rank>
void allocate(fortran::Io& io, fortran::Array<T, Rank>& array,
              const std::array<fortran::Bounds, Rank>& bounds, int line, const char* name) {
    if (array.allocated()) {
        io.flush_all();
        (void)std::fprintf(stderr,
                           "At line %d of file SwanVertlist.f90\nFortran runtime error: "
                           "Attempting to allocate already allocated variable '%s'\n",
                           line, name);
        std::exit(2);  // NOLINT(concurrency-mt-unsafe)
    }
    array.allocate(bounds);
}

}  // namespace

void swanvertlist(model::Modules& m, fortran::Io& io, float* compda_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanVertlist");
    }
    auto& g = m.swangriddata;
    auto& cd = m.swancompdata;
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const int nverts = g.nverts;
    const int nsweep = g.nsweep;
    const fortran::ArrayView<float, 2> compda(compda_, {nverts, c3.mcmvar});
    // the number of levels per wavefront
    constexpr int nlpf = 1;

    // the vertex list
    int istat = 0;
    if (!cd.vlist.allocated()) {
        try {
            cd.vlist.allocate({nverts, nsweep});
        } catch (const std::bad_alloc&) {
            istat = 1;
        }
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanVertlist: array vlist ");
        return;
    }
    fortran::Array<float, 2> dist;
    dist.allocate({nverts, nsweep});

    // the first sweep direction
    if (!(g.asort > -999.F)) {
        if (c2.varwi) {
            // the mean direction of the present wind field
            if (c3.nstatm == 1) {
                int ierr = 0;
                flfile(m, io, 5, 6, m.m_genarr.wxi.data(), m.m_genarr.wyi.data(), 0, c3.jwx2,
                       c3.jwx3, 0, c3.jwy2, c3.jwy3, c2.coswc, c2.sinwc, compda_,
                       m.m_genarr.xcgrid.data(), m.m_genarr.ycgrid.data(), m.m_genarr.kgrpnt.data(),
                       ierr);
            }
            int k = 0;
            float wdsum = 0.F;
            for (int j = 1; j <= nverts; ++j) {
                // internal vertices, exception vertices and ghost vertices only
                if (g.vmark(j) == 0 || g.vmark(j) >= g.excmark) {
                    const float wx = compda(j, c3.jwx2);
                    const float wy = compda(j, c3.jwy2);
                    if (wx != 0.F || wy != 0.F) {
                        k = k + 1;
                        wdsum = wdsum + math::atan2(wy, wx);
                    }
                }
            }
            g.asort = wdsum / static_cast<float>(k);
            swreduce(m, io, &g.asort, 1, m.m_parall.swreal, m.m_parall.swsum);
            g.asort = g.asort / static_cast<float>(m.m_parall.nproc);
        } else {
            // final attempt: sweep along x
            g.asort = 0.F;
        }
    }
    if (m.ocpcomm4.itest >= 40) {
        io.write(m.ocpcomm4.printf,
                 "(' Number of sweeps = ',i2,'; chosen wave direction for sweeping: ',f7.2,"
                 "' degrees')")
            << nsweep << ((180.F * g.asort) / c3.pi);
    }
    g.asort = g.asort - (c3.pi / static_cast<float>(nsweep));

    // the distances of the vertices along each sweep direction
    float sdir = g.asort + (c3.pi / static_cast<float>(nsweep));
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        for (int j = 1; j <= nverts; ++j) {
            dist(j, swpdir) = (vert(j).attr(SwanGridobjects::vertx) * math::cos(sdir)) +
                              (vert(j).attr(SwanGridobjects::verty) * math::sin(sdir));
        }
        sdir = sdir + (c3.pi2 / static_cast<float>(nsweep));
    }

    // the vertices by increasing distance: a selection sort
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        for (int j = 1; j <= nverts; ++j) {
            cd.vlist(j, swpdir) = j;
        }
        for (int j = 1; j <= nverts - 1; ++j) {
            // MINLOC(DIST(J:NVERTS,SWPDIR)) as gfortran computes it: from the
            // first distance that is not NaN, the first least one; J when
            // every distance is NaN, as they are when ASORT is.
            int k = j;
            int kk = j;
            while (kk <= nverts && !(dist(kk, swpdir) <= std::numeric_limits<float>::infinity())) {
                ++kk;
            }
            if (kk <= nverts) {
                k = kk;
                for (kk = kk + 1; kk <= nverts; ++kk) {
                    if (dist(kk, swpdir) < dist(k, swpdir)) {
                        k = kk;
                    }
                }
            }
            if (k != j) {
                const float rtmp = dist(j, swpdir);
                dist(j, swpdir) = dist(k, swpdir);
                dist(k, swpdir) = rtmp;
                const int itmp = cd.vlist(j, swpdir);
                cd.vlist(j, swpdir) = cd.vlist(k, swpdir);
                cd.vlist(k, swpdir) = itmp;
            }
        }
    }

    // the wavefronts, from graph levels
    allocate(io, cd.nfront, {nsweep}, 222, "nfront");
    fortran::Array<int, 1> pos;
    fortran::Array<int, 1> level;
    fortran::Array<int, 2> fid;
    pos.allocate({nverts});
    level.allocate({nverts});
    fid.allocate({nverts, nsweep});

    fortran::Fixed<int, 3> v;
    fortran::Fixed<int, 2> vu;
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        // the position of each vertex in the vertex list
        pos.fill(0);
        for (int j = 1; j <= nverts; ++j) {
            const int k = cd.vlist(j, swpdir);
            pos(k) = j;
        }

        // the levels of a directed dependency graph
        level.fill(0);
        for (int j = 1; j <= nverts; ++j) {
            const int k = cd.vlist(j, swpdir);
            int lmax = 0;
            for (int jc = 1; jc <= vert(k).noc; ++jc) {
                const int icell = vert(k).cell(jc).atti(SwanGridobjects::cellid);
                v(1) = cell(icell).atti(SwanGridobjects::cellv1);
                v(2) = cell(icell).atti(SwanGridobjects::cellv2);
                v(3) = cell(icell).atti(SwanGridobjects::cellv3);
                // the two upwave vertices
                for (int l = 1; l <= 3; ++l) {
                    if (v(l) == k) {
                        vu(1) = v(fortran::mod(l, 3) + 1);
                        vu(2) = v(fortran::mod(l + 1, 3) + 1);
                        break;
                    }
                }
                // the first neighbour, if it is upstream
                const int mm = vu(1);
                if (pos(mm) < pos(k)) {
                    lmax = std::max(lmax, level(mm));
                }
            }
            level(k) = lmax + 1;
        }

        // MAXVAL(LEVEL)
        int nlevel = std::numeric_limits<int>::min();
        for (int j = 1; j <= nverts; ++j) {
            nlevel = std::max(nlevel, level(j));
        }
        cd.nfront(swpdir) =
            static_cast<int>(std::ceil(static_cast<float>(nlevel) / static_cast<float>(nlpf)));
        if (m.ocpcomm4.itest >= 40) {
            if (nlpf == 1) {
                io.write(m.ocpcomm4.printf, "(' sweepnr= ',i2,': number of graph levels = ',i8)")
                    << swpdir << nlevel;
            } else {
                io.write(m.ocpcomm4.printf,
                         "(' sweepnr= ',i2,': number of graph levels = ',i8,"
                         "' and number of fronts = ',i8)")
                    << swpdir << nlevel << cd.nfront(swpdir);
            }
        }

        // the levels, nlpf to a front
        for (int j = 1; j <= nverts; ++j) {
            fid(j, swpdir) = ((level(j) - 1) / nlpf) + 1;
        }
    }

    // MAXVAL(NFRONT)
    int maxfr = std::numeric_limits<int>::min();
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        maxfr = std::max(maxfr, cd.nfront(swpdir));
    }
    allocate(io, cd.fptr, {maxfr + 1, nsweep}, 317, "fptr");

    // the start of each front in the front list
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        fortran::Array<int, 1> fcount;
        fcount.allocate({cd.nfront(swpdir)}, 0);
        for (int j = 1; j <= nverts; ++j) {
            const int ifront = fid(j, swpdir);
            fcount(ifront) = fcount(ifront) + 1;
        }
        cd.fptr(1, swpdir) = 1;
        for (int ifront = 1; ifront <= cd.nfront(swpdir); ++ifront) {
            cd.fptr(ifront + 1, swpdir) = cd.fptr(ifront, swpdir) + fcount(ifront);
        }
    }

    // the front list
    istat = 0;
    if (!cd.flist.allocated()) {
        try {
            cd.flist.allocate({nverts, nsweep});
        } catch (const std::bad_alloc&) {
            istat = 1;
        }
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanVertlist: array flist ");
        return;
    }
    cd.flist.fill(0);
    for (int swpdir = 1; swpdir <= nsweep; ++swpdir) {
        fortran::Array<int, 1> fill;
        fill.allocate({cd.nfront(swpdir)});
        for (int ifront = 1; ifront <= cd.nfront(swpdir); ++ifront) {
            fill(ifront) = cd.fptr(ifront, swpdir);
        }
        for (int j = 1; j <= nverts; ++j) {
            const int k = cd.vlist(j, swpdir);
            const int ifront = fid(k, swpdir);
            const int l = fill(ifront);
            cd.flist(l, swpdir) = k;
            fill(ifront) = fill(ifront) + 1;
        }
    }
}

}  // namespace barracuda::swan
