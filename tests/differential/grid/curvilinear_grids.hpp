#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Curvilinear computational grids with wet and dry points, and the outline
// that CGBOUN draws around the wet ones, for the tests of the routines that
// locate a point in the grid.

#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "fortran/io.hpp"
#include "grid/cgboun.hpp"
#include "grid/validbp.hpp"
#include "model/modules.hpp"

namespace barracuda::differential {

struct CurvilinearGrid {
    int mxc = 0;
    int myc = 0;
    std::vector<float> xcgrid;
    std::vector<float> ycgrid;
    // KGRPNT, with the wet points numbered from 2, and their outline: NGRBND
    // pairs (IX,IY) in KGRBND, each outline ending in (0,0).
    std::vector<int> kgrpnt;
    std::vector<int> kgrbnd;
    int ngrbnd = 0;

    [[nodiscard]] std::size_t at(int ix, int iy) const {
        return static_cast<std::size_t>(((iy - 1) * mxc) + ix - 1);
    }
    [[nodiscard]] float x(int ix, int iy) const { return xcgrid[at(ix, iy)]; }
    [[nodiscard]] float y(int ix, int iy) const { return ycgrid[at(ix, iy)]; }
    [[nodiscard]] bool wet(int ix, int iy) const { return kgrpnt[at(ix, iy)] > 1; }
};

// Wets the points of g that are above 1 in mask, in Fortran order. Each
// that is not a valid boundary or inner point is dried, since CGBOUN would
// remove it with a message; the rest are numbered from 2 as CGINIT does,
// and CGBOUN draws their outline.
inline void set_mask(CurvilinearGrid& g, const std::vector<int>& mask) {
    model::Modules m{};
    m.swcomm3.mxc = g.mxc;
    m.swcomm3.myc = g.myc;
    fortran::Io io;
    g.kgrpnt = mask;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int iy = 1; iy <= g.myc; ++iy) {
            for (int ix = 1; ix <= g.mxc; ++ix) {
                int& k = g.kgrpnt[g.at(ix, iy)];
                int wnp = 0;
                if (k > 1 && !swan::validbp(m, io, ix, iy, g.kgrpnt.data(), wnp)) {
                    k = 1;
                    changed = true;
                }
            }
        }
    }
    int mcgrd = 1;
    for (int& k : g.kgrpnt) {
        k = k > 1 ? ++mcgrd : 1;
    }
    m.swcomm3.mcgrd = mcgrd;
    g.kgrbnd.assign((4 * static_cast<std::size_t>(g.mxc) * static_cast<std::size_t>(g.myc)) + 8, 0);
    swan::cgboun(m, io, g.kgrpnt.data(), g.kgrbnd.data());
    g.ngrbnd = m.swcomm3.ngrbnd;
}

// An mxc by myc grid with point (ix, iy) at f(ix, iy), all wet.
inline CurvilinearGrid make_grid(int mxc, int myc,
                                 const std::function<std::pair<double, double>(int, int)>& f) {
    CurvilinearGrid g;
    g.mxc = mxc;
    g.myc = myc;
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const auto [x, y] = f(ix, iy);
            g.xcgrid.push_back(static_cast<float>(x));
            g.ycgrid.push_back(static_cast<float>(y));
        }
    }
    set_mask(g, std::vector<int>(g.xcgrid.size(), 2));
    return g;
}

// A smoothly curved mxc by myc grid, all wet.
inline CurvilinearGrid curved_grid(int mxc, int myc) {
    return make_grid(mxc, myc, [mxc, myc](int ix, int iy) {
        const double u = static_cast<double>(ix - 1) / (mxc - 1);
        const double v = static_cast<double>(iy - 1) / (myc - 1);
        return std::pair{(3000. * u) + (400. * std::sin(2.5 * v)) + (150. * u * v),
                         (2000. * v) + (300. * std::sin(3. * u)) + (500. * u)};
    });
}

// An annular sector, all wet: mxc rings 300 m apart from a radius of 500 m,
// and myc rays dt radians apart from 0.3 radians.
inline CurvilinearGrid polar_grid(int mxc, int myc, double dt) {
    return make_grid(mxc, myc, [dt](int ix, int iy) {
        const double r = 500. + (300. * (ix - 1));
        const double t = 0.3 + (dt * (iy - 1));
        return std::pair{r * std::cos(t), r * std::sin(t)};
    });
}

// The mask of the CGBOUN test for a 10 by 8 grid: two islands split by a
// dry column at ix 8, the larger one with a 2 by 2 hole and a notch in its
// lower edge.
inline std::vector<int> islands_and_holes() {
    std::vector<int> mask;
    for (int iy = 1; iy <= 8; ++iy) {
        for (int ix = 1; ix <= 10; ++ix) {
            const bool hole = ix >= 4 && ix <= 5 && iy >= 4 && iy <= 5;
            const bool notch = ix == 3 && iy == 1;
            mask.push_back(hole || notch || ix == 8 ? 1 : 2);
        }
    }
    return mask;
}

// One outline in KGRBND, as (IX,IY) pairs.
using Outline = std::vector<std::pair<int, int>>;

// The outlines in KGRBND, each ending in a separator.
inline std::vector<Outline> split(const std::vector<int>& kgrbnd, int ngrbnd) {
    std::vector<Outline> outlines(1);
    for (std::size_t n = 0; n < static_cast<std::size_t>(ngrbnd); ++n) {
        if (kgrbnd[2 * n] == 0) {
            outlines.emplace_back();
        } else {
            outlines.back().emplace_back(kgrbnd[2 * n], kgrbnd[(2 * n) + 1]);
        }
    }
    outlines.pop_back();
    return outlines;
}

// KGRBND of the outlines, each ending in a separator unless the last one
// has none.
inline std::vector<int> join(const std::vector<Outline>& outlines, bool last_separator) {
    std::vector<int> kgrbnd;
    for (std::size_t n = 0; n < outlines.size(); ++n) {
        for (const auto& [ix, iy] : outlines[n]) {
            kgrbnd.push_back(ix);
            kgrbnd.push_back(iy);
        }
        if (last_separator || n + 1 < outlines.size()) {
            kgrbnd.push_back(0);
            kgrbnd.push_back(0);
        }
    }
    return kgrbnd;
}

// Sets the module state that locating a point in g reads: MXC, MYC, NGRBND,
// and XCLMIN, XCLMAX, YCLMIN and YCLMAX, the extent of the wet points, as
// CGINIT computes it.
inline void set_grid(model::Modules& m, const CurvilinearGrid& g) {
    m.swcomm3.mxc = g.mxc;
    m.swcomm3.myc = g.myc;
    m.swcomm3.ngrbnd = g.ngrbnd;
    model::MParall& par = m.m_parall;
    par.xclmin = 1.E09F;
    par.yclmin = 1.E09F;
    par.xclmax = -1.E09F;
    par.yclmax = -1.E09F;
    for (int ix = 1; ix <= g.mxc; ++ix) {
        for (int iy = 1; iy <= g.myc; ++iy) {
            if (g.wet(ix, iy)) {
                if (g.x(ix, iy) < par.xclmin) {
                    par.xclmin = g.x(ix, iy);
                }
                if (g.y(ix, iy) < par.yclmin) {
                    par.yclmin = g.y(ix, iy);
                }
                if (g.x(ix, iy) > par.xclmax) {
                    par.xclmax = g.x(ix, iy);
                }
                if (g.y(ix, iy) > par.yclmax) {
                    par.yclmax = g.y(ix, iy);
                }
            }
        }
    }
}

}  // namespace barracuda::differential
