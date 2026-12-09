// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "grid/cginit.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <new>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "grid/cgboun.hpp"
#include "grid/numstr.hpp"
#include "grid/swdecomp.hpp"
#include "grid/swdim.hpp"
#include "grid/txpbla.hpp"
#include "service/swcopi.hpp"

namespace barracuda::swan {
namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

// The intrinsic assignment lhs = rhs to an allocatable array: gfortran
// reallocates lhs with the bounds of rhs unless lhs already has its shape.
template <typename T, std::size_t Rank>
void assign(fortran::Array<T, Rank>& lhs, const fortran::Array<T, Rank>& rhs) {
    bool conforms = lhs.allocated();
    for (std::size_t d = 0; conforms && d < Rank; ++d) {
        conforms = fortran::Bounds(lhs.lbound(d), lhs.ubound(d)).extent() ==
                   fortran::Bounds(rhs.lbound(d), rhs.ubound(d)).extent();
    }
    if (!conforms) {
        std::array<fortran::Bounds, Rank> bounds;
        for (std::size_t d = 0; d < Rank; ++d) {
            bounds[d] = {rhs.lbound(d), rhs.ubound(d)};
        }
        lhs.allocate(bounds);
    }
    std::copy_n(rhs.data(), rhs.size(), lhs.data());
}

}  // namespace

void cginit(model::Modules& m, fortran::Io& io, bool* logcom_) {
    static int ient = 0;
    strace(m, io, ient, "CGINIT");
    const fortran::ArrayView<bool, 1> logcom(logcom_, {7});
    const model::Swcomm3& c3 = m.swcomm3;
    model::MGenarr& g = m.m_genarr;
    model::MParall& p = m.m_parall;
    model::SwanGriddata& gd = m.swangriddata;

    // --- Calculation of computational grid dimension ***
    if (!p.kgrpgl.allocated()) {
        p.kgrpgl.allocate({c3.mxc, c3.myc});
    }

    swdim(m, io, p.kgrpgl.data(), g.depth.data(), g.xcgrid.data(), g.ycgrid.data());

    // --- call CGBOUN to determine computational grid outline
    fortran::Array<int, 1> iarr;
    if (c3.oned) {
        if (!p.kgrbgl.allocated()) {
            p.kgrbgl.allocate({4});
        }
        cgboun(m, io, p.kgrpgl.data(), p.kgrbgl.data());
    } else {
        if (!iarr.allocated()) {
            iarr.allocate({static_cast<fortran::Index>(2 * c3.mcgrd)});
        }
        cgboun(m, io, p.kgrpgl.data(), iarr.data());
        if (c3.ngrbnd > 0) {
            if (!p.kgrbgl.allocated()) {
                p.kgrbgl.allocate({static_cast<fortran::Index>(2 * c3.ngrbnd)});
            }
            swcopi(m, io, iarr.data(), p.kgrbgl.data(), 2 * c3.ngrbnd);
        } else {
            if (!p.kgrbgl.allocated()) {
                p.kgrbgl.allocate({0});
            }
        }
    }
    p.ngrbgl = c3.ngrbnd;

    // --- Carry out domain decomposition meant for
    //     distributed-memory approach
    swdecomp(m, io);
    if (stpnow(m, io)) {
        return;
    }

    // --- Create copy of parts of KGRPGL for each subdomain -> KGRPNT
    if (!g.kgrpnt.allocated()) {
        g.kgrpnt.allocate({c3.mxc, c3.myc});
    }
    g.kgrpnt.fill(1);
    int mcgrdl = 1;
    for (int ix = p.mxf; ix <= p.mxl; ++ix) {
        for (int iy = p.myf; iy <= p.myl; ++iy) {
            const int indx = p.kgrpgl(ix, iy);
            if (indx != 1) {
                mcgrdl = mcgrdl + 1;
                g.kgrpnt(ix - p.mxf + 1, iy - p.myf + 1) = mcgrdl;
            }
        }
    }

    // --- Create copies of parts of XCGRID, YCGRID for each subdomain
    if (!p.xgrdgl.allocated()) {
        p.xgrdgl.allocate({p.mxcgl, p.mycgl});
    }
    if (!p.ygrdgl.allocated()) {
        p.ygrdgl.allocate({p.mxcgl, p.mycgl});
    }
    assign(p.xgrdgl, g.xcgrid);
    assign(p.ygrdgl, g.ycgrid);
    g.xcgrid.deallocate();
    g.ycgrid.deallocate();
    g.xcgrid.allocate({c3.mxc, c3.myc});
    g.ycgrid.allocate({c3.mxc, c3.myc});
    for (int ix = p.mxf; ix <= p.mxl; ++ix) {
        for (int iy = p.myf; iy <= p.myl; ++iy) {
            g.xcgrid(ix - p.mxf + 1, iy - p.myf + 1) = p.xgrdgl(ix, iy);
            g.ycgrid(ix - p.mxf + 1, iy - p.myf + 1) = p.ygrdgl(ix, iy);
        }
    }

    // --- Computation of XCLMIN, XCLMAX, YCLMIN, YCLMAX
    p.xclmin = 1.E09F;
    p.yclmin = 1.E09F;
    p.xclmax = -1.E09F;
    p.yclmax = -1.E09F;
    for (int ix = 1; ix <= c3.mxc; ++ix) {
        for (int iy = 1; iy <= c3.myc; ++iy) {
            if (g.kgrpnt(ix, iy) > 1) {
                if (g.xcgrid(ix, iy) < p.xclmin) {
                    p.xclmin = g.xcgrid(ix, iy);
                }
                if (g.ycgrid(ix, iy) < p.yclmin) {
                    p.yclmin = g.ycgrid(ix, iy);
                }
                if (g.xcgrid(ix, iy) > p.xclmax) {
                    p.xclmax = g.xcgrid(ix, iy);
                }
                if (g.ycgrid(ix, iy) > p.yclmax) {
                    p.yclmax = g.ycgrid(ix, iy);
                }
            }
        }
    }

    // --- Create copy of parts of KGRBGL for each subdomain -> KGRBND
    if (c3.ngrbnd > 0) {
        if (p.parll) {
            iarr.fill(0);
            cgboun(m, io, g.kgrpnt.data(), iarr.data());
            if (!g.kgrbnd.allocated()) {
                g.kgrbnd.allocate({static_cast<fortran::Index>(2 * c3.ngrbnd)});
            }
            if (c3.ngrbnd > 0) {
                swcopi(m, io, iarr.data(), g.kgrbnd.data(), 2 * c3.ngrbnd);
            }
        } else {
            if (!g.kgrbnd.allocated()) {
                g.kgrbnd.allocate({static_cast<fortran::Index>(2 * c3.ngrbnd)});
            }
            assign(g.kgrbnd, p.kgrbgl);
        }
    } else {
        if (!g.kgrbnd.allocated()) {
            g.kgrbnd.allocate({0});
        }
    }
    if (iarr.allocated()) {
        iarr.deallocate();
    }

    int istat = 0;
    if (!g.ac2.allocated()) {
        try {
            g.ac2.allocate({c3.mdc, c3.msc, c3.mcgrd});
        } catch (const std::bad_alloc&) {
            istat = kAllocationFailure;
        }
    }
    if (istat != 0) {
        const fortran::Character<20> chars = numstr(istat, model::Ocpcomm4::rnan, "(I6)");
        int if1 = 0;
        int il1 = 0;
        txpbla(chars.view(), if1, il1);
        const fortran::Character<80> msgstr("Allocation problem: array AC2 and return code is " +
                                            std::string(chars.substr(if1, il1)));
        msgerr(m, io, 4, msgstr.view());
        return;
    }
    g.ac2.fill(0.F);
    logcom(6) = true;

    // Note: piece of code w.r.t. defining COMPGRID has been
    //       moved to command CGRID in routine SWREAD!

    // --- the following arrays for unstructured grids are allocated
    //     as empty ones
    if (!gd.xcugrd.allocated()) {
        gd.xcugrd.allocate({0});
    }
    if (!gd.ycugrd.allocated()) {
        gd.ycugrd.allocate({0});
    }
    if (!gd.vmark.allocated()) {
        gd.vmark.allocate({0});
    }
}

}  // namespace barracuda::swan
