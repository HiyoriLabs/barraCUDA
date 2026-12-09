// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/swbcpt.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"

namespace barracuda::swan {
namespace {

using model::SwanGridobjects;

// DXCIRC(MINLOC(ABS(DXCIRC),1)) with DXCIRC = DX-360, DX, DX+360: the
// difference of two longitudes taken the short way round, the first one on
// a tie.
float shortest(float dx) {
    const std::array<float, 3> dxcirc = {dx - 360.F, dx, dx + 360.F};
    std::size_t loc = 0;
    for (std::size_t i = 1; i < dxcirc.size(); ++i) {
        if (std::abs(dxcirc[i]) < std::abs(dxcirc[loc])) {
            loc = i;
        }
    }
    return dxcirc[loc];
}

// A boundary point appended to FBGP, after the last as SWAN's CUBGP keeps
// it.
void append(model::MBndspec& bs, const model::Bgpdat& bgptmp) {
    if (!bs.lbgp) {
        bs.fbgp.assign(1, bgptmp);
        bs.lbgp = true;
    } else {
        bs.fbgp.push_back(bgptmp);
    }
}

}  // namespace

void swbcpt(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* xytst_, const int* kgrbnd_, float& xp2, float& yp2,
            int ibounc, int nbounc, bool& donall) {
    static int ibsp0 = 1;
    static int ibsp1 = 1;
    static int ient = 0;
    static float xp0 = 0.F;
    static float xp1 = 0.F;
    static float yp0 = 0.F;
    static float yp1 = 0.F;
    strace(m, io, ient, "SWBCPT");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    const model::Swcomm3& c3 = m.swcomm3;
    model::Swcomm4& s4 = m.swcomm4;
    model::MBndspec& bs = m.m_bndspec;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 1> xytst(xytst_, {fortran::kAssumedSize});
    const fortran::ArrayView<const int, 1> kgrbnd(kgrbnd_, {fortran::kAssumedSize});

    if (nbounc == 1) {
        msgerr(m, io, 2, "Nesting procedure does not work if file has only 1 spectrum");
    }

    int ibsp2 = c2.nbspec + ibounc;
    // Label 201: once more after the last location, for the segment that
    // closes the boundary.
    for (;;) {
        if (ibounc == 1) {
            xp0 = xp2;
            yp0 = yp2;
            ibsp0 = ibsp2;
        } else {
            float rx = 0.F;
            if (s4.kspher == 0) {
                rx = xp2 - xp1;
            } else {
                rx = shortest(xp2 - xp1);
            }
            float ry = yp2 - yp1;
            const float rl2 = (rx * rx) + (ry * ry);
            if (rl2 > 0.F) {
                rx = rx / rl2;
                ry = ry / rl2;
                if (c2.optg == 5) {
                    const model::SwanGriddata& gd = m.swangriddata;
                    auto& vert = m.swangridobjects.gridobject.vert_grid;
                    for (int ixp = 1; ixp <= gd.nverts; ++ixp) {
                        model::Verttype& v = vert(ixp);
                        if (v.atti(SwanGridobjects::vmarker) != 1 ||
                            v.atti(SwanGridobjects::vbc) != 0 || gd.vmark(ixp) >= gd.excmark) {
                            continue;
                        }
                        const float xp = v.attr(SwanGridobjects::vertx);
                        const float yp = v.attr(SwanGridobjects::verty);
                        float dx1p = 0.F;
                        float dxp2 = 0.F;
                        if (s4.kspher == 0) {
                            dx1p = xp - xp1;
                            dxp2 = xp2 - xp;
                        } else {
                            dx1p = shortest(xp - xp1);
                            dxp2 = shortest(xp2 - xp);
                        }
                        const float dy1p = yp - yp1;
                        const float dyp2 = yp2 - yp;
                        const float disxy = std::abs((rx * dy1p) - (ry * dx1p));
                        const float dotr1 = (rx * dx1p) + (ry * dy1p);
                        const float dotr2 = (rx * dxp2) + (ry * dyp2);
                        if (dotr1 >= 0.F && dotr2 >= 0.F && disxy <= 0.1F) {
                            float w2 = dotr1;
                            if (w2 < 0.001F) {
                                w2 = 0.F;
                            }
                            if (w2 > 0.999F) {
                                w2 = 1.F;
                            }
                            if (c4.itest >= 80) {
                                io.write(c4.prtest, "*") << " B.pnt" << ixp << xp << yp << w2
                                                         << ibsp2 << (1.F - w2) << ibsp1;
                            }
                            c2.nbgrpt = c2.nbgrpt + 1;
                            model::Bgpdat bgptmp;
                            if (!m.m_parall.parll) {
                                bgptmp.bgp(1) = ixp;
                            } else {
                                bgptmp.bgp(1) = gd.ivertg(ixp);
                            }
                            bgptmp.bgp(2) = 1;
                            bgptmp.bgp(3) = fortran::nint(1000.F * w2);
                            bgptmp.bgp(4) = ibsp2;
                            bgptmp.bgp(5) = fortran::nint(1000.F * (1.F - w2));
                            bgptmp.bgp(6) = ibsp1;
                            v.atti(SwanGridobjects::vbc) = 1;
                            append(bs, bgptmp);
                        }
                    }
                } else {
                    for (int igrbnd = 1; igrbnd <= c3.ngrbnd; ++igrbnd) {
                        const int ixp = kgrbnd((2 * igrbnd) - 1);
                        const int iyp = kgrbnd(2 * igrbnd);
                        if (ixp <= 0 || iyp <= 0) {
                            continue;
                        }
                        const int indxgr = kgrpnt(ixp, iyp);
                        const float xp = xcgrid(ixp, iyp);
                        const float yp = ycgrid(ixp, iyp);
                        float dx1p = 0.F;
                        float dxp2 = 0.F;
                        if (s4.kspher == 0) {
                            dx1p = xp - xp1;
                            dxp2 = xp2 - xp;
                        } else {
                            dx1p = shortest(xp - xp1);
                            dxp2 = shortest(xp2 - xp);
                        }
                        const float dy1p = yp - yp1;
                        const float dyp2 = yp2 - yp;
                        const float disxy = std::abs((rx * dy1p) - (ry * dx1p));
                        const float dotr1 = (rx * dx1p) + (ry * dy1p);
                        const float dotr2 = (rx * dxp2) + (ry * dyp2);
                        if (dotr1 >= 0.F && dotr2 >= 0.F && disxy <= 0.1F) {
                            float w2 = dotr1;
                            if (w2 < 0.001F) {
                                w2 = 0.F;
                            }
                            if (w2 > 0.999F) {
                                w2 = 1.F;
                            }
                            if (c4.itest >= 80) {
                                io.write(c4.prtest, "*") << " B.pnt" << ixp << xp << yp << w2
                                                         << ibsp2 << (1.F - w2) << ibsp1;
                            }
                            c2.nbgrpt = c2.nbgrpt + 1;
                            model::Bgpdat bgptmp;
                            bgptmp.bgp(1) = indxgr;
                            bgptmp.bgp(2) = 1;
                            bgptmp.bgp(3) = fortran::nint(1000.F * w2);
                            bgptmp.bgp(4) = ibsp2;
                            bgptmp.bgp(5) = fortran::nint(1000.F * (1.F - w2));
                            bgptmp.bgp(6) = ibsp1;
                            append(bs, bgptmp);
                            if (s4.nptst > 0) {
                                // The loop runs on SWCOMM4's IPTST.
                                for (s4.iptst = 1; s4.iptst <= s4.nptst; ++s4.iptst) {
                                    if (ixp == xytst((2 * s4.iptst) - 1) + m.m_parall.mxf - 1 &&
                                        iyp == xytst(2 * s4.iptst) + m.m_parall.myf - 1) {
                                        io.write(c4.prtest, "(' B.pnt', 2I5, 2F9.0, F6.3, 2I3)")
                                            << (ixp - 1) << (iyp - 1) << (xp + c2.xoffs)
                                            << (yp + c2.yoffs) << w2 << ibsp2 << ibsp1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        xp1 = xp2;
        yp1 = yp2;
        ibsp1 = ibsp2;
        if (ibounc != nbounc || donall) {
            return;
        }
        donall = true;
        xp2 = xp0;
        yp2 = yp0;
        ibsp2 = ibsp0;
    }
}

}  // namespace barracuda::swan
