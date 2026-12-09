// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "boundary/swboun.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <vector>

#include "boundary/bcfile.hpp"
#include "boundary/bcwamn.hpp"
#include "boundary/bcww3n.hpp"
#include "boundary/bounpt.hpp"
#include "boundary/swanbndstruc.hpp"
#include "boundary/swanbpntlist.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/ocpmix.hpp"
#include "command/wrnkey.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "grid/cvmesh.hpp"
#include "grid/swanfindpoint.hpp"
#include "mathlib/math.hpp"
#include "service/readxy.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {
namespace {

using model::SwanGridobjects;

// SIZE(a, dim) of an array, dim from 1.
template <typename T, std::size_t Rank>
int size_of(const fortran::Array<T, Rank>& a, std::size_t dim) {
    return static_cast<int>((a.ubound(dim - 1) - a.lbound(dim - 1)) + 1);
}

// MINLOC(ABS(V-I)) of the n values value(1), ..., value(n): the first
// position of the value nearest i, or 0 when n is 0, as gfortran gives it.
template <typename Value>
int minloc_nearest(int n, int i, const Value& value) {
    int pos = 0;
    int least = 0;
    for (int r = 1; r <= n; ++r) {
        const int d = std::abs(value(r) - i);
        if (pos == 0 || d < least) {
            least = d;
            pos = r;
        }
    }
    return pos;
}

// Whether jbg numbers a boundary polygon, a column of BLIST. SWAN reads
// BLIST(:,JBG) and NBPT(JBG) also where it does not, outside both arrays:
// JBG is 0 at a vertex inside the grid, -1 for a point outside it or the
// vertex index 0, and BPOL read outside VERT for an index past the vertices.
// The port takes zeros there, a polygon without vertices.
bool polygon(const model::SwanCompdata& cd, int jbg) {
    return jbg >= 1 && jbg <= size_of(cd.blist, 2) &&
           jbg <= static_cast<int>(decltype(cd.nbpt)::kSize);
}

// NBPT(JBG), the number of vertices of polygon jbg.
int nbpt_of(const model::SwanCompdata& cd, int jbg) {
    return polygon(cd, jbg) ? cd.nbpt(jbg) : 0;
}

// MINLOC(ABS(BLIST(:,JBG)-IXG)): the first position in polygon jbg of the
// vertex nearest ixg in number, ixg's own where it lies on the polygon.
int minloc_blist(const model::SwanCompdata& cd, int jbg, int ixg) {
    const bool listed = polygon(cd, jbg);
    return minloc_nearest(size_of(cd.blist, 1), ixg,
                          [&cd, jbg, listed](int ip) { return listed ? cd.blist(ip, jbg) : 0; });
}

// The boundary vertex whose global index is ixg gets a boundary condition,
// where BVERTG lists it.
void set_vbc(model::Modules& m, int ixg) {
    const model::SwanCompdata& cd = m.swancompdata;
    // ITMP = MINLOC(ABS(bvertg(:,2)-IXG)), which is 0 for an empty BVERTG,
    // where SWAN reads BVERTG(0,2) outside the array.
    const int k =
        minloc_nearest(size_of(cd.bvertg, 1), ixg, [&cd](int r) { return cd.bvertg(r, 2); });
    if (k >= 1 && cd.bvertg(k, 2) == ixg) {
        const int ix = cd.bvertg(k, 1);
        m.swangridobjects.gridobject.vert_grid(ix).atti(SwanGridobjects::vbc) = 1;
    }
}

// A file node appended to FBNDFIL, after the last as SWBOUN's CUBFL keeps it.
void append(model::MBndspec& b, const model::Bspcdat& node) {
    if (!b.lbfils) {
        b.fbndfil.assign(1, node);
        b.lbfils = true;
    } else {
        b.fbndfil.push_back(node);
    }
}

}  // namespace

void swboun(model::Modules& m, fortran::Io& io, const float* xcgrid_, const float* ycgrid_,
            const int* kgrpnt_, const int* xytst_, const int* kgrbnd_) {
    static int ient = 0;
    static bool bnddone = false;
    strace(m, io, ient, "SWBOUN");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::MBndspec& b = m.m_bndspec;
    const model::SwanGriddata& gd = m.swangriddata;
    model::SwanCompdata& cd = m.swancompdata;
    const model::MParall& par = m.m_parall;
    auto& filenm = m.ocpcomm2.filenm;
    // point to vertex objects
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {c3.mxc, c3.myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {c3.mxc, c3.myc});
    // DONALL matters only to a nesting file, for which it is read.
    bool donall = false;

    // The parameters of a boundary spectrum, after HS (BOUNDSPEC ... PAR).
    const auto spectrum_parameters = [&](std::string_view spreading_message) {
        inreal(m, io, "HS", c3.spparm(1), "REQ", 0.F);
        inkeyw(m, io, "STA", " ");
        inreal(m, io, "PER", c3.spparm(2), "REQ", 0.F);
        inreal(m, io, "DIR", c3.spparm(3), "REQ", 0.F);
        if (c3.dshape == 1) {
            inreal(m, io, "DD", c3.spparm(4), "STA", 30.F);
            if ((c3.spparm(4) > 360.F || c3.spparm(4) < 0.F) &&
                !eqreal(m, io, c3.spparm(4), m.swcomm1.ovexcv(16))) {
                msgerr(m, io, 2, spreading_message);
            }
        } else {
            inreal(m, io, "DD", c3.spparm(4), "STA", 2.F);
            if (c3.spparm(4) <= 0.F) {
                msgerr(m, io, 2, "Power of cosine is less or equal to zero");
            }
            if (!c3.lspnar && ((c3.spparm(4) * (c3.ddir * c3.ddir)) / 2.F) > 1.F) {
                msgerr(m, io, 2, "distribution too narrow to be represented properly");
                io.write(c4.printf, "(' Advise: choose Dtheta < ', F8.3, ' degr')")
                    << (math::sqrt(2.F / c3.spparm(4)) * 180.F) / c3.pi;
                c3.lspnar = true;
            }
        }
    };
    // A spectrum node appended to FBS, after the last as SWBOUN's CUBS keeps
    // it.
    const auto add_spectrum = [&] {
        model::Bsdat node;
        node.nbs = c2.nbspec;
        node.fshape = c3.fshape;
        node.dshape = c3.dshape;
        for (int i = 1; i <= 4; ++i) {
            node.spparm(i) = c3.spparm(i);
        }
        if (!b.lbs) {
            b.fbs.assign(1, node);
            b.lbs = true;
        } else {
            b.fbs.push_back(node);
        }
    };
    const auto add_point = [&](const std::array<int, 6>& bgp) {
        model::Bgpdat node;
        for (int i = 1; i <= 6; ++i) {
            node.bgp(i) = bgp[static_cast<std::size_t>(i - 1)];
        }
        if (!b.lbgp) {
            b.fbgp.assign(1, node);
            b.lbgp = true;
        } else {
            b.fbgp.push_back(node);
        }
    };
    // The checks and the set-up before the boundary is given; false when
    // SWAN goes to label 900.
    const auto ready = [&] {
        if (c3.mxc <= 0 && c2.optg != 5) {
            msgerr(m, io, 3, " command CGRID must precede this command");
            return false;
        }
        if (c3.mcgrd <= 1 && gd.nverts <= 0) {
            msgerr(m, io, 3, " command READ BOT or READ UNSTRUC must precede this command");
            return false;
        }
        if (!b.alobnd) {
            c2.nbgrpt = 0;
            c2.nbspec = 0;
            c2.nbfils = 0;
            m.m_parall.nbggl = 0;
            b.alobnd = true;
        }
        return true;
    };

    if (!bnddone) {
        if (c2.optg == 5) {
            // in case of unstructured grid, make list of boundary points in
            // ascending order
            swanbpntlist(m, io);
            if (stpnow(m, io)) {
                return;
            }
            if (c4.itest >= 50 && par.iammaster) {
                const int nb = size_of(cd.blist, 1);
                int k = size_of(cd.blist, 2);
                if (!par.parll) {
                    k = 1;
                }
                io.write(c4.prtest, "*") << "test BLIST of the sea/mainland boundary ";
                int kountr = 0;
                for (int ipp = 1; ipp <= k; ++ipp) {
                    for (int ip = 1; ip <= nb; ++ip) {
                        const int ii = cd.blist(ip, ipp);
                        if (ii > 0) {
                            // SWAN reads VM before it tests II, so also where
                            // II is 0, past the polygon's last vertex, and
                            // VMARK(0) lies outside VMARK; it uses VM only
                            // here.
                            const int vm = par.parll ? cd.bmark(ip, ipp) : gd.vmark(ii);
                            kountr = kountr + 1;
                            io.write(c4.prtest, "(A,2I7,2F18.9,I7)")
                                << " I, BLIST(I), X, Y, bound marker " << kountr << ii
                                << gd.xcugrdgl(ii) + c2.xoffs << gd.ycugrdgl(ii) + c2.yoffs << vm;
                        }
                    }
                }
            }
            // store global indices of boundary vertices in own subdomain
            const auto count = [&gd](const auto& mask) {
                // COUNT(MASK=mask(vmark))
                int n = 0;
                for (int ip = 1; ip <= size_of(gd.vmark, 1); ++ip) {
                    if (mask(gd.vmark(ip))) {
                        n = n + 1;
                    }
                }
                return n;
            };
            if (par.parll) {
                const int nb =
                    gd.nverts - count([&gd](int v) { return v == 0 || v >= gd.excmark; });
                cd.bvertg.allocate({nb, 2});
                int k = 0;
                for (int ip = 1; ip <= gd.nverts; ++ip) {
                    if (gd.vmark(ip) != 0 && gd.vmark(ip) < gd.excmark) {
                        k = k + 1;
                        cd.bvertg(k, 1) = ip;
                        cd.bvertg(k, 2) = gd.ivertg(ip);
                    }
                }
            } else {
                const int nb = gd.nverts - count([](int v) { return v == 0; });
                cd.bvertg.allocate({nb, 2});
                int k = 0;
                for (int ip = 1; ip <= gd.nverts; ++ip) {
                    if (gd.vmark(ip) != 0) {
                        k = k + 1;
                        cd.bvertg(k, 1) = ip;
                        cd.bvertg(k, 2) = ip;
                    }
                }
            }
        } else {
            swanbndstruc(m, io, xcgrid_, ycgrid_);
        }
        bnddone = true;
    }

    inkeyw(m, io, "REQ", " ");
    if (keywis(m, io, "SHAP")) {
        inkeyw(m, io, "STA", "JON");
        if (keywis(m, io, "JON")) {
            c3.fshape = 2;
            inreal(m, io, "GAMMA", c3.pshape(1), "STA", 3.3F);
        } else if (keywis(m, io, "BIN")) {
            c3.fshape = 3;
        } else if (keywis(m, io, "PM")) {
            c3.fshape = 1;
        } else if (keywis(m, io, "GAUS")) {
            c3.fshape = 4;
            inreal(m, io, "SIGFR", c3.sigmag, "STA", 0.01F);
            c3.pshape(2) = c3.pi2 * c3.sigmag;
        } else if (keywis(m, io, "TMA")) {
            c3.fshape = 5;
            inreal(m, io, "GAMMA", c3.pshape(1), "STA", 3.3F);
            inreal(m, io, "D", c3.pshape(3), "REQ", 0.F);
        }
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "MEAN")) {
            c3.fshape = -c3.fshape;
        } else {
            ignore(m, io, "PEAK");
        }
        ignore(m, io, "DSPR");
        inkeyw(m, io, "STA", "POW");
        if (keywis(m, io, "DEGR")) {
            c3.dshape = 1;
        } else {
            ignore(m, io, "POW");
            c3.dshape = 2;
        }
        if (c4.itest >= 30) {
            io.write(c4.printf, "(' Shape of inc. spectrum, Freq:', I2, ' ; Dir:', I2)")
                << c3.fshape << c3.dshape;
        }
    } else if (keywis(m, io, "WAMN")) {
        // SWAN in WAM nesting
        if (!ready()) {
            return;
        }
        if (c2.optg == 5) {
            msgerr(m, io, 2, " WAM b.c. are not supported in unstructured grid");
            return;
        }
        c2.nbfils = c2.nbfils + 1;
        model::Bspcdat bfltmp;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        bcwamn(m, io, filenm.view(), "NEST", bfltmp, xcgrid_, ycgrid_, kgrpnt_, xytst_);
        if (stpnow(m, io)) {
            return;
        }
        append(b, bfltmp);
    } else if (keywis(m, io, "WW3") || keywis(m, io, "WWIII")) {
        // SWAN in WAVEWATCH III nesting
        if (!ready()) {
            return;
        }
        if (c2.optg == 5) {
            msgerr(m, io, 2, " WWIII b.c. are not supported in unstructured grid");
            return;
        }
        c2.nbfils = c2.nbfils + 1;
        model::Bspcdat bfltmp;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        bcww3n(m, io, filenm.view(), "NEST", bfltmp, xcgrid_, ycgrid_, kgrpnt_, xytst_, kgrbnd_);
        if (stpnow(m, io)) {
            return;
        }
        append(b, bfltmp);
    } else if (keywis(m, io, "NE")) {
        // Nesting SWAN model in larger SWAN model
        if (!ready()) {
            return;
        }
        c2.nbfils = c2.nbfils + 1;
        model::Bspcdat bfltmp;
        incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
        // An open nesting boundary stays open; a closed one (the default)
        // joins the last point to the first.
        inkeyw(m, io, "STA", "CLOS");
        if (keywis(m, io, "OPEN")) {
            donall = true;
        } else if (keywis(m, io, "CLOS")) {
            donall = false;
        } else {
            // SWAN leaves DONALL undefined here.
            wrnkey(m, io);
        }
        bcfile(m, io, filenm.view(), "NEST", bfltmp, xcgrid_, ycgrid_, kgrpnt_, xytst_, kgrbnd_,
               donall);
        if (stpnow(m, io)) {
            return;
        }
        append(b, bfltmp);
    } else {
        // BOUNDSPEC
        if (!ready()) {
            return;
        }
        inkeyw(m, io, "REQ", " ");
        if (keywis(m, io, "STAT")) {
            msgerr(m, io, 1, "keyword STAT ignored");
            inkeyw(m, io, "REQ", " ");
        }
        int kountr = 0;
        // The boundary points in order, (JX, JY) for each, as SWAN's list
        // from FRST.
        std::vector<std::array<int, 2>> points;
        const auto add_xy = [&](int jx, int jy) {
            kountr = kountr + 1;
            points.push_back({jx, jy});
        };
        if (keywis(m, io, "SEG")) {
            inkeyw(m, io, "STA", "XY");
            // SWAN leaves LOCGRI undefined after another keyword.
            bool locgri = false;
            if (keywis(m, io, "XY") || keywis(m, io, "LOC")) {
                locgri = true;
            } else if (keywis(m, io, "IJ") || keywis(m, io, "GRI")) {
                locgri = false;
            } else {
                wrnkey(m, io);
            }
            int ix1 = 1;
            int iy1 = 1;
            int ix2 = 0;
            int iy2 = 0;
            // XC and YC are CVMESH's. SWAN prints them for IJ too, where
            // they keep the zero that -finit-local-zero starts them at.
            float xc = 0.F;
            float yc = 0.F;
            bool lfrst1 = true;
            // On an unstructured grid: the segment points' vertices, with
            // their global indices, and the walk along BLIST between them.
            int ixg1 = 0;
            int ixg2 = 0;
            int jbg = 0;
            int ixb1 = 0;
            int ixb2 = 0;
            int ixi = 0;
            float det = 0.F;
            // VERT(IV)%ATTI(I) of a vertex the command gives, which SWAN reads
            // outside VERT for an index past the grid's vertices; 0 here.
            const auto vertex_atti = [&vert](int iv, int i) {
                return (iv >= 1 && iv <= vert.size()) ? vert(iv).atti(i) : 0;
            };
            // XCUGRDGL(I) or YCUGRDGL(I) of a segment point, which SWAN reads
            // outside the array for a point outside the grid (I = -1) or an
            // invalid vertex index; 0 here.
            const auto coordinate = [](const fortran::Array<float, 1>& a, int i) {
                return (i >= a.lbound() && i <= a.ubound()) ? a(i) : 0.F;
            };
            for (;;) {
                if (locgri) {
                    float xp = 0.F;
                    float yp = 0.F;
                    readxy(m, io, "XP", "YP", xp, yp, "REP", -1.E10F, -1.E10F);
                    if (xp < -.9E10F) {
                        break;
                    }
                    if (c2.optg != 5) {
                        cvmesh(m, io, xp, yp, xc, yc, kgrpnt_, xcgrid_, ycgrid_, kgrbnd_);
                        ix2 = fortran::nint(xc) + 1;
                        iy2 = fortran::nint(yc) + 1;
                        if (!bounpt(m, io, ix2, iy2, kgrpnt_)) {
                            msgerr(m, io, 2, "invalid boundary point");
                            io.write(c4.prtest, "(' segment point ', 2F10.2, ' grid ', 2F8.2, 2I4)")
                                << xp + c2.xoffs << yp + c2.yoffs << xc << yc << ix2 << iy2;
                        }
                    } else {
                        swanfindpoint(m, io, xp, yp, ix2);
                        if (par.parll) {
                            if (ix2 > 0) {
                                ixg2 = gd.ivertg(ix2);
                            } else {
                                ixg2 = -999;
                            }
                            swreduce(m, io, &ixg2, 1, par.swint, par.swmax);
                        } else {
                            ixg2 = ix2;
                        }
                        if (ixg2 < 0) {
                            fortran::Character<80> msgstr;
                            fortran::write_internal(msgstr.span(), "(A,F12.4,A,F12.4,A)")
                                << " Boundary point (" << xp + c2.xoffs << "," << yp + c2.yoffs
                                << ") not part of computational grid";
                            msgerr(m, io, 2, msgstr.trimmed());
                        }
                        if (ix2 > 0 && vertex_atti(ix2, SwanGridobjects::vmarker) != 1) {
                            fortran::Character<80> msgstr;
                            fortran::write_internal(msgstr.span(), "(A,F12.4,A,F12.4,A)")
                                << " Vertex (" << xp + c2.xoffs << "," << yp + c2.yoffs
                                << ") is not a valid boundary point";
                            msgerr(m, io, 2, msgstr.trimmed());
                        }
                    }
                } else {
                    if (c2.optg != 5) {
                        inintg(m, io, "I", ix2, "REP", -1);
                        if (ix2 < 0) {
                            break;
                        }
                        inintg(m, io, "J", iy2, "REQ", 0);
                        ix2 = ix2 + 1;
                        iy2 = iy2 + 1;
                    } else {
                        inintg(m, io, "K", ixg2, "REP", -1);
                        if (ixg2 < 0) {
                            break;
                        }
                        if (ixg2 <= 0 || ixg2 > gd.nvertsg) {
                            fortran::Character<80> msgstr;
                            fortran::write_internal(msgstr.span(), "(I4,A)")
                                << ixg2 << " is not a valid vertex index";
                            msgerr(m, io, 2, msgstr.trimmed());
                        }
                        if (par.parll) {
                            // ITMP = MINLOC(ABS(ivertg-IXG2))
                            ix2 = minloc_nearest(size_of(gd.ivertg, 1), ixg2,
                                                 [&gd](int ip) { return gd.ivertg(ip); });
                            if (gd.ivertg(ix2) != ixg2) {
                                ix2 = -1;
                            }
                        } else {
                            ix2 = ixg2;
                        }
                        if (ix2 > 0 && vertex_atti(ix2, SwanGridobjects::vmarker) != 1) {
                            fortran::Character<80> msgstr;
                            fortran::write_internal(msgstr.span(), "(A,I4,A)")
                                << " Vertex with index " << ixg2
                                << " is not a valid boundary point";
                            msgerr(m, io, 2, msgstr.trimmed());
                        }
                    }
                }
                if (c4.itest >= 80 && c2.optg != 5) {
                    io.write(c4.prtest, "(' segment point ', 2F10.2, ' grid ', 2F8.2, 2I4)")
                        << xcgrid(ix2, iy2) + c2.xoffs << ycgrid(ix2, iy2) + c2.yoffs << xc << yc
                        << ix2 - 1 << iy2 - 1;
                }
                if (c2.optg != 5) {
                    // the points of the computational grid from the previous
                    // segment point to this one
                    if (ix2 > 0 && ix2 <= c3.mxc && iy2 > 0 && iy2 <= c3.myc) {
                        int mm = 0;
                        if (lfrst1) {
                            mm = 1;
                            lfrst1 = false;
                        } else {
                            mm = std::max(std::abs(ix2 - ix1), std::abs(iy2 - iy1));
                        }
                        for (int ip = 1; ip <= mm; ++ip) {
                            const float rr = static_cast<float>(ip) / static_cast<float>(mm);
                            int ix = 0;
                            int iy = 0;
                            if (!c3.oned) {
                                ix = ix1 + fortran::nint(rr * static_cast<float>(ix2 - ix1));
                                iy = iy1 + fortran::nint(rr * static_cast<float>(iy2 - iy1));
                            } else {
                                ix = ix1 + fortran::nint(rr * static_cast<float>(ix2 - ix1));
                                iy = iy1;
                            }
                            if (c4.itest >= 80) {
                                io.write(c4.prtest, "*") << " b. point " << rr << ix << iy;
                            }
                            if (kgrpnt(ix, iy) > 1) {
                                add_xy(ix, iy);
                            }
                        }
                    } else {
                        fortran::Character<80> msgstr = "";
                        fortran::write_internal(msgstr.span(),
                                                "('(',2I5, ') is outside computational grid')")
                            << ix2 - 1 << iy2 - 1;
                        msgerr(m, io, 2, msgstr.view());
                    }
                    iy1 = iy2;
                } else {
                    // the boundary vertices from the previous segment point
                    // to this one, along BLIST
                    if (lfrst1) {
                        if (ix2 > 0) {
                            jbg = vertex_atti(ix2, SwanGridobjects::bpol);
                        } else {
                            jbg = -1;
                        }
                        swreduce(m, io, &jbg, 1, par.swint, par.swmax);
                        ixb1 = minloc_blist(cd, jbg, ixg2);
                        det = 1.F;
                        lfrst1 = false;
                    } else {
                        if (ix1 > 0) {
                            jbg = vertex_atti(ix1, SwanGridobjects::bpol);
                        } else {
                            jbg = -1;
                        }
                        swreduce(m, io, &jbg, 1, par.swint, par.swmax);
                        ixb1 = minloc_blist(cd, jbg, ixg1);
                        // 1) the wave spectrum along the given segment can be
                        //    imposed in counterclockwise or clockwise
                        //    direction
                        // 2) content of array blist is ordered in
                        //    counterclockwise manner for sea/mainland
                        //    boundary (JBG=1) and clockwise for island
                        //    boundary (JBG>1)
                        // 3) therefore, determine orientation by means of the
                        //    determinant of two endpoints of the given
                        //    segment and an arbitrary point inside domain
                        //
                        // first endpoint of segment
                        const float x1 = coordinate(gd.xcugrdgl, ixg1);
                        const float y1 = coordinate(gd.ycugrdgl, ixg1);
                        // second endpoint of segment
                        const float x2 = coordinate(gd.xcugrdgl, ixg2);
                        const float y2 = coordinate(gd.ycugrdgl, ixg2);
                        // an arbitrary internal point
                        float dxloc = gd.mingsiz;
                        swreduce(m, io, &dxloc, 1, par.swreal, par.swmin);
                        float dyloc = dxloc;
                        float x3 = 0.F;
                        float y3 = 0.F;
                        for (int ip = 1; ip <= 4; ++ip) {
                            x3 = x1 - dxloc;
                            y3 = y1 - dyloc;
                            int ixg = 0;
                            if (swanpointinmesh(m, io, x3, y3)) {
                                ixg = 1;
                            } else {
                                ixg = -1;
                            }
                            swreduce(m, io, &ixg, 1, par.swint, par.swmax);
                            if (jbg > 1 && ixg < 0) {
                                x3 = x1 + dxloc;
                                y3 = y1 + dyloc;
                                break;
                            }
                            if (jbg == 1 && ixg > 0) {
                                break;
                            }
                            if (fortran::mod(ip, 2) == 0) {
                                dxloc = -dxloc;
                            } else {
                                dyloc = -dyloc;
                            }
                        }
                        det = ((y3 - y1) * (x2 - x1)) - ((y2 - y1) * (x3 - x1));
                        // NBPT(JBG), by which SWAN divides here and below:
                        // where JBG is no polygon, the port leaves IXB1 and
                        // walks no vertices.
                        const int nb = nbpt_of(cd, jbg);
                        if (nb > 0) {
                            if (det > 0.F) {
                                // take next boundary point in counterclockwise
                                // direction
                                ixb1 = fortran::mod(ixb1, nb) + 1;
                            } else {
                                // take next boundary point in clockwise
                                // direction
                                ixb1 = nb - fortran::mod((nb + 1) - ixb1, nb);
                            }
                        }
                    }
                    const int nb = nbpt_of(cd, jbg);
                    ixb2 = minloc_blist(cd, jbg, ixg2);
                    // determine order of counting
                    if (ixb1 > ixb2) {
                        if (det < 0.F) {
                            ixi = -1;
                        } else {
                            ixi = 1;
                            ixb2 = ixb2 + nb;
                        }
                    } else {
                        if (det > 0.F) {
                            ixi = 1;
                        } else {
                            ixi = -1;
                            ixb1 = ixb1 + nb;
                        }
                    }
                    if (nb > 0) {
                        for (int ipp = ixb1; ixi > 0 ? ipp <= ixb2 : ipp >= ixb2; ipp += ixi) {
                            int ip = fortran::mod(ipp, nb);
                            if (ip == 0) {
                                ip = nb;
                            }
                            const int ixg = cd.blist(ip, jbg);
                            set_vbc(m, ixg);
                            // SWAN leaves JY unset; only JX is read on an
                            // unstructured grid.
                            add_xy(ixg, 0);
                        }
                    }
                }
                ix1 = ix2;
                ixg1 = ixg2;
            }
            // Label 42.
            if (kountr == 0) {
                msgerr(m, io, 1, "No points on the boundaries found");
            }
            if (kountr == 1) {
                msgerr(m, io, 1, "At least two points needed for a segment");
            }
        } else {
            // SIDE
            if (c2.optg == 3) {
                msgerr(m, io, 2, " keyword SIDE should not be used for curvilinear grid");
            }
            ignore(m, io, "SIDE");
            // SWAN leaves DIRSI undefined after another keyword.
            float dirsi = 0.F;
            int vm = 0;
            if (c2.optg != 5) {
                inkeyw(m, io, "REQ", " ");
                if (keywis(m, io, "NW")) {
                    dirsi = 45.F;
                } else if (keywis(m, io, "SW")) {
                    dirsi = 135.F;
                } else if (keywis(m, io, "SE")) {
                    dirsi = -135.F;
                } else if (keywis(m, io, "NE")) {
                    dirsi = -45.F;
                } else if (keywis(m, io, "N")) {
                    dirsi = 0.F;
                } else if (keywis(m, io, "W")) {
                    dirsi = 90.F;
                } else if (keywis(m, io, "S")) {
                    dirsi = 180.F;
                } else if (keywis(m, io, "E")) {
                    dirsi = -90.F;
                } else {
                    wrnkey(m, io);
                }
            } else {
                inintg(m, io, "K", vm, "REQ", 0);
            }
            bool ccw = true;
            inkeyw(m, io, "STA", "CCW");
            if (keywis(m, io, "CLOCKW")) {
                ccw = false;
            } else {
                ignore(m, io, "CCW");
                ccw = true;
            }
            if (c2.optg != 5) {
                // the side whose outward normal is closest to the direction
                float crdm = -1.E10F;
                int isidm = 0;
                if (c3.oned) {
                    const float cosdir = math::cos((c3.pi * (c3.dnorth + dirsi)) / 180.F);
                    const float sindir = math::sin((c3.pi * (c3.dnorth + dirsi)) / 180.F);
                    for (int iside = 1; iside <= 4; ++iside) {
                        float somx = 0.F;
                        float somy = 0.F;
                        int nump = 0;
                        if (iside == 2) {
                            const int kc = kgrpnt(c3.mxc, 1);
                            if (kc > 1) {
                                somx = xcgrid(c3.mxc, 1);
                                somy = ycgrid(c3.mxc, 1);
                                nump = 1;
                            }
                        } else if (iside == 4) {
                            const int kc = kgrpnt(1, 1);
                            if (kc > 1) {
                                somx = xcgrid(1, 1);
                                somy = ycgrid(1, 1);
                                nump = 1;
                            }
                        }
                        if (nump > 0) {
                            const float crdp = (cosdir * somx) + (sindir * somy);
                            if (crdp > crdm) {
                                crdm = crdp;
                                isidm = iside;
                            }
                        }
                    }
                } else {
                    // For a side without points, SWAN prints DIRSID,
                    // DIRREF and CRDP of the last side with points, and
                    // undefined values before any.
                    float dirsid = 0.F;
                    float dirref = 0.F;
                    float crdp = 0.F;
                    for (int iside = 1; iside <= 4; ++iside) {
                        float somx = 0.F;
                        float somy = 0.F;
                        int nump = 0;
                        int kc1 = 0;
                        if (iside == 1) {
                            for (int ix = 1; ix <= c3.mxc; ++ix) {
                                const int kc2 = kgrpnt(ix, 1);
                                if (ix > 1 && kc1 > 1 && kc2 > 1) {
                                    somx = (somx + xcgrid(ix, 1)) - xcgrid(ix - 1, 1);
                                    somy = (somy + ycgrid(ix, 1)) - ycgrid(ix - 1, 1);
                                    nump = nump + 1;
                                }
                                kc1 = kc2;
                            }
                        } else if (iside == 2) {
                            for (int iy = 1; iy <= c3.myc; ++iy) {
                                const int kc2 = kgrpnt(c3.mxc, iy);
                                if (iy > 1 && kc1 > 1 && kc2 > 1) {
                                    somx = (somx + xcgrid(c3.mxc, iy)) - xcgrid(c3.mxc, iy - 1);
                                    somy = (somy + ycgrid(c3.mxc, iy)) - ycgrid(c3.mxc, iy - 1);
                                    nump = nump + 1;
                                }
                                kc1 = kc2;
                            }
                        } else if (iside == 3) {
                            for (int ix = 1; ix <= c3.mxc; ++ix) {
                                const int kc2 = kgrpnt(ix, c3.myc);
                                if (ix > 1 && kc1 > 1 && kc2 > 1) {
                                    somx = (somx + xcgrid(ix - 1, c3.myc)) - xcgrid(ix, c3.myc);
                                    somy = (somy + ycgrid(ix - 1, c3.myc)) - ycgrid(ix, c3.myc);
                                    nump = nump + 1;
                                }
                                kc1 = kc2;
                            }
                        } else {
                            for (int iy = 1; iy <= c3.myc; ++iy) {
                                const int kc2 = kgrpnt(1, iy);
                                if (iy > 1 && kc1 > 1 && kc2 > 1) {
                                    somx = (somx + xcgrid(1, iy - 1)) - xcgrid(1, iy);
                                    somy = (somy + ycgrid(1, iy - 1)) - ycgrid(1, iy);
                                    nump = nump + 1;
                                }
                                kc1 = kc2;
                            }
                        }
                        if (nump > 0) {
                            dirsid = math::atan2(somy, somx);
                            dirref = (c3.pi * (c3.dnorth + dirsi)) / 180.F;
                            if (c2.cvleft) {
                                crdp = math::cos((dirsid - (0.5F * c3.pi)) - dirref);
                            } else {
                                crdp = math::cos((dirsid + (0.5F * c3.pi)) - dirref);
                            }
                            if (crdp > crdm) {
                                crdm = crdp;
                                isidm = iside;
                            }
                        }
                        if (c4.itest >= 60) {
                            io.write(c4.prtest,
                                     "(' side ', 2I4, 2(1X,E11.4), 2(1X,F5.0), 2X, "
                                     "F6.3, 2X, L1)")
                                << iside << nump << somx << somy << (dirsid * 180.F) / c3.pi
                                << (dirref * 180.F) / c3.pi << crdp << c2.cvleft;
                        }
                    }
                }
                if (isidm == 0) {
                    msgerr(m, io, 2, "No open boundary found");
                }
                // Label 90: the side's end points, in the order asked for.
                int ix1 = 0;
                int iy1 = 0;
                int ix2 = 0;
                int iy2 = 0;
                if (isidm == 1) {
                    ix1 = 1;
                    iy1 = 1;
                    ix2 = c3.mxc;
                    iy2 = 1;
                } else if (isidm == 2) {
                    ix1 = c3.mxc;
                    iy1 = 1;
                    ix2 = c3.mxc;
                    iy2 = c3.myc;
                } else if (isidm == 3) {
                    ix1 = c3.mxc;
                    iy1 = c3.myc;
                    ix2 = 1;
                    iy2 = c3.myc;
                } else if (isidm == 4) {
                    ix1 = 1;
                    iy1 = c3.myc;
                    ix2 = 1;
                    iy2 = 1;
                }
                if ((!ccw) == c2.cvleft) {
                    const int ix3 = ix1;
                    const int iy3 = iy1;
                    ix1 = ix2;
                    iy1 = iy2;
                    ix2 = ix3;
                    iy2 = iy3;
                }
                if (c4.itest >= 50) {
                    io.write(c4.printf,
                             "(' Selected side:', I2, ' from ', 2I4, 2F9.0, ' to ', 2I4, 2F9.0)")
                        << isidm << ix1 - 1 << iy1 - 1 << xcgrid(ix1, iy1) + c2.xoffs
                        << ycgrid(ix1, iy1) + c2.yoffs << ix2 - 1 << iy2 - 1
                        << xcgrid(ix2, iy2) + c2.xoffs << ycgrid(ix2, iy2) + c2.yoffs;
                }
                const int mp = std::max(std::abs(ix2 - ix1), std::abs(iy2 - iy1));
                for (int ip = 0; ip <= mp; ++ip) {
                    float rr = 0.F;
                    if (mp == 0) {
                        rr = 0.F;
                    } else {
                        rr = static_cast<float>(ip) / static_cast<float>(mp);
                    }
                    const int ix = ix1 + fortran::nint(rr * static_cast<float>(ix2 - ix1));
                    const int iy = iy1 + fortran::nint(rr * static_cast<float>(iy2 - iy1));
                    if (kgrpnt(ix, iy) > 1) {
                        add_xy(ix, iy);
                    }
                }
            } else {
                // unstructured grid
                for (int jbg = 1; jbg <= cd.nbpol; ++jbg) {
                    // first boundary polygon is assumed an outer one
                    // (sea/mainland boundary) and hence, content of blist is
                    // ordered in counterclockwise manner
                    int ixb1 = 0;
                    int ixb2 = 0;
                    int ixi = 0;
                    if ((jbg == 1) == ccw) {
                        ixb1 = 1;
                        ixb2 = cd.nbpt(jbg);
                        ixi = 1;
                    } else {
                        ixb1 = cd.nbpt(jbg);
                        ixb2 = 1;
                        ixi = -1;
                    }
                    fortran::Array<int, 1> iarr1({cd.nbpt(jbg)});
                    int k = 0;
                    if (!par.parll) {
                        for (int ip = ixb1; ixi > 0 ? ip <= ixb2 : ip >= ixb2; ip += ixi) {
                            const int ix = cd.blist(ip, jbg);
                            if (gd.vmark(ix) == vm) {
                                k = k + 1;
                                iarr1(k) = ip;
                            }
                        }
                    } else {
                        for (int ip = ixb1; ixi > 0 ? ip <= ixb2 : ip >= ixb2; ip += ixi) {
                            if (cd.bmark(ip, jbg) == vm) {
                                k = k + 1;
                                iarr1(k) = ip;
                            }
                        }
                    }
                    if (k != 0) {
                        fortran::Array<int, 1> iarr2({k});
                        for (int ipp = 1; ipp <= k; ++ipp) {
                            iarr2(ipp) = iarr1(ipp);
                        }
                        // the side starts after the first gap in the
                        // positions
                        int ish = 0;
                        for (int ipp = 2; ipp <= k; ++ipp) {
                            if (iarr2(ipp) != iarr2(ipp - 1) + ixi) {
                                ish = ipp - 1;
                                break;
                            }
                        }
                        // CSHIFT(IARR2, ISH)
                        const fortran::Array<int, 1> unshifted = iarr2;
                        for (int ipp = 1; ipp <= k; ++ipp) {
                            iarr2(ipp) = unshifted(1 + (((ipp - 1) + ish) % k));
                        }
                        for (int ipp = 1; ipp <= k; ++ipp) {
                            const int ip = iarr2(ipp);
                            const int ixg = cd.blist(ip, jbg);
                            set_vbc(m, ixg);
                            // SWAN leaves JY unset; only JX is read on an
                            // unstructured grid.
                            add_xy(ixg, 0);
                        }
                        iarr2.deallocate();
                    }
                    iarr1.deallocate();
                }
            }
        }

        // The boundary values: CURR starts at the first point.
        std::size_t curr = 0;
        inkeyw(m, io, "REQ", " ");
        if (keywis(m, io, "UNIF") || keywis(m, io, "CON") || keywis(m, io, "PAR")) {
            inkeyw(m, io, "STA", "PAR");
            // SWAN leaves NBSPSS undefined after another keyword.
            int nbspss = 0;
            if (keywis(m, io, "PAR")) {
                spectrum_parameters(
                    "Directional spreading is less than 0 or larger than 360 degrees, and no "
                    "exception value");
                c2.nbspec = c2.nbspec + 1;
                if (c4.itest >= 80) {
                    fortran::Transfer write = io.write(c4.prtest, "*");
                    write << " bound. spectr." << c2.nbspec;
                    for (int ii = 1; ii <= 4; ++ii) {
                        write << c3.spparm(ii);
                    }
                }
                nbspss = c2.nbspec;
                add_spectrum();
            } else if (keywis(m, io, "FILE") || keywis(m, io, "SPEC")) {
                incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
                c2.nbfils = c2.nbfils + 1;
                nbspss = c2.nbspec;
                model::Bspcdat bfltmp;
                bcfile(m, io, filenm.view(), "PNTS", bfltmp, xcgrid_, ycgrid_, kgrpnt_, xytst_,
                       kgrbnd_, donall);
                if (stpnow(m, io)) {
                    return;
                }
                append(b, bfltmp);
                int nfseq = 0;
                inintg(m, io, "SEQ", nfseq, "STA", 1);
                nbspss = nbspss + nfseq;
            }
            for (int iko = 1; iko <= kountr; ++iko) {
                const auto [ix, iy] = points[curr];
                ++curr;
                add_point({c2.optg != 5 ? kgrpnt(ix, iy) : ix, 1, 1000, nbspss, 0, 1});
            }
            c2.nbgrpt = c2.nbgrpt + kountr;
        } else if (keywis(m, io, "VAR")) {
            inkeyw(m, io, "STA", "PAR");
            // SWAN leaves BPARF undefined after another keyword.
            bool bparf = false;
            if (keywis(m, io, "PAR")) {
                bparf = true;
            } else if (keywis(m, io, "FILE")) {
                bparf = false;
            }
            float rlen1 = -1.E20F;
            int iko = 1;
            float rdist = 0.F;
            int ibspc1 = 1;
            int ibspc2 = 0;
            int nbspss = 0;
            bool lfrst1 = true;
            bool lfrst2 = true;
            float xc1 = 0.F;
            float yc1 = 0.F;
            for (;;) {
                float rlen2 = 0.F;
                if (lfrst1) {
                    inreal(m, io, "LEN", rlen2, "REQ", 0.F);
                    lfrst1 = false;
                } else {
                    inreal(m, io, "LEN", rlen2, "STA", 1.E20F);
                }
                if (rlen2 < 0.9E20F) {
                    if (iko > kountr) {
                        msgerr(m, io, 1, "Length of segment short, boundary values ignored");
                        io.write(c4.printf, "(' segment length=', F9.2, '; [len]=', F9.2)")
                            << rdist << rlen2;
                    }
                    if (bparf) {
                        spectrum_parameters(
                            "Directional spreading is less than 0 or larger than 360 degrees "
                            "and no exception value");
                        c2.nbspec = c2.nbspec + 1;
                        ibspc2 = c2.nbspec;
                        add_spectrum();
                    } else {
                        if (lfrst2) {
                            incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
                            lfrst2 = false;
                        } else {
                            incstr(m, io, "FNAME", filenm.span(), "STA", " ");
                        }
                        if (!fortran::equal(filenm.view(), "    ")) {
                            c2.nbfils = c2.nbfils + 1;
                            nbspss = c2.nbspec;
                            model::Bspcdat bfltmp;
                            bcfile(m, io, filenm.view(), "PNTS", bfltmp, xcgrid_, ycgrid_, kgrpnt_,
                                   xytst_, kgrbnd_, donall);
                            if (stpnow(m, io)) {
                                return;
                            }
                            append(b, bfltmp);
                        }
                        int nfseq = 0;
                        inintg(m, io, "SEQ", nfseq, "STA", 1);
                        ibspc2 = nbspss + nfseq;
                        if (ibspc2 > c2.nbspec) {
                            msgerr(m, io, 1, "too large value for SEQ");
                        }
                    }
                } else if (iko > kountr) {
                    break;
                }
                // The points up to length rlen2 along the boundary, which
                // take their spectra from the two ends of the segment. SWAN
                // takes a point from an empty list here; the port stops.
                bool lfrst3 = true;
                while (curr < points.size()) {
                    const auto [ix, iy] = points[curr];
                    float xc2 = 0.F;
                    float yc2 = 0.F;
                    if (c2.optg != 5) {
                        xc2 = xcgrid(ix, iy);
                        yc2 = ycgrid(ix, iy);
                    } else {
                        xc2 = gd.xcugrdgl(ix);
                        yc2 = gd.ycugrdgl(ix);
                    }
                    if (!lfrst3) {
                        rdist = rdist + math::sqrt(((xc2 - xc1) * (xc2 - xc1)) +
                                                   ((yc2 - yc1) * (yc2 - yc1)));
                    }
                    lfrst3 = false;
                    xc1 = xc2;
                    yc1 = yc2;
                    if (rdist > rlen2) {
                        break;
                    }
                    const float w1 = (rlen2 - rdist) / (rlen2 - rlen1);
                    add_point({c2.optg != 5 ? kgrpnt(ix, iy) : ix, 1, fortran::nint(1000.F * w1),
                               ibspc1, fortran::nint(1000.F * (1.F - w1)), ibspc2});
                    iko = iko + 1;
                    if (iko > kountr) {
                        break;
                    }
                    if (curr + 1 >= points.size()) {
                        break;
                    }
                    ++curr;
                }
                // Label 340.
                if (rlen2 > 0.9E20F) {
                    break;
                }
                rlen1 = rlen2;
                ibspc1 = ibspc2;
            }
            // Label 360.
            c2.nbgrpt = c2.nbgrpt + kountr;
        } else {
            wrnkey(m, io);
        }
    }
}

}  // namespace barracuda::swan
