// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanGridTopology.ftn90, SwanGridVert.ftn90, SwanGridCell.ftn90,
// SwanGridFace.ftn90 and SwanPrintGridInfo.ftn90.

#include "grid/swangridtopology.hpp"

#include <algorithm>
#include <cmath>
#include <new>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

void swangridtopology(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGridTopology");
    }
    auto& g = m.swangriddata;
    auto& grid = m.swangridobjects.gridobject;

    int istat = 0;
    try {
        grid.vert_grid.allocate({g.nverts});
        grid.cell_grid.allocate({g.ncells});
        grid.face_grid.allocate({g.nfaces});
    } catch (const std::bad_alloc&) {
        istat = 1;
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanGridTopology: array vert, cell or face");
        return;
    }

    // the vertices
    swangridvert(m, io, g.nverts, g.xcugrd.data(), g.ycugrd.data(), g.vmark.data());

    // the cells
    swangridcell(m, io, g.ncells, g.nverts, g.xcugrd.data(), g.ycugrd.data(), g.kvertc.data());

    // the faces
    swangridface(m, io, g.nfaces, g.ncells, g.nverts, g.xcugrd.data(), g.ycugrd.data(),
                 g.kvertf.data());

    swanprintgridinfo(m, io);
}

void swangridvert(model::Modules& m, fortran::Io& io, int nverts, const float* xcugrd_,
                  const float* ycugrd_, const int* vmark_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGridVert");
    }
    const fortran::ArrayView<const int, 1> vmark(vmark_, {nverts});
    const fortran::ArrayView<const float, 1> xcugrd(xcugrd_, {nverts});
    const fortran::ArrayView<const float, 1> ycugrd(ycugrd_, {nverts});
    auto& vert = m.swangridobjects.gridobject.vert_grid;

    for (int ivert = 1; ivert <= nverts; ++ivert) {
        model::Verttype& v = vert(ivert);
        v.atti(SwanGridobjects::vertid) = ivert;
        // boundary or not
        v.atti(SwanGridobjects::vmarker) = std::min(1, vmark(ivert));
        // no boundary condition yet
        v.atti(SwanGridobjects::vbc) = 0;
        v.active = true;
        v.attr(SwanGridobjects::vertx) = xcugrd(ivert);
        v.attr(SwanGridobjects::verty) = ycugrd(ivert);
    }
}

void swangridcell(model::Modules& m, fortran::Io& io, int ncells, int nverts, const float* xcugrd_,
                  const float* ycugrd_, const int* kvertc_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGridCell");
    }
    const fortran::ArrayView<const int, 2> kvertc(kvertc_, {3, ncells});
    const fortran::ArrayView<const float, 1> xcugrd(xcugrd_, {nverts});
    const fortran::ArrayView<const float, 1> ycugrd(ycugrd_, {nverts});
    auto& vert = m.swangridobjects.gridobject.vert_grid;
    auto& cell = m.swangridobjects.gridobject.cell_grid;
    const float pi = m.swcomm3.pi;
    constexpr int nov = 3;

    fortran::Fixed<int, 3> v;
    for (int icell = 1; icell <= ncells; ++icell) {
        model::Celltype& c = cell(icell);
        c.nov = nov;
        c.nof = nov;
        c.atti(SwanGridobjects::cellid) = icell;
        // triangles only
        c.atti(SwanGridobjects::cellrect) = 0;
        c.active = true;

        v(1) = kvertc(1, icell);
        v(2) = kvertc(2, icell);
        v(3) = kvertc(3, icell);
        c.atti(SwanGridobjects::cellv1) = v(1);
        c.atti(SwanGridobjects::cellv2) = v(2);
        c.atti(SwanGridobjects::cellv3) = v(3);

        // the area of the cell
        fortran::Fixed<float, 2> vec12;
        fortran::Fixed<float, 2> vec13;
        vec12(1) = xcugrd(v(2)) - xcugrd(v(1));
        vec12(2) = ycugrd(v(2)) - ycugrd(v(1));
        vec13(1) = xcugrd(v(3)) - xcugrd(v(1));
        vec13(2) = ycugrd(v(3)) - ycugrd(v(1));
        const float carea = 0.5F * std::abs((vec12(1) * vec13(2)) - (vec13(1) * vec12(2)));
        c.attr(SwanGridobjects::cellarea) = carea;

        // the local base vectors at each vertex, and the directions of the
        // faces that point to it
        float dx1 = -vec12(1);
        float dy1 = -vec12(2);
        float dx2 = -vec13(1);
        float dy2 = -vec13(2);
        for (int j = 1; j <= nov; ++j) {
            const float rdet = 1.F / ((dy2 * dx1) - (dy1 * dx2));
            model::Geomtype& geom = c.geom(j);
            geom.det = (dy2 * dx1) - (dy1 * dx2);
            geom.dx1 = dx1;
            geom.dy1 = dy1;
            geom.dx2 = dx2;
            geom.dy2 = dy2;
            geom.rdx1 = dy2 * rdet;
            geom.rdy1 = -(dx2 * rdet);
            geom.rdx2 = -(dy1 * rdet);
            geom.rdy2 = dx1 * rdet;

            float th1 = math::atan2(dy1, dx1);
            const float th2 = math::atan2(dy2, dx2);
            float thdiff = th1 - th2;
            while (!(std::abs(thdiff) <= pi)) {
                th1 = th1 - (fortran::sign(2.F, thdiff) * pi);
                thdiff = th1 - th2;
            }
            geom.th1 = th1;
            geom.th2 = th2;

            dx1 = dx2 - dx1;
            dy1 = dy2 - dy1;
            dx2 = dx1 - dx2;
            dy2 = dy1 - dy2;
        }

        // the orientation of the mesh
        if (icell == 1) {
            m.swcomm2.cvleft = !((dy2 * dx1) > (dy1 * dx2));
        }

        // the centroid
        float xc = 0.F;
        float yc = 0.F;
        for (int j = 1; j <= nov; ++j) {
            xc = xc + xcugrd(kvertc(j, icell));
            yc = yc + ycugrd(kvertc(j, icell));
        }
        xc = xc / static_cast<float>(nov);
        yc = yc / static_cast<float>(nov);
        c.attr(SwanGridobjects::cellcx) = xc;
        c.attr(SwanGridobjects::cellcy) = yc;

        // the circumcenter
        const float x1 = xcugrd(kvertc(1, icell));
        const float y1 = ycugrd(kvertc(1, icell));
        const float x2 = xcugrd(kvertc(2, icell));
        const float y2 = ycugrd(kvertc(2, icell));
        const float x3 = xcugrd(kvertc(3, icell));
        const float y3 = ycugrd(kvertc(3, icell));
        const float fac = (((x2 - x3) * (x3 - x1)) + ((y2 - y3) * (y3 - y1))) /
                          (((x1 - x2) * (y3 - y1)) - ((y1 - y2) * (x3 - x1)));
        xc = 0.5F * (((fac * (y1 - y2)) + x1) + x2);
        yc = 0.5F * (((fac * (x2 - x1)) + y1) + y2);
        c.attr(SwanGridobjects::cellccx) = xc;
        c.attr(SwanGridobjects::cellccy) = yc;

        // the vertices of each face of the cell
        for (int j = 1; j <= nov; ++j) {
            const int k = fortran::mod(j, nov) + 1;
            c.face(j).atti(SwanGridobjects::facev1) = kvertc(j, icell);
            c.face(j).atti(SwanGridobjects::facev2) = kvertc(k, icell);
        }
    }

    // the cells around each vertex
    fortran::Array<int, 1> ivlist;
    ivlist.allocate({nverts});
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        const int vc = vert(ivert).atti(SwanGridobjects::vertid);
        ivlist(vc) = ivert;
        vert(ivert).noc = 0;
    }
    for (int icell = 1; icell <= ncells; ++icell) {
        v(1) = cell(icell).atti(SwanGridobjects::cellv1);
        v(2) = cell(icell).atti(SwanGridobjects::cellv2);
        v(3) = cell(icell).atti(SwanGridobjects::cellv3);
        for (int j = 1; j <= nov; ++j) {
            const int ivert = ivlist(v(j));
            const int noc = vert(ivert).noc + 1;
            vert(ivert).noc = noc;
            vert(ivert).cell(noc).atti(SwanGridobjects::cellid) = icell;
        }
    }

    // the next cell counterclockwise around each vertex, where there is one
    int vp = 0;
    int vn = 0;
    for (int ivert = 1; ivert <= nverts; ++ivert) {
        const int noc = vert(ivert).noc;
        for (int j = 1; j <= noc; ++j) {
            const int icell = vert(ivert).cell(j).atti(SwanGridobjects::cellid);
            v(1) = cell(icell).atti(SwanGridobjects::cellv1);
            v(2) = cell(icell).atti(SwanGridobjects::cellv2);
            v(3) = cell(icell).atti(SwanGridobjects::cellv3);
            // the last upwave vertex
            for (int k = 1; k <= nov; ++k) {
                if (v(k) == ivert) {
                    vp = v(fortran::mod(k + 1, nov) + 1);
                    break;
                }
            }
            bool nxtcell = false;
            int jcell = 0;
            for (int l = 1; l <= noc; ++l) {
                jcell = vert(ivert).cell(l).atti(SwanGridobjects::cellid);
                v(1) = cell(jcell).atti(SwanGridobjects::cellv1);
                v(2) = cell(jcell).atti(SwanGridobjects::cellv2);
                v(3) = cell(jcell).atti(SwanGridobjects::cellv3);
                // the first upwave vertex
                for (int k = 1; k <= nov; ++k) {
                    if (v(k) == ivert) {
                        vn = v(fortran::mod(k, nov) + 1);
                        break;
                    }
                }
                if (vn == vp) {
                    nxtcell = true;
                    break;
                }
            }
            if (!nxtcell) {
                jcell = 0;
            }
            vert(ivert).cell(j).atti(SwanGridobjects::nextcell) = jcell;
        }
    }
}

void swangridface(model::Modules& m, fortran::Io& io, int nfaces, int ncells, int nverts,
                  const float* xcugrd_, const float* ycugrd_, const int* kvertf_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGridFace");
    }
    const fortran::ArrayView<const int, 2> kvertf(kvertf_, {2, nfaces});
    const fortran::ArrayView<const float, 1> xcugrd(xcugrd_, {nverts});
    const fortran::ArrayView<const float, 1> ycugrd(ycugrd_, {nverts});
    auto& cell = m.swangridobjects.gridobject.cell_grid;
    auto& face = m.swangridobjects.gridobject.face_grid;

    for (int iface = 1; iface <= nfaces; ++iface) {
        model::Facetype& f = face(iface);
        f.atti(SwanGridobjects::faceid) = iface;
        const int v1 = kvertf(1, iface);
        const int v2 = kvertf(2, iface);
        f.atti(SwanGridobjects::facev1) = v1;
        f.atti(SwanGridobjects::facev2) = v2;
        // the length of the face, and its normal
        const float xdiff = xcugrd(v2) - xcugrd(v1);
        const float ydiff = ycugrd(v2) - ycugrd(v1);
        const float lengthf = math::sqrt((xdiff * xdiff) + (ydiff * ydiff));
        f.attr(SwanGridobjects::facelen) = lengthf;
        f.attr(SwanGridobjects::facenormx) = ydiff / lengthf;
        f.attr(SwanGridobjects::facenormy) = -(xdiff / lengthf);
        // the centre of the face
        f.attr(SwanGridobjects::facemx) = 0.5F * (xcugrd(v1) + xcugrd(v2));
        f.attr(SwanGridobjects::facemy) = 0.5F * (ycugrd(v1) + ycugrd(v2));
        f.atti(SwanGridobjects::facec1) = 0;
        f.atti(SwanGridobjects::facec2) = 0;
        f.atti(SwanGridobjects::facecl) = 0;
        f.atti(SwanGridobjects::facecr) = 0;
        f.atti(SwanGridobjects::fmarker) = 0;
        f.atti(SwanGridobjects::fbtype) = 0;
    }

    fortran::Array<int, 1> cntv1;
    fortran::Array<int, 1> cntv2;
    fortran::Array<int, 2> iflist1;
    fortran::Array<int, 2> iflist2;
    cntv1.allocate({nverts}, 0);
    cntv2.allocate({nverts}, 0);
    iflist1.allocate({nverts, 10}, -1);
    iflist2.allocate({nverts, 10}, -2);

    // the faces around each vertex
    for (int iface = 1; iface <= nfaces; ++iface) {
        const int v1 = face(iface).atti(SwanGridobjects::facev1);
        const int v2 = face(iface).atti(SwanGridobjects::facev2);
        int k = cntv1(v1) + 1;
        if (k > 10) {
            msgerr(m, io, 4, "SwanGridFace: more than 10 faces around vertex ");
            return;
        }
        cntv1(v1) = k;
        iflist1(v1, k) = iface;
        k = cntv2(v2) + 1;
        if (k > 10) {
            msgerr(m, io, 4, "SwanGridFace: more than 10 faces around vertex ");
            return;
        }
        cntv2(v2) = k;
        iflist2(v2, k) = iface;
    }

    // the faces of each cell, and the cells on each side of a face
    for (int icell = 1; icell <= ncells; ++icell) {
        for (int jf = 1; jf <= cell(icell).nof; ++jf) {
            const int vl1 = cell(icell).face(jf).atti(SwanGridobjects::facev1);
            const int vl2 = cell(icell).face(jf).atti(SwanGridobjects::facev2);
            bool facefound = false;
            int iface = 0;
            for (int k = 1; k <= 10 && !facefound; ++k) {
                iface = iflist1(vl1, k);
                for (int j = 1; j <= 10; ++j) {
                    if (iflist2(vl2, j) == iface) {
                        facefound = true;
                        break;
                    }
                }
            }
            if (!facefound) {
                for (int j = 1; j <= 10 && !facefound; ++j) {
                    iface = iflist2(vl1, j);
                    for (int k = 1; k <= 10; ++k) {
                        if (iflist1(vl2, k) == iface) {
                            facefound = true;
                            break;
                        }
                    }
                }
            }
            if (facefound) {
                cell(icell).face(jf).atti(SwanGridobjects::faceid) = iface;
            } else {
                msgerr(m, io, 4, "inconsistency found in SwanGridFace: no face found ");
                return;
            }

            const int v1 = face(iface).atti(SwanGridobjects::facev1);
            // the cell on the left of the face, as the face runs from v1 to
            // v2, or on its right
            if (v1 == vl1) {
                if (face(iface).atti(SwanGridobjects::facec1) == 0) {
                    face(iface).atti(SwanGridobjects::facec1) = icell;
                } else {
                    msgerr(m, io, 4,
                           "SwanGridFace: not all cells have counterclockwise order of vertices ");
                    return;
                }
            } else {
                if (face(iface).atti(SwanGridobjects::facec2) == 0) {
                    face(iface).atti(SwanGridobjects::facec2) = icell;
                } else {
                    msgerr(m, io, 4,
                           "SwanGridFace: not all cells have counterclockwise order of vertices ");
                    return;
                }
            }
        }
    }

    for (int iface = 1; iface <= nfaces; ++iface) {
        model::Facetype& f = face(iface);
        // a face with one cell lies on the boundary
        if (f.atti(SwanGridobjects::facec2) == 0) {
            f.atti(SwanGridobjects::fmarker) = 1;
        }

        // the cells left and right of the face, its normal pointing to the
        // right
        float nx = f.attr(SwanGridobjects::facenormx);
        float ny = f.attr(SwanGridobjects::facenormy);
        int icelll = 0;
        int icellr = 0;
        if (nx > 0.F) {
            icelll = f.atti(SwanGridobjects::facec1);
            icellr = f.atti(SwanGridobjects::facec2);
        } else {
            icelll = f.atti(SwanGridobjects::facec2);
            icellr = f.atti(SwanGridobjects::facec1);
        }
        f.atti(SwanGridobjects::facecl) = icelll;
        f.atti(SwanGridobjects::facecr) = icellr;
        if (!(nx > 0.F)) {
            nx = -nx;
            ny = -ny;
        }
        f.attr(SwanGridobjects::facenormx) = nx;
        f.attr(SwanGridobjects::facenormy) = ny;

        if (f.atti(SwanGridobjects::fmarker) == 1) {
            // the distance from the centroid of the cell to the boundary
            f.attr(SwanGridobjects::facelinpf) = 0.F;
            const int v1 = f.atti(SwanGridobjects::facev1);
            const int v2 = f.atti(SwanGridobjects::facev2);
            // NOLINTNEXTLINE(misc-confusable-identifiers): SWAN's ICELL1 and ICELLL
            const int icell1 = f.atti(SwanGridobjects::facec1);
            const float xv1 = xcugrd(v1);
            const float yv1 = ycugrd(v1);
            const float xv2 = xcugrd(v2);
            const float yv2 = ycugrd(v2);
            const float xcb = cell(icell1).attr(SwanGridobjects::cellcx);
            const float ycb = cell(icell1).attr(SwanGridobjects::cellcy);
            const float lengthf =
                math::sqrt(((xv2 - xv1) * (xv2 - xv1)) + ((yv2 - yv1) * (yv2 - yv1)));
            float dxb = std::abs((((yv1 - yv2) * xcb) + ((xv2 - xv1) * ycb)) +
                                 ((xv1 * yv2) - (xv2 * yv1))) /
                        lengthf;
            // SwanGridFace.f90:352: minss and maxss, yv2 the source; 353:
            // maxss, xv2 the source; 355 takes 352's maxss.
            if (ycb > fortran::minss(yv1, yv2) && ycb < fortran::maxss(yv1, yv2)) {
                // left/west boundary
                if (xcb > fortran::maxss(xv1, xv2)) {
                    dxb = -dxb;
                }
            } else {
                // lower/south boundary
                if (ycb > fortran::maxss(yv1, yv2)) {
                    dxb = -dxb;
                }
            }
            if (dxb != 0.F) {
                f.attr(SwanGridobjects::facedistc) = 1.F / dxb;
                f.attr(SwanGridobjects::facedistg) = 1.F / std::abs(dxb);
            } else {
                f.attr(SwanGridobjects::facedistc) = 0.F;
                f.attr(SwanGridobjects::facedistg) = 0.F;
            }
        } else {
            // the distances between the circumcentres and between the
            // centroids of the cells on either side
            icelll = f.atti(SwanGridobjects::facecl);
            icellr = f.atti(SwanGridobjects::facecr);
            float xcl = cell(icelll).attr(SwanGridobjects::cellccx);
            float ycl = cell(icelll).attr(SwanGridobjects::cellccy);
            float xcr = cell(icellr).attr(SwanGridobjects::cellccx);
            float ycr = cell(icellr).attr(SwanGridobjects::cellccy);
            const float xcf = f.attr(SwanGridobjects::facemx);
            const float ycf = f.attr(SwanGridobjects::facemy);
            const float dxl = math::sqrt(((xcf - xcl) * (xcf - xcl)) + ((ycf - ycl) * (ycf - ycl)));
            const float dxr = math::sqrt(((xcf - xcr) * (xcf - xcr)) + ((ycf - ycr) * (ycf - ycr)));
            float dxf = dxl + dxr;
            if (dxf != 0.F) {
                f.attr(SwanGridobjects::facedistc) = 1.F / dxf;
                f.attr(SwanGridobjects::facelinpf) = dxl / dxf;
            } else {
                f.attr(SwanGridobjects::facedistc) = 0.F;
                f.attr(SwanGridobjects::facelinpf) = 1.F;
            }
            xcl = cell(icelll).attr(SwanGridobjects::cellcx);
            ycl = cell(icelll).attr(SwanGridobjects::cellcy);
            xcr = cell(icellr).attr(SwanGridobjects::cellcx);
            ycr = cell(icellr).attr(SwanGridobjects::cellcy);
            dxf = math::sqrt(((xcr - xcl) * (xcr - xcl)) + ((ycr - ycl) * (ycr - ycl)));
            if (dxf != 0.F) {
                f.attr(SwanGridobjects::facedistg) = 1.F / dxf;
            } else {
                f.attr(SwanGridobjects::facedistg) = 0.F;
            }
        }
    }

    // a cell with a face on the boundary lies on the boundary
    for (int icell = 1; icell <= ncells; ++icell) {
        model::Celltype& c = cell(icell);
        c.atti(SwanGridobjects::cmarker) = 0;
        for (int jf = 1; jf <= c.nof; ++jf) {
            const int iface = c.face(jf).atti(SwanGridobjects::faceid);
            if (face(iface).atti(SwanGridobjects::fmarker) == 1) {
                c.atti(SwanGridobjects::cmarker) = 1;
                break;
            }
        }
    }
}

void swanprintgridinfo(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanPrintGridInfo");
    }
    auto& g = m.swangriddata;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const auto& face = m.swangridobjects.gridobject.face_grid;

    fortran::Fixed<fortran::Character<80>, 2> helptxt;
    if (g.grid_generator == model::SwanGriddata::meth_adcirc) {
        helptxt(1) = "solely triangles";
        helptxt(2) = "SMS/ADCIRC";
    } else if (g.grid_generator == model::SwanGriddata::meth_triangle) {
        helptxt(1) = "solely triangles";
        helptxt(2) = "Triangle";
    } else if (g.grid_generator == model::SwanGriddata::meth_easy) {
        helptxt(1) = "solely triangles";
        helptxt(2) = "Easymesh";
    } else {
        helptxt(1) = "triangles or hybrid cells";
        helptxt(2) = "unknown";
    }

    int nfacesb = 0;
    for (int i = 1; i <= g.nfaces; ++i) {
        if (face(i).atti(SwanGridobjects::fmarker) == 1) {
            nfacesb = nfacesb + 1;
        }
    }
    const int nfacesi = g.nfaces - nfacesb;
    int ncellsb = 0;
    for (int i = 1; i <= g.ncells; ++i) {
        if (cell(i).atti(SwanGridobjects::cmarker) == 1) {
            ncellsb = ncellsb + 1;
        }
    }
    const int ncellsi = g.ncells - ncellsb;

    io.write(m.ocpcomm4.printf,
             "(// ' The unstructured grid contains ',a,' generated by ',a//      "
             "' Number of vertices          = ',i7//                         "
             "' Number of cells             = ', i7/                         "
             "'    Number of internal cells = ', i7/                         "
             "'    Number of boundary cells = ',i7//                         "
             "' Number of faces             = ',i7/                          "
             "'    Number of internal faces = ',i7/                          "
             "'    Number of boundary faces = ',i7//)")
        << helptxt(1).trimmed() << helptxt(2).trimmed() << g.nverts << g.ncells << ncellsi
        << ncellsb << g.nfaces << nfacesi << nfacesb;

    // the smallest and largest sizes of the cells
    g.mingsiz = 1.0e10F;
    g.maxgsiz = 0.0F;
    fortran::Fixed<float, 3> h;
    for (int i = 1; i <= g.ncells; ++i) {
        const float area = cell(i).attr(SwanGridobjects::cellarea);
        // the altitudes of the triangle
        for (int j = 1; j <= cell(i).nof; ++j) {
            const int iface = cell(i).face(j).atti(SwanGridobjects::faceid);
            h(j) = (2.F * area) / face(iface).attr(SwanGridobjects::facelen);
        }
        const float gridsize =
            1.F / math::sqrt(((fortran::powi<-2>(h(1)) + fortran::powi<-2>(h(2))) +
                              fortran::powi<-2>(h(3))) /
                             3.F);
        if (gridsize < g.mingsiz) {
            g.mingsiz = gridsize;
        } else if (gridsize > g.maxgsiz) {
            g.maxgsiz = gridsize;
        }
    }
    io.write(m.ocpcomm4.printf, "(' The minimum gridsize =',f12.5)") << g.mingsiz;
    io.write(m.ocpcomm4.printf, "(' The maximum gridsize =',f12.5)") << g.maxgsiz;
}

}  // namespace barracuda::swan
