// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBpntlist.ftn90.

#include "boundary/swanbpntlist.hpp"

#include <algorithm>
#include <limits>
#include <new>
#include <string>
#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "grid/txpbla.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

using model::SwanGridobjects;

// FORMAT 101: an output curve made.
constexpr std::string_view kGenerated =
    "(' Generated output curve ', A8, ' with ', I6, ' vertices.')";

// MINLOC(VERT(:)%ATTR(which), VERT(:)%ATTI(VMARKER)==1) as gfortran expands
// it: the first boundary vertex whose coordinate is not NaN, then each later
// one with a smaller coordinate; the first boundary vertex when all are NaN,
// and 0 when there is none. SwanBpntlist.f90:158 and 159 have no MIN or MAX
// of reals; their minss, the limit the source, is this second loop's.
int minloc_boundary(const fortran::Array<model::Verttype, 1>& vert, int which) {
    const int n = static_cast<int>(vert.size());
    float limit = std::numeric_limits<float>::infinity();
    int pos = 0;
    int s = 1;
    for (; s <= n; ++s) {
        const model::Verttype& v = vert(s);
        if (v.atti(SwanGridobjects::vmarker) == 1) {
            if (pos == 0) {
                pos = s;
            }
            if (v.attr(which) <= limit) {
                limit = v.attr(which);
                pos = s;
                break;
            }
        }
    }
    for (; s <= n; ++s) {
        const model::Verttype& v = vert(s);
        if (v.atti(SwanGridobjects::vmarker) == 1 && v.attr(which) < limit) {
            limit = v.attr(which);
            pos = s;
        }
    }
    return pos;
}

// OPSTMP appended to the output point sets, after the last, where COPS
// points.
void append(model::OutpData& od, const model::Opsdat& opstmp) {
    if (!od.lops) {
        od.fops.assign(1, opstmp);
        od.lops = true;
    } else {
        od.fops.push_back(opstmp);
    }
}

}  // namespace

void swanbpntlist(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanBpntlist");
    }
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    const model::SwanGriddata& g = m.swangriddata;
    model::SwanCompdata& cd = m.swancompdata;
    auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const auto& face = m.swangridobjects.gridobject.face_grid;
    const int nvert = static_cast<int>(vert.size());
    const int nfaces = g.nfaces;
    // IDEBUG, a PARAMETER: no extra debug output.
    constexpr int idebug = 0;

    for (int i = 1; i <= nvert; ++i) {
        vert(i).atti(SwanGridobjects::bpol) = 0;
    }
    cd.nbpt.fill(0);

    // the number of boundary vertices
    int nbptot = 0;
    for (int i = 1; i <= nvert; ++i) {
        if (vert(i).atti(SwanGridobjects::vmarker) == 1) {
            nbptot = nbptot + 1;
        }
    }

    fortran::Array<int, 1> blistot({fortran::Bounds(0, nbptot)});
    blistot.fill(0);

    // ANY(x == BLISTOT)
    const auto listed = [&blistot, nbptot](int x) {
        for (int i = 0; i <= nbptot; ++i) {
            if (x == blistot(i)) {
                return true;
            }
        }
        return false;
    };

    // the first boundary vertex: the one nearest the origin
    const int kx = minloc_boundary(vert, SwanGridobjects::vertx);
    const int ky = minloc_boundary(vert, SwanGridobjects::verty);

    int vc = 0;
    if (kx == ky) {
        vc = kx;
    } else {
        const float xkx = vert(kx).attr(SwanGridobjects::vertx);
        const float ykx = vert(kx).attr(SwanGridobjects::verty);
        const float xky = vert(ky).attr(SwanGridobjects::vertx);
        const float yky = vert(ky).attr(SwanGridobjects::verty);
        const float d1 = math::sqrt((xkx * xkx) + (ykx * ykx));
        const float d2 = math::sqrt((xky * xky) + (yky * yky));
        if (d1 < d2) {
            vc = kx;
        } else {
            vc = ky;
        }
    }

    // it starts the first polygon
    int vcf = vc;
    blistot(1) = vc;
    cd.nbpol = 1;
    bool firstvert = true;
    vert(vc).atti(SwanGridobjects::bpol) = cd.nbpol;

    int nptemp = 0;
    int icntfc = 0;

    // the next boundary vertices, one after the other
    int k = 1;
    int iface = 1;
    int j = 0;
    int vn = 0;

    // Label 10: on to the next face, round and round; false, after the
    // message, when the faces visited since the list last grew suggest an
    // endless loop.
    const auto next_face = [&] {
        iface = iface + 1;
        if (iface > nfaces) {
            iface = 1;
        }
        icntfc = icntfc + 1;
        if (icntfc > 4 * nfaces) {
            msgerr(m, io, 4, "SwanBpntlist: list of boundary vertices could not be completed ");
            if (c4.itest >= 30 || idebug == 1) {
                io.write(c4.prtest, "*") << "error in SwanBpntlist: vertex vc not found";
                io.write(c4.prtest, "*") << "error in SwanBpntlist: vc =      " << vc;
                io.write(c4.prtest, "*") << "error in SwanBpntlist: vcf =     " << vcf;
                io.write(c4.prtest, "*") << "error in SwanBpntlist: k =       " << k;
                io.write(c4.prtest, "*") << "error in SwanBpntlist: nbptot =  " << nbptot;
                fortran::Transfer record = io.write(c4.prtest, "*");
                record << "error in SwanBpntlist: blistot = ";
                for (int i = 0; i <= nbptot; ++i) {
                    record << blistot(i);
                }
            }
            return false;
        }
        return true;
    };

    // FACELOOP. A continue is SWAN's GOTO 10.
    bool more = true;
    for (; more; more = next_face()) {
        if (face(iface).atti(SwanGridobjects::fmarker) != 1) {
            continue;
        }

        if (firstvert) {
            const int icell = face(iface).atti(SwanGridobjects::facec1);
            const model::Celltype& c = cell(icell);

            // the vertices and faces of the cell
            fortran::Fixed<int, 3> v;
            v(1) = c.atti(SwanGridobjects::cellv1);
            v(2) = c.atti(SwanGridobjects::cellv2);
            v(3) = c.atti(SwanGridobjects::cellv3);

            fortran::Fixed<int, 3> fc;
            fc(1) = c.face(1).atti(SwanGridobjects::faceid);
            fc(2) = c.face(2).atti(SwanGridobjects::faceid);
            fc(3) = c.face(3).atti(SwanGridobjects::faceid);

            // the next vertex, counting the cell's vertices counterclockwise
            vn = 0;
            const int nov = c.nov;
            for (j = 1; j <= nov; ++j) {
                if (v(j) == vc) {
                    vn = v(fortran::mod(j, c.nov) + 1);
                    break;
                }
            }

            if (vn == 0) {
                continue;
            }
            if (vert(vn).atti(SwanGridobjects::vmarker) != 1) {
                continue;
            }

            // not across a bridge element, whose side from vc to vn is not on
            // the boundary, which would make the walk skip part of it
            if (j == 1 && face(fc(1)).atti(SwanGridobjects::fmarker) != 1) {
                if (c4.itest >= 30 || idebug == 1) {
                    io.write(c4.prtest, "*") << "bridge element encountered on face 1";
                }
                continue;
            }
            if (j == 2 && face(fc(2)).atti(SwanGridobjects::fmarker) != 1) {
                if (c4.itest >= 30 || idebug == 1) {
                    io.write(c4.prtest, "*") << "bridge element encountered on face 2";
                }
                continue;
            }
            if (j == 3 && face(fc(3)).atti(SwanGridobjects::fmarker) != 1) {
                if (c4.itest >= 30 || idebug == 1) {
                    io.write(c4.prtest, "*") << "bridge element encountered on face 3";
                }
                continue;
            }

            if (c4.itest >= 30 || idebug == 1) {
                io.write(c4.prtest, "*") << "next vertex found = " << vn;
            }

            firstvert = false;
        }

        // a boundary face from which the walk goes on
        const int v1 = face(iface).atti(SwanGridobjects::facev1);
        const int v2 = face(iface).atti(SwanGridobjects::facev2);

        if (v1 == vc) {
            if (v2 == vcf && vcf != blistot(k - 1)) {
                vc = vcf;
            }
            if (listed(v2)) {
                continue;
            }

            k = k + 1;
            blistot(k) = v2;
            vert(v2).atti(SwanGridobjects::bpol) = cd.nbpol;
            vc = v2;

            icntfc = 0;
        } else if (v2 == vc) {
            if (v1 == vcf && vcf != blistot(k - 1)) {
                vc = vcf;
            }
            if (listed(v1)) {
                continue;
            }

            k = k + 1;
            blistot(k) = v1;
            vert(v1).atti(SwanGridobjects::bpol) = cd.nbpol;
            vc = v1;

            icntfc = 0;
        } else if (vc == vcf) {
            // the polygon is closed; but where the walk has not left its
            // first vertex yet, go on to vn rather than double back
            if (vcf == blistot(k)) {
                if (c4.itest >= 30 || idebug == 1) {
                    io.write(c4.prtest, "*") << "REPEAT!";
                }
                k = k + 1;
                blistot(k) = vn;
                vert(vn).atti(SwanGridobjects::bpol) = cd.nbpol;
                vc = vn;

                icntfc = 0;

                continue;
            }

            if (listed(v1) && listed(v2)) {
                continue;
            }

            // the number of vertices of the polygon
            cd.nbpt(cd.nbpol) = k - nptemp;
            nptemp = k;

            if (c4.itest >= 30 || idebug == 1) {
                io.write(c4.prtest, "*") << "END OF POLYGON";
                io.write(c4.prtest, "*") << "v1 = " << v1 << "   v2 = " << v2;
            }

            // the first vertex of the next polygon
            vc = v1;
            vcf = vc;
            k = k + 1;
            blistot(k) = vc;
            cd.nbpol = cd.nbpol + 1;
            firstvert = true;
            vert(vc).atti(SwanGridobjects::bpol) = cd.nbpol;

            // NBPT has room for 10000 polygons, which SWAN goes on past.
            if (cd.nbpol > 10000) {
                msgerr(m, io, 2, " More than 10000 boundary polygons are found in grid");
            }

            icntfc = 0;
        }

        if (k == nbptot) {
            break;
        }
    }
    if (!more) {
        return;
    }

    // the number of vertices of the last polygon
    cd.nbpt(cd.nbpol) = nbptot - nptemp;

    // boundary vertices only in the list
    for (j = 1; j <= nbptot; ++j) {
        vc = blistot(j);
        if (vert(vc).atti(SwanGridobjects::vmarker) != 1) {
            fortran::Character<80> msgstr;
            fortran::write_internal(msgstr.span(), "(a,i4,a)")
                << " Vertex with index " << vc << " in boundary list is not a valid boundary point";
            msgerr(m, io, 2, msgstr.trimmed());
        }
    }

    // MAXVAL(NBPT), the most vertices of a polygon, and BLIST
    int maxnbp = std::numeric_limits<int>::min();
    for (int i = 1; i <= static_cast<int>(decltype(cd.nbpt)::kSize); ++i) {
        maxnbp = std::max(maxnbp, cd.nbpt(i));
    }

    int istat = 0;
    if (!cd.blist.allocated()) {
        try {
            cd.blist.allocate({maxnbp, cd.nbpol});
        } catch (const std::bad_alloc&) {
            istat = 1;
        }
    }
    if (istat != 0) {
        msgerr(m, io, 4, "Allocation problem in SwanBpntlist: array blist ");
        return;
    }
    cd.blist.fill(0);

    // BLIST, polygon by polygon
    k = 0;
    for (j = 1; j <= cd.nbpol; ++j) {
        for (int mm = 1; mm <= cd.nbpt(j); ++mm) {
            vc = blistot(k + mm);
            cd.blist(mm, j) = vc;
        }
        k = k + cd.nbpt(j);
    }

    blistot.deallocate();

    // the output curve along the first polygon
    model::Opsdat boundary;
    boundary.pstype = "C";
    int mip = cd.nbpt(1);
    boundary.mip = mip;
    boundary.xp.allocate({mip});
    boundary.yp.allocate({mip});
    boundary.psname = "BOUNDARY";
    for (int mm = 1; mm <= mip; ++mm) {
        vc = cd.blist(mm, 1);
        boundary.xp(mm) = vert(vc).attr(SwanGridobjects::vertx);
        boundary.yp(mm) = vert(vc).attr(SwanGridobjects::verty);
    }
    if (c4.itest >= 10) {
        io.write(c4.prtest, kGenerated) << "BOUNDARY" << mip;
    }
    append(m.outp_data, boundary);

    // the highest boundary marker below the exception markers
    int vmmax = 0;
    for (int jbg = 1; jbg <= cd.nbpol; ++jbg) {
        for (int ip = 1; ip <= cd.nbpt(jbg); ++ip) {
            const int ix = cd.blist(ip, jbg);
            vc = g.vmark(ix);
            if (vc < g.excmark) {
                vmmax = std::max(vmmax, vc);
            }
        }
    }

    // an output curve through the vertices of each marker
    int nbsum = 0;
    for (int i = 1; i <= static_cast<int>(decltype(cd.nbpt)::kSize); ++i) {
        nbsum = nbsum + cd.nbpt(i);
    }
    fortran::Array<int, 1> iarr1({nbsum});
    for (int vm = 1; vm <= vmmax; ++vm) {
        mip = 0;
        int jj = 0;
        for (int jbg = 1; jbg <= cd.nbpol; ++jbg) {
            // The first polygon is taken for the outer one (sea or
            // mainland), with its vertices counterclockwise.
            for (int ip = 1; ip <= cd.nbpt(jbg); ++ip) {
                const int ix = cd.blist(ip, jbg);
                if (g.vmark(ix) == vm && g.vmark(ix) < g.excmark) {
                    mip = mip + 1;
                    iarr1(mip) = ip;
                    // SWAN's message that the side is part of two polygons
                    // is commented out.
                    if (jj == 0) {
                        jj = jbg;
                    }
                }
            }
        }

        if (mip != 0) {
            fortran::Array<int, 1> iarr2({mip});
            for (int ipp = 1; ipp <= mip; ++ipp) {
                iarr2(ipp) = iarr1(ipp);
            }
            // the curve starts after the first gap in the positions
            int ish = 0;
            for (int ipp = 2; ipp <= mip; ++ipp) {
                if (iarr2(ipp) != iarr2(ipp - 1) + 1) {
                    ish = ipp - 1;
                    break;
                }
            }
            // CSHIFT(IARR2, ISH)
            const fortran::Array<int, 1> unshifted = iarr2;
            for (int ipp = 1; ipp <= mip; ++ipp) {
                iarr2(ipp) = unshifted(1 + (((ipp - 1) + ish) % mip));
            }

            model::Opsdat opstmp;
            opstmp.pstype = "C";
            opstmp.mip = mip;
            opstmp.xp.allocate({mip});
            opstmp.yp.allocate({mip});
            fortran::Character<7> intstr;
            fortran::write_internal(intstr.span(1, 7), "(I7)") << vm;
            int if_ = 0;
            int il = 0;
            txpbla(intstr.view(), if_, il);
            fortran::Character<8> psname;
            psname = "B" + std::string(intstr.substr(if_, il));
            opstmp.psname = psname.trimmed();
            for (int ipp = 1; ipp <= mip; ++ipp) {
                const int ip = iarr2(ipp);
                const int ix = cd.blist(ip, jj);
                // A marker found on several polygons takes the positions of
                // all from the first: past its last vertex BLIST holds 0, and
                // SWAN reads VERT(0), outside the array, which here gives 0.
                if (ix >= 1) {
                    opstmp.xp(ipp) = vert(ix).attr(SwanGridobjects::vertx);
                    opstmp.yp(ipp) = vert(ix).attr(SwanGridobjects::verty);
                } else {
                    opstmp.xp(ipp) = 0.F;
                    opstmp.yp(ipp) = 0.F;
                }
            }
            iarr2.deallocate();
            if (c4.itest >= 10) {
                io.write(c4.prtest, kGenerated) << psname.trimmed() << mip;
            }
            append(m.outp_data, opstmp);
        }
    }
    iarr1.deallocate();
}

}  // namespace barracuda::swan
