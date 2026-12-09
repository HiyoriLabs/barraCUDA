// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre2.ftn.

#include "command/swreps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inintg.hpp"
#include "command/inkeyw.hpp"
#include "command/inreal.hpp"
#include "command/keywis.hpp"
#include "command/nwline.hpp"
#include "command/ocpmix.hpp"
#include "command/siray.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "service/readxy.hpp"
#include "service/refixy.hpp"

namespace barracuda::swan {
namespace {

// TYPE XYPT: a point of a curve, ray or isoline while it is read.
struct Xypt {
    float x{};
    float y{};
    float xq{};
    float yq{};
};

// FOPS = OPSTMP for the first point set, COPS%NEXTOPS => OPSTMP after it.
void append(model::OutpData& o, model::Opsdat&& opstmp) {
    if (!o.lops) {
        o.fops.resize(1);
        o.fops[0] = std::move(opstmp);
        o.lops = true;
    } else {
        o.fops.push_back(std::move(opstmp));
    }
}

// DEALLOCATE (TMP), TMP being the last point SWREPS allocated. When it
// allocated none, TMP is undefined in SWAN; the port takes it null, for which
// gfortran stops the run.
void deallocate_tmp(bool allocated, int line) {
    if (!allocated) {
        (void)std::fprintf(stderr,
                           "At line %d of file swanpre2.f\n"
                           "Fortran runtime error: Attempt to DEALLOCATE unallocated 'tmp'\n",
                           line);
        std::exit(2);  // NOLINT(concurrency-mt-unsafe)
    }
}

// SWREPS's labels for a READ of a nest grid's file: ERR= and END=.
constexpr int kReadError = 910;
constexpr int kEndOfFile = 950;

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

// The vertices of an unstructured nest grid, as NGRID UNSTRUCTURED reads
// them, and the label of a READ that failed, or 0.
struct NestVertices {
    int nvtx = 0;
    fortran::Array<float, 1> xg;
    fortran::Array<float, 1> yg;
    fortran::Array<int, 1> vm;
    int label = 0;
};

// The EASYMESH form, from the open file <name>.n. SWAN reads each vertex
// into XG(I), YG(I) and VM(I) with I, a local that nothing sets, zero:
// outside the arrays, where the port drops the writes. So the arrays keep
// what ALLOCATE gave them, undefined in SWAN and zero here, and no vertex is
// a boundary point.
NestVertices easymesh_vertices(fortran::Io& io, int nds) {
    NestVertices v;
    {
        fortran::Transfer read = io.read(nds, "*", kEndAndError);
        read >> v.nvtx;
        v.label = branch(read);
        if (v.label != 0) {
            return v;
        }
    }
    v.xg.allocate({v.nvtx});
    v.yg.allocate({v.nvtx});
    v.vm.allocate({v.nvtx});
    float x = 0.F;
    float y = 0.F;
    int marker = 0;
    for (int kk = 1; kk <= v.nvtx; ++kk) {
        fortran::Transfer read = io.read(nds, "((6x,2e22.15,i3))", kEndAndError);
        read >> x >> y >> marker;
        v.label = branch(read);
        if (v.label != 0) {
            return v;
        }
    }
    io.close(nds);
    return v;
}

// The TRIANGLE form, from the open file <name>.node, or nothing after
// MSGERR when the file has no boundary markers.
NestVertices triangle_vertices(model::Modules& m, fortran::Io& io, int nds, bool& marked) {
    NestVertices v;
    int ndim = 0;
    int nattr = 0;
    int nbmark = 0;
    {
        fortran::Transfer read = io.read(nds, "*", kEndAndError);
        read >> v.nvtx >> ndim >> nattr >> nbmark;
        v.label = branch(read);
        if (v.label != 0) {
            return v;
        }
    }
    v.xg.allocate({v.nvtx});
    v.yg.allocate({v.nvtx});
    v.vm.allocate({v.nvtx});
    marked = nbmark != 0;
    if (!marked) {
        msgerr(m, io, 4, "boundary marker for vertices/faces must be specified ");
        return v;
    }
    int i = 0;
    float rdum = 0.F;
    for (int kk = 1; kk <= v.nvtx; ++kk) {
        fortran::Transfer read = io.read(nds, "*", kEndAndError);
        // One attribute at most, whatever NATTR says, as SWAN reads it.
        if (nattr == 0) {
            read >> i >> v.xg(i) >> v.yg(i) >> v.vm(i);
        } else {
            read >> i >> v.xg(i) >> v.yg(i) >> rdum >> v.vm(i);
        }
        v.label = branch(read);
        if (v.label != 0) {
            return v;
        }
    }
    io.close(nds);
    return v;
}

}  // namespace

void swreps(model::Modules& m, fortran::Io& io, bool& found, const float* botlev_,
            const float* watlev_) {
    static int ient = 0;
    strace(m, io, ient, "SWREPS");
    auto& c1 = m.ocpcomm1;
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.ocpcomm4;
    auto& o = m.outp_data;

    fortran::Character<16> psname;
    fortran::Character<16> prname;
    const auto name_too_long = [&](std::string_view message) {
        if (c1.lencst > 8) {
            msgerr(m, io, 2, message);
        }
    };

    // FRAME
    if (keywis(m, io, "FRA")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (FRA) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        float xpfr = 0.F;
        float ypfr = 0.F;
        readxy(m, io, "XPFR", "YPFR", xpfr, ypfr, "REQ", 0.F, 0.F);
        opstmp.opr(1) = xpfr;
        opstmp.opr(2) = ypfr;
        float alpk = 0.F;
        inreal(m, io, "ALPFR", alpk, "REQ", 0.F);
        if (m.swcomm4.kspher > 0 && !eqreal(m, io, alpk, 0.F)) {
            msgerr(m, io, 2, "[alpfr] must be 0 with spherical coordinates");
        }
        float xlenfr = 0.F;
        float ylenfr = 0.F;
        inreal(m, io, "XLENFR", xlenfr, "REQ", 0.F);
        inreal(m, io, "YLENFR", ylenfr, "REQ", 0.F);
        opstmp.opr(3) = xlenfr;
        opstmp.opr(4) = ylenfr;
        opstmp.opr(5) = c3.pi2 * (alpk / 360.F - static_cast<float>(fortran::nint(alpk / 360.F)));
        int mxk = 0;
        int myk = 0;
        inintg(m, io, "MXFR", mxk, "STA", 20);
        inintg(m, io, "MYFR", myk, "STA", 20);
        opstmp.pstype = "F";
        opstmp.opi(1) = mxk + 1;
        opstmp.opi(2) = myk + 1;
        opstmp.xp.allocate({0});
        opstmp.yp.allocate({0});
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // GROUP (SUBGRID)
    if (keywis(m, io, "GROUP") || keywis(m, io, "SUBG")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (GROUP) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        if (c2.optg == 5) {
            msgerr(m, io, 2, " Keyword GROUP not supported in unstructured grid");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        inkeyw(m, io, "STA", " ");
        ignore(m, io, "SUBG");
        int ix1 = 0;
        int ix2 = 0;
        int iy1 = 0;
        int iy2 = 0;
        inintg(m, io, "IX1", ix1, "REQ", 0);
        inintg(m, io, "IX2", ix2, "REQ", 0);
        inintg(m, io, "IY1", iy1, "REQ", 0);
        inintg(m, io, "IY2", iy2, "REQ", 0);
        const auto& p = m.m_parall;
        if (ix1 < 0 || ix2 > p.mxcgl - 1 || ix1 > ix2 || iy1 < 0 || iy2 > p.mycgl - 1 ||
            iy1 > iy2) {
            msgerr(m, io, 3, "Check corners of GROUP (SUBGRID) command");
            msgerr(m, io, 3, " .........the values should be.........");
            msgerr(m, io, 3, "ix1<ix2 and both between 0 and MXC");
            msgerr(m, io, 3, "iy1<iy2 and both between 0 and MYC");
        }
        // With another grid type SWAN leaves PSTYPE, OPR and OPI undefined;
        // the port leaves them as the node starts.
        if (c2.optg == 3) {
            opstmp.pstype = "H";
            const int mxk = ix2 - ix1;
            const int myk = iy2 - iy1;
            opstmp.opr(1) = static_cast<float>(ix2);
            opstmp.opr(2) = static_cast<float>(iy2);
            opstmp.opr(3) = static_cast<float>(ix1);
            opstmp.opr(4) = static_cast<float>(iy1);
            opstmp.opr(5) = 0.F;
            opstmp.opi(1) = mxk + 1;
            opstmp.opi(2) = myk + 1;
        } else if (c2.optg == 1) {
            opstmp.pstype = "F";
            if (ix1 != ix2) {
                opstmp.opr(3) = static_cast<float>(ix2 - ix1) * c3.dx;
            } else {
                opstmp.opr(3) = 0.01F;
            }
            if (iy1 != iy2) {
                opstmp.opr(4) = static_cast<float>(iy2 - iy1) * c3.dy;
            } else {
                opstmp.opr(4) = 0.01F;
            }
            opstmp.opr(1) = c3.xpc + static_cast<float>(ix1) * c3.dx * c3.cospc -
                            static_cast<float>(iy1) * c3.dy * c3.sinpc;
            opstmp.opr(2) = c3.ypc + static_cast<float>(ix1) * c3.dx * c3.sinpc +
                            static_cast<float>(iy1) * c3.dy * c3.cospc;
            opstmp.opr(5) = c3.alpc;
            const int mxk = ix2 - ix1;
            const int myk = iy2 - iy1;
            opstmp.opi(1) = mxk + 1;
            opstmp.opi(2) = myk + 1;
            if (c4.itest >= 20 || m.swcomm4.intes >= 10) {
                auto w = io.write(c4.printf, "(' Subgrid parms.', 5(1X,E12.4))");
                for (int ii = 1; ii <= 5; ++ii) {
                    w << opstmp.opr(ii);
                }
            }
        }
        opstmp.xp.allocate({0});
        opstmp.yp.allocate({0});
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // CURVE
    if (keywis(m, io, "CURV")) {
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        opstmp.pstype = "C";
        nwline(m, io);
        if (stpnow(m, io)) {
            return;
        }
        float xp = 0.F;
        float yp = 0.F;
        readxy(m, io, "XP1", "YP1", xp, yp, "REQ", 0.F, 0.F);
        std::vector<Xypt> points{{xp, yp}};
        for (;;) {
            int intv = 0;
            inintg(m, io, "INT", intv, "REP", -1);
            if (intv == -1) {
                break;
            }
            if (intv <= 0) {
                msgerr(m, io, 2, "INT is negative or zero");
                intv = 1;
            }
            const float xp1 = xp;
            const float yp1 = yp;
            readxy(m, io, "XP", "YP", xp, yp, "REQ", 0.F, 0.F);
            if (c4.itest >= 200 || m.swcomm4.intes >= 20) {
                io.write(c4.printf, "('COORDINATES OF OUTPUT POINTS FOR CURVE  : ', A)")
                    << psname.view();
            }
            for (int jj = 1; jj <= intv; ++jj) {
                points.push_back(
                    {xp1 + static_cast<float>(jj) * (xp - xp1) / static_cast<float>(intv),
                     yp1 + static_cast<float>(jj) * (yp - yp1) / static_cast<float>(intv)});
            }
        }
        const int mip = static_cast<int>(points.size());
        opstmp.xp.allocate({mip});
        opstmp.yp.allocate({mip});
        for (int jj = 1; jj <= mip; ++jj) {
            const Xypt& curr = points[static_cast<std::size_t>(jj - 1)];
            opstmp.xp(jj) = curr.x;
            opstmp.yp(jj) = curr.y;
            if (c4.itest >= 200 || m.swcomm4.intes >= 50) {
                io.write(c4.printf, "(' POINT(',I4,')','  (IX,IY) -> ',2F10.2)")
                    << jj << curr.x << curr.y;
            }
        }
        deallocate_tmp(mip > 1, 516);
        opstmp.mip = mip;
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // POINTS
    if (keywis(m, io, "POIN")) {
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        opstmp.pstype = "P";
        inkeyw(m, io, "STA", " ");
        bool pp = false;
        int nds = 0;
        if (keywis(m, io, "FILE")) {
            int iostat = 0;
            pp = true;
            incstr(m, io, "FNAME", m.ocpcomm2.filenm.span(), "REQ", " ");
            for_(m, io, nds, m.ocpcomm2.filenm, "OF", iostat);
            if (stpnow(m, io)) {
                return;
            }
        }
        std::vector<Xypt> points;
        for (;;) {
            float xp = 0.F;
            float yp = 0.F;
            if (pp) {
                int ierr = 0;
                refixy(m, io, nds, xp, yp, ierr);
                if (ierr == -1) {
                    break;
                }
                if (ierr == -2) {
                    msgerr(m, io, 2, "Error reading point coord. from file");
                    goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
                }
            } else {
                readxy(m, io, "XP", "YP", xp, yp, "REP", -1.E10F, -1.E10F);
                if (xp < -0.9E10F) {
                    break;
                }
            }
            points.push_back({xp, yp});
        }
        const int mip = static_cast<int>(points.size());
        opstmp.xp.allocate({mip});
        opstmp.yp.allocate({mip});
        for (int jj = 1; jj <= mip; ++jj) {
            opstmp.xp(jj) = points[static_cast<std::size_t>(jj - 1)].x;
            opstmp.yp(jj) = points[static_cast<std::size_t>(jj - 1)].y;
        }
        // DEALLOCATE (TMP): the reference frees TMP here without the check it
        // makes for CURVE, RAY and ISOLINE, so with no point read the port
        // takes TMP null and goes on.
        opstmp.mip = mip;
        if (mip == 0) {
            msgerr(m, io, 2, "No output points found");
        }
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // RAY
    if (keywis(m, io, "RAY")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (RAY) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Opsdat opstmp;
        incstr(m, io, "RNAME", psname.span(), "REQ", " ");
        name_too_long("RNAME is too long");
        opstmp.psname = psname;
        opstmp.pstype = "R";
        nwline(m, io);
        if (stpnow(m, io)) {
            return;
        }
        Xypt last;
        readxy(m, io, "XP1", "YP1", last.x, last.y, "REQ", 0.F, 0.F);
        readxy(m, io, "XQ1", "YQ1", last.xq, last.yq, "REQ", 0.F, 0.F);
        std::vector<Xypt> rays{last};
        for (;;) {
            int intd = 0;
            inintg(m, io, "INT", intd, "REP", -1);
            if (intd == -1) {
                break;
            }
            if (intd <= 0) {
                msgerr(m, io, 2, "INT negative or zero");
                intd = 1;
            }
            const Xypt first = last;
            readxy(m, io, "XP", "YP", last.x, last.y, "REQ", 0.F, 0.F);
            readxy(m, io, "XQ", "YQ", last.xq, last.yq, "REQ", 0.F, 0.F);
            for (int jj = 1; jj <= intd; ++jj) {
                const float r = static_cast<float>(jj);
                const float d = static_cast<float>(intd);
                rays.push_back({first.x + r * (last.x - first.x) / d,
                                first.y + r * (last.y - first.y) / d,
                                first.xq + r * (last.xq - first.xq) / d,
                                first.yq + r * (last.yq - first.yq) / d});
            }
        }
        const int mip = static_cast<int>(rays.size());
        opstmp.xp.allocate({mip});
        opstmp.yp.allocate({mip});
        opstmp.xq.allocate({mip});
        opstmp.yq.allocate({mip});
        for (int jj = 1; jj <= mip; ++jj) {
            const Xypt& curr = rays[static_cast<std::size_t>(jj - 1)];
            opstmp.xp(jj) = curr.x;
            opstmp.yp(jj) = curr.y;
            opstmp.xq(jj) = curr.xq;
            opstmp.yq(jj) = curr.yq;
        }
        deallocate_tmp(mip > 1, 672);
        opstmp.mip = mip;
        if (mip == 1) {
            msgerr(m, io, 1, "Only one ray is defined");
        }
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // ISOLINE
    if (keywis(m, io, "ISO")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (ISO) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        incstr(m, io, "RNAME", prname.span(), "REQ", " ");
        name_too_long("RNAME is too long");
        inkeyw(m, io, "STA", "DEP");
        bool botdep = false;
        if (keywis(m, io, "BOT")) {
            botdep = true;
        } else {
            ignore(m, io, "DEP");
            botdep = false;
            if (c2.dyndep) {
                msgerr(m, io, 2, "depths will vary with time");
            }
        }
        float dp = 0.F;
        inreal(m, io, "DEP", dp, "REP", -1.E10F);
        std::size_t rops = 0;
        while (!fortran::equal(o.fops[rops].psname.view(), prname.view())) {
            if (rops + 1 >= o.fops.size()) {
                msgerr(m, io, 2, "Set of rays not defined");
                goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
            }
            ++rops;
        }
        if (o.fops[rops].pstype != "R") {
            msgerr(m, io, 2, "Ray name set assigned to set of output locations");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        const int mipr = o.fops[rops].mip;
        opstmp.pstype = "C";
        std::vector<Xypt> points;
        for (int ik = 1; ik <= mipr; ++ik) {
            const model::Opsdat& ray = o.fops[rops];
            const float xp = ray.xp(ik);
            const float yp = ray.yp(ik);
            const float xq = ray.xq(ik);
            const float yq = ray.yq(ik);
            float xx = 0.F;
            float yy = 0.F;
            const int ii = siray(m, io, dp, xp, yp, xq, yq, xx, yy, botdep, botlev_, watlev_);
            if (ii == 0) {
                io.write(c4.printf, "(' No point with depth ',F5.2, ' is found in ray :',4F10.2)")
                    << dp << xp + c2.xoffs << yp + c2.yoffs << xq + c2.xoffs << yq + c2.yoffs;
            } else {
                points.push_back({xx, yy});
            }
        }
        const int mip = static_cast<int>(points.size());
        opstmp.xp.allocate({mip});
        opstmp.yp.allocate({mip});
        for (int ik = 1; ik <= mip; ++ik) {
            opstmp.xp(ik) = points[static_cast<std::size_t>(ik - 1)].x;
            opstmp.yp(ik) = points[static_cast<std::size_t>(ik - 1)].y;
        }
        deallocate_tmp(mip > 0, 769);
        if (mip == 0) {
            msgerr(m, io, 2, "No points with valid depth found");
        }
        opstmp.mip = mip;
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }

    // NGRID
    if (keywis(m, io, "NGR")) {
        if (c3.oned) {
            msgerr(m, io, 2, " Illegal keyword (NGR) in combination with 1D-computation");
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        model::Opsdat opstmp;
        incstr(m, io, "SNAME", psname.span(), "REQ", " ");
        name_too_long("SNAME is too long");
        opstmp.psname = psname;
        opstmp.pstype = "N";
        inkeyw(m, io, "STA", " ");
        if (keywis(m, io, "UNSTRUC")) {
            fortran::Character<80> basenm;
            int nds = 0;
            int iostat = 0;
            inkeyw(m, io, "STA", "TRIA");
            const bool easymesh = keywis(m, io, "EASY");
            if (easymesh) {
                incstr(m, io, "FNAME", basenm.span(), "REQ", " ");
                m.ocpcomm2.filenm = std::string(basenm.trimmed()) + ".n";
            } else {
                ignore(m, io, "TRIA");
                incstr(m, io, "FNAME", basenm.span(), "REQ", " ");
                m.ocpcomm2.filenm = std::string(basenm.trimmed()) + ".node";
            }
            for_(m, io, nds, m.ocpcomm2.filenm, "OF", iostat);
            if (stpnow(m, io)) {
                return;
            }
            bool marked = true;
            const NestVertices v =
                easymesh ? easymesh_vertices(io, nds) : triangle_vertices(m, io, nds, marked);
            if (v.label != 0) {
                // 910 and 950: INQUIRE (UNIT=NDS, NAME=FILENM), then the error.
                const fortran::Inquiry inquiry = io.inquire_unit(nds);
                if (inquiry.named) {
                    m.ocpcomm2.filenm = inquiry.name;
                }
                const std::string_view what = v.label == kReadError
                                                  ? "error reading data from file "
                                                  : "unexpected end of file in file ";
                msgerr(m, io, 4, std::string(what) + m.ocpcomm2.filenm.str());
                return;
            }
            if (!marked) {
                return;
            }
            // The boundary points of the nest grid, its vertices with a
            // marker, in their order.
            int mip = 0;
            for (int kk = 1; kk <= v.nvtx; ++kk) {
                if (v.vm(kk) != 0) {
                    ++mip;
                }
            }
            opstmp.xp.allocate({mip});
            opstmp.yp.allocate({mip});
            int i = 0;
            for (int kk = 1; kk <= v.nvtx; ++kk) {
                if (v.vm(kk) != 0) {
                    ++i;
                    opstmp.xp(i) = v.xg(kk) - c2.xoffs;
                    opstmp.yp(i) = v.yg(kk) - c2.yoffs;
                }
            }
            opstmp.mip = mip;
            // for the check of the nest against the computational and bottom
            // grids
            opstmp.opr(1) = -999.F;
            if (mip == 0) {
                msgerr(m, io, 1, "No output points found");
            }
            append(o, std::move(opstmp));
            goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
        }
        float xpcn = 0.F;
        float ypcn = 0.F;
        readxy(m, io, "XPN", "YPN", xpcn, ypcn, "REQ", 0.F, 0.F);
        float alpcn = 0.F;
        float xnlen = 0.F;
        float ynlen = 0.F;
        inreal(m, io, "ALPN", alpcn, "REQ", 0.F);
        inreal(m, io, "XLENN", xnlen, "REQ", 0.F);
        inreal(m, io, "YLENN", ynlen, "REQ", 0.F);
        const float altnp = alpcn / 360.F;
        const float ang = c3.pi2 * (altnp - static_cast<float>(fortran::nint(altnp)));
        // With another grid type SWAN leaves DXN and DYN undefined; the port
        // takes 0.
        float dxn = 0.F;
        float dyn = 0.F;
        if (c2.optg == 1) {
            const float cosa = math::cos(ang - c3.alpc);
            const float sina = math::sin(ang - c3.alpc);
            const float cosa2 = cosa * cosa;
            const float sina2 = sina * sina;
            dxn = c3.dx * cosa2 + c3.dy * sina2;
            dyn = c3.dx * sina2 + c3.dy * cosa2;
        } else if (c2.optg == 3) {
            dxn = (c3.xclen + c3.yclen) / static_cast<float>(m.m_parall.mxcgl + m.m_parall.mycgl);
            dyn = dxn;
        } else if (c2.optg == 5) {
            dxn = 0.5F * (m.swangriddata.mingsiz + m.swangriddata.maxgsiz);
            dyn = dxn;
        }
        int mxn = 0;
        int myn = 0;
        inintg(m, io, "MXN", mxn, "STA", std::max(1, fortran::nint(xnlen / dxn)));
        inintg(m, io, "MYN", myn, "STA", std::max(1, fortran::nint(ynlen / dyn)));
        int mip = 0;
        const int boundary = 2 * (mxn + myn);
        opstmp.xp.allocate({boundary});
        opstmp.yp.allocate({boundary});
        float xf = xpcn;
        float yf = ypcn;
        for (int i = 1; i <= 4; ++i) {
            int inte = mxn;
            float alon = xnlen;
            const float angle = ang + c3.pi2 * (90.F * static_cast<float>(i - 1)) / 360.F;
            if (i == 2 || i == 4) {
                inte = myn;
                alon = ynlen;
            }
            const float xi = xf;
            const float yi = yf;
            xf = xi + alon * math::cos(angle);
            yf = yi + alon * math::sin(angle);
            for (int kk = 1; kk <= inte; ++kk) {
                ++mip;
                opstmp.xp(mip) = xi + static_cast<float>(kk) * (xf - xi) / static_cast<float>(inte);
                opstmp.yp(mip) = yi + static_cast<float>(kk) * (yf - yi) / static_cast<float>(inte);
            }
        }
        opstmp.mip = mip;
        opstmp.opr(1) = xnlen;
        opstmp.opr(2) = ynlen;
        opstmp.opr(3) = xpcn;
        opstmp.opr(4) = ypcn;
        opstmp.opr(5) = c3.pi2 * (alpcn / 360.F - static_cast<float>(fortran::nint(alpcn / 360.F)));
        opstmp.opi(1) = mxn;
        opstmp.opi(2) = myn;
        if (mip == 0) {
            msgerr(m, io, 1, "No output points found");
        }
        append(o, std::move(opstmp));
        goto l800;  // NOLINT(cppcoreguidelines-avoid-goto)
    }
    return;

l800:
    found = true;
}

}  // namespace barracuda::swan
