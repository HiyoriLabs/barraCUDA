// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swblkv.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

#include "command/for.hpp"
#include "command/node_suffix.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "grid/numstr.hpp"
#include "grid/txpbla.hpp"
#include "output/swanvtkpdatasets.hpp"
#include "output/swanvtkwritedata.hpp"
#include "output/swanvtkwriteheader.hpp"
#include "service/swbroadc.hpp"
#include "service/swgather.hpp"

namespace barracuda::swan {

void swblkv(model::Modules& m, fortran::Io& io, const int* oqi_, const double* oqr_,
            const int* ivtyp_, int mxk, int myk, const int* voqr_, const float* voq_,
            std::string_view pstype, std::string_view psname, const int* ionod_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBLKV");
    }
    auto& c2 = m.ocpcomm2;
    auto& od = m.outp_data;
    const auto& par = m.m_parall;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<const int, 1> oqi(oqi_, {4});
    const fortran::ArrayView<const double, 1> oqr(oqr_, {2});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});
    // SWAN sets IVAL and CDIR on the master only, and they start as zero and
    // NUL bytes on the others.
    std::array<int, 2> ival{};
    Filename cdir;
    Filename vdir;
    Filename pvdfnm;
    Filename pvtfil;
    Filename vtkfil;
    fortran::Character<4> pnum;
    fortran::Character<20> ctim;
    fortran::Character<1024> pvdline;
    int if_ = 0;
    int il = 0;
    const auto str = [](std::string_view text) { return std::string(text); };

    // The data the other nodes need.
    const int upvd = od.upvdf(oqi(2));
    vdir = fortran::trim(od.vtkdir(oqi(2)).view());
    if (par.iammaster) {
        ival[0] = upvd;
        cdir = vdir;
        ival[1] = cdir.len_trim();
    }
    swbroadc(m, io, ival.data(), 2, par.swint);
    swbroadc(m, io, cdir.data(), ival[1], par.swchar);
    if (stpnow(m, io)) {
        return;
    }

    const int iprc = par.inode;

    // The file's extension, and the time step's counter in its name.
    c2.filenm = od.outp_files(oqi(2));
    bool lc = false;
    int ilpos = fortran::index(c2.filenm.view(), ".VT");
    if (ilpos == 0) {
        lc = true;
        ilpos = fortran::index(c2.filenm.view(), ".vt");
    }
    ilpos = ilpos - 1;
    if (ival[0] > 0) {
        fortran::write_internal(ctim.span(1, 20), "(I20)") << od.ntvtk(oqi(2));
        txpbla(ctim.view(), if_, il);
        write_substring(c2.filenm, ilpos + 1, ilpos + il - if_ + 2, "(A)",
                        "_" + str(ctim.substr(if_, il)));
        ilpos = ilpos + il - if_ + 2;
    }
    int ilpos2 = 0;
    if (par.parll) {
        ilpos2 = ilpos;
        pvtfil = c2.filenm;
        write_substring(c2.filenm, ilpos + 1, ilpos + 4, "('_',I3.3)", iprc);
        ilpos = ilpos + 4;
    }
    if (fortran::equal(pstype, "F") || fortran::equal(pstype, "H")) {
        // A structured output grid.
        if (lc) {
            write_substring(c2.filenm, ilpos + 1, ilpos + 4, "(A4)", ".vts");
            if (par.parll) {
                write_substring(pvtfil, ilpos2 + 1, ilpos2 + 5, "(A5)", ".pvts");
            }
        } else {
            write_substring(c2.filenm, ilpos + 1, ilpos + 4, "(A4)", ".VTS");
            if (par.parll) {
                write_substring(pvtfil, ilpos2 + 1, ilpos2 + 5, "(A5)", ".PVTS");
            }
        }
    } else if (fortran::equal(pstype, "U")) {
        // An unstructured one.
        if (lc) {
            write_substring(c2.filenm, ilpos + 1, ilpos + 4, "(A4)", ".vtu");
            if (par.parll) {
                write_substring(pvtfil, ilpos2 + 1, ilpos2 + 5, "(A5)", ".pvtu");
            }
        } else {
            write_substring(c2.filenm, ilpos + 1, ilpos + 4, "(A4)", ".VTU");
            if (par.parll) {
                write_substring(pvtfil, ilpos2 + 1, ilpos2 + 5, "(A5)", ".PVTU");
            }
        }
    }
    vtkfil = c2.filenm;

    // The time step and its file in the collection file.
    if (ival[0] > 0) {
        if (!par.parll) {
            vtkfil = str(vdir.substr(1, ival[1])) + str(c2.dirch2.view()) + str(c2.filenm.view());
            pvdfnm = vtkfil;
        } else {
            fortran::write_internal(pnum.span(1, 4), "(A1,I3.3)") << (lc ? "p" : "P") << iprc;
            vtkfil = str(cdir.substr(1, ival[1])) + str(c2.dirch2.view()) + str(pnum.view()) +
                     str(c2.dirch2.view()) + str(c2.filenm.view());
            pvtfil = str(cdir.substr(1, ival[1])) + str(c2.dirch2.view()) + str(pvtfil.view());
            pvdfnm = pvtfil;
        }
        if (par.iammaster) {
            ctim = numstr(model::Ocpcomm4::inan, static_cast<float>(oqr(1) - oqr(2)), "(F15.5)");
            txpbla(ctim.view(), if_, il);
            pvdline = "    <DataSet timestep=\"" + str(ctim.substr(if_, il)) +
                      "\" part=\"0\" file=\"" + str(pvdfnm.substr(1, pvdfnm.len_trim())) + "\"/>";
            io.write(upvd, "(A)") << pvdline.trimmed();
        }
    }

    // The part of the output grid this node writes.
    int mxkf = 0;
    int mxkl = 0;
    int mykf = 0;
    int mykl = 0;
    // IARRC (4, 0:NPROC-1), which SWAN starts as zero.
    fortran::Array<int, 2> iarrc({fortran::Bounds(1, 4), fortran::Bounds(0, par.nproc - 1)});
    if (!par.parll) {
        mxkf = 1;
        mxkl = mxk;
        mykf = 1;
        mykl = myk;
        iarrc.fill(0);
    } else {
        mxkf = mxk + 1;
        mxkl = 0;
        mykf = myk + 1;
        mykl = 0;
        for (int iyk = 1; iyk <= myk; ++iyk) {
            const int ip = (iyk - 1) * mxk;
            for (int ixk = 1; ixk <= mxk; ++ixk) {
                if (ionod(ip + ixk) == par.inode) {
                    mxkf = std::min(ixk, mxkf);
                    mxkl = std::max(ixk, mxkl);
                    mykf = std::min(iyk, mykf);
                    mykl = std::max(iyk, mykl);
                }
            }
        }
        if (mxkf >= mxkl - 1 || (m.swcomm2.optg != 5 && mykf >= mykl - 1)) {
            mxkf = 1;
            mxkl = 0;
            mykf = 1;
            mykl = 0;
        }
        std::array<int, 4> iarrl = {mxkf, mxkl, mykf, mykl};
        swgather(m, io, iarrc.data(), 4 * par.nproc, iarrl.data(), 4, par.swint);
        if (stpnow(m, io)) {
            return;
        }
    }
    const int len = (mxkl - mxkf + 1) * (mykl - mykf + 1);

    const int nvar = oqi(3);

    // A parallel VTK file, which names the nodes' files.
    if (par.parll && par.iammaster) {
        int upvt = 0;
        int iostat = -1;
        for_(m, io, upvt, pvtfil, "UF", iostat);
        if (stpnow(m, io)) {
            return;
        }
        int mxe = std::numeric_limits<int>::min();
        int mye = std::numeric_limits<int>::min();
        for (int iproc = 0; iproc <= par.nproc - 1; ++iproc) {
            mxe = std::max(mxe, iarrc(2, iproc));
            mye = std::max(mye, iarrc(4, iproc));
        }
        swanvtkpdatasets(m, io, upvt, pstype, nvar, ivtyp_, mxe, mye, c2.filenm, upvd, psname,
                         iarrc.data());
    }

    // The VTK file, which FOR names a unit for, connected again for
    // unformatted stream access.
    int uvtk = 0;
    int iostat = -1;
    for_(m, io, uvtk, vtkfil, "UF", iostat);
    if (stpnow(m, io)) {
        return;
    }
    io.close(uvtk);
    io.open({.unit = uvtk,
             .file = vtkfil.view(),
             .status = "REPLACE",
             .form = "UNFORMATTED",
             .access = "STREAM"});
    swanvtkwriteheader(m, io, uvtk, pstype, nvar, ivtyp_, mxkf, mxkl, mykf, mykl);

    // The appended data.
    swanvtkwritedata(m, io, uvtk, pstype, nvar, ivtyp_, voqr_, voq_, len, mxk, myk, ionod_);
}

}  // namespace barracuda::swan
