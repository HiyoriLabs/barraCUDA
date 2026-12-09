// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanpre1.ftn.

#include "command/backup.hpp"

#include <string_view>

#include "command/for.hpp"
#include "command/ignore.hpp"
#include "command/incstr.hpp"
#include "command/inkeyw.hpp"
#include "command/keywis.hpp"
#include "command/node_suffix.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "output/wrspec.hpp"

namespace barracuda::swan {

void backup(model::Modules& m, fortran::Io& io, const float* ac2_, const float* spcsig_,
            const float* spcdir_, const int* kgrpnt_, const float* xcgrid_, const float* ycgrid_) {
    static int ient = 0;
    strace(m, io, ient, "BACKUP");
    const auto& o2 = m.ocpcomm2;
    const auto& s1 = m.swcomm1;
    const auto& s2 = m.swcomm2;
    const auto& s3 = m.swcomm3;
    const auto& sg = m.swangriddata;
    const int mxc = s3.mxc;
    const int myc = s3.myc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {s3.mdc, s3.msc, s3.mcgrd});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {s3.msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {s3.mdc, 6});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    // A grid point whose coordinates are both the exception value.
    const auto exception_point = [&](int ix, int iy) {
        return eqreal(m, io, xcgrid(ix, iy), s2.excfld(8)) &&
               eqreal(m, io, ycgrid(ix, iy), s2.excfld(9));
    };

    auto& filenm = m.ocpcomm2.filenm;
    incstr(m, io, "FNAME", filenm.span(), "REQ", " ");
    if (m.m_parall.parll) {
        node_suffix(m);
    }
    int nref = 0;
    int iostat = 0;
    inkeyw(m, io, "STA", "FREE");
    if (keywis(m, io, "UNF") || keywis(m, io, "BIN")) {
        for_(m, io, nref, filenm, "UU", iostat);
        if (stpnow(m, io)) {
            return;
        }
        io.write_unformatted(nref) << o2.vertxt;
        io.write_unformatted(nref) << o2.projid << o2.projnr;
        io.write_unformatted(nref) << s3.nstatm;
        if (s3.nstatm == 1) {
            io.write_unformatted(nref) << m.ocpcomm4.itmopt;
        }
        io.write_unformatted(nref) << s2.optg;
        if (s2.optg != 5) {
            io.write_unformatted(nref) << mxc * myc << mxc << myc;
            for (int ix = 1; ix <= mxc; ++ix) {
                for (int iy = 1; iy <= myc; ++iy) {
                    if (exception_point(ix, iy)) {
                        io.write_unformatted(nref)
                            << s2.excfld(8) + s2.xoffs << s2.excfld(9) + s2.yoffs;
                    } else {
                        io.write_unformatted(nref)
                            << xcgrid(ix, iy) + s2.xoffs << ycgrid(ix, iy) + s2.yoffs;
                    }
                }
            }
        } else {
            io.write_unformatted(nref) << sg.nverts;
            for (int k = 1; k <= sg.nverts; ++k) {
                io.write_unformatted(nref) << sg.xcugrd(k) + s2.xoffs << sg.ycugrd(k) + s2.yoffs;
            }
        }
        io.write_unformatted(nref) << s3.msc;
        for (int is = 1; is <= s3.msc; ++is) {
            io.write_unformatted(nref) << spcsig(is) / s3.pi2;
        }
        io.write_unformatted(nref) << s3.mdc;
        for (int id = 1; id <= s3.mdc; ++id) {
            io.write_unformatted(nref) << spcdir(id, 1) * 180.F / s3.pi;
        }
        if (s3.nstatm == 1) {
            io.write_unformatted(nref) << s1.chtime;
        }
        // AC2(:,:,INDX), in one record.
        const auto write_spectrum = [&](int indx) {
            auto record = io.write_unformatted(nref);
            for (int is = 1; is <= s3.msc; ++is) {
                for (int id = 1; id <= s3.mdc; ++id) {
                    record << ac2(id, is, indx);
                }
            }
        };
        if (s2.optg != 5) {
            for (int ix = 1; ix <= mxc; ++ix) {
                for (int iy = 1; iy <= myc; ++iy) {
                    const int indx = kgrpnt(ix, iy);
                    io.write_unformatted(nref) << indx;
                    if (indx != 1) {
                        write_spectrum(indx);
                    }
                }
            }
        } else {
            for (int k = 1; k <= sg.nverts; ++k) {
                write_spectrum(k);
            }
        }
    } else {
        ignore(m, io, "FREE");
        for_(m, io, nref, filenm, "UF", iostat);
        if (stpnow(m, io)) {
            return;
        }
        constexpr std::string_view kF102 = "(A, T41, A)";
        constexpr std::string_view kF103 = "(I6, T41, A)";
        io.write(nref, kF102) << "SWAN   1" << "Swan standard file, version";
        if (s3.nstatm == 1) {
            io.write(nref, kF102) << "TIME" << "time-dependent data";
            io.write(nref, kF103) << m.ocpcomm4.itmopt << "time coding option";
        }
        std::string_view crform;
        if (m.swcomm4.kspher == 0) {
            io.write(nref, kF102) << "LOCATIONS" << "locations in x-y-space";
            crform = "(2F14.4)";
        } else {
            io.write(nref, kF102) << "LONLAT" << "locations on the globe";
            crform = "(2F12.6)";
        }
        const auto sum = [](float a, float b) {
            return static_cast<double>(a) + static_cast<double>(b);
        };
        if (s2.optg != 5) {
            io.write(nref, "(I8, 2I6, T41, A)") << mxc * myc << mxc << myc << "number of locations";
            for (int ix = 1; ix <= mxc; ++ix) {
                for (int iy = 1; iy <= myc; ++iy) {
                    if (exception_point(ix, iy)) {
                        io.write(nref, crform)
                            << sum(s2.excfld(8), s2.xoffs) << sum(s2.excfld(9), s2.yoffs);
                    } else {
                        io.write(nref, crform)
                            << sum(xcgrid(ix, iy), s2.xoffs) << sum(ycgrid(ix, iy), s2.yoffs);
                    }
                }
            }
        } else {
            io.write(nref, "(I8, T41, A)") << sg.nverts << "number of locations";
            for (int k = 1; k <= sg.nverts; ++k) {
                io.write(nref, crform)
                    << sum(sg.xcugrd(k), s2.xoffs) << sum(sg.ycugrd(k), s2.yoffs);
            }
        }
        io.write(nref, kF102) << "RFREQ" << "relative frequencies in Hz";
        io.write(nref, kF103) << s3.msc << "number of frequencies";
        for (int is = 1; is <= s3.msc; ++is) {
            io.write(nref, "(F10.4)") << spcsig(is) / s3.pi2;
        }
        io.write(nref, kF102) << "CDIR" << "spectral Cartesian directions in degr";
        io.write(nref, kF103) << s3.mdc << "number of directions";
        for (int id = 1; id <= s3.mdc; ++id) {
            io.write(nref, "(F10.4)") << spcdir(id, 1) * 180.F / s3.pi;
        }
        io.write(nref, "('QUANT', /, I6, T41, 'number of quantities in table')") << 1;
        io.write(nref, kF102) << "AcDens" << "action densities";
        io.write(nref, kF102) << "m2s/Hz/deg" << "unit";
        io.write(nref, kF102) << "0." << "exception value";
        if (s3.nstatm == 1) {
            io.write(nref, "(A18, T41, 'date and time')") << s1.chtime;
        }
        if (s2.optg != 5) {
            for (int ix = 1; ix <= mxc; ++ix) {
                for (int iy = 1; iy <= myc; ++iy) {
                    const int indx = kgrpnt(ix, iy);
                    if (indx == 1) {
                        io.write(nref, "(A6)") << "NODATA";
                    } else {
                        wrspec(m, io, nref, &ac2(1, 1, indx));
                    }
                }
            }
        } else {
            for (int k = 1; k <= sg.nverts; ++k) {
                wrspec(m, io, nref, &ac2(1, 1, k));
            }
        }
    }
    io.close(nref);
}

}  // namespace barracuda::swan
