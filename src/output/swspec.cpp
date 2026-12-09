// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swspec.hpp"

#include <cstdlib>
#include <string_view>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/unported.hpp"
#include "output/swcmsp.hpp"
#include "output/wrspec.hpp"

namespace barracuda::swan {

void swspec(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const double* /*oqr_*/, int mip, const int* voqr_, const float* voq_, const float* ac2_,
            float* acloc_, const float* spcsig_, const float* spcdir_, const float* dep2_,
            const int* kgrpnt_, const bool* cross_, const int* ionod_) {
    static fortran::Character<8> crform = "(2F14.4)";
    constexpr int iverf = 1;
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWSPEC");
    }
    const auto& c1 = m.swcomm1;
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    auto& od = m.outp_data;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<int, 1> oqi(oqi_, {4});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<const float, 2> voq(voq_, {mip, assumed});
    const fortran::ArrayView<const float, 1> acloc(acloc_, {assumed});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
    const fortran::ArrayView<const bool, 2> cross(cross_, {4, mip});
    const fortran::ArrayView<const int, 1> ionod(ionod_, {assumed});
    constexpr std::string_view fmt102 = "(A, T41, A)";
    constexpr std::string_view fmt103 = "(I6, T41, A)";
    constexpr std::string_view fmt104 = "(E14.4, T41, A)";
    constexpr std::string_view fmt132 = "('QUANT', /, I6, T41, 'number of quantities in table')";

#ifdef BARRACUDA_NETCDF
    m.ocpcomm2.filenm = od.outp_files(oqi(2));
    if (fortran::index(m.ocpcomm2.filenm.view(), ".NC") != 0 ||
        fortran::index(m.ocpcomm2.filenm.view(), ".nc") != 0) {
        // CALL swn_outnc_spec (RTYPE, OQI, OQR, MIP, VOQR, VOQ, AC2, SPCSIG,
        // SPCDIR, DEP2, KGRPNT, CROSS, IONOD), and RETURN
        fortran::unported("swn_outnc_spec");
    }
#endif
    int nref = oqi(1);
    float ofac = 0.F;
    if (c1.inrhog == 1) {
        ofac = c3.rho * c3.grav;
    } else {
        ofac = 1.F;
    }
    int ierr = 0;
    if (nref == 0) {
        ierr = -1;
        m.ocpcomm2.filenm = od.outp_files(oqi(2));
        int iostat = -1;
        for_(m, io, nref, m.ocpcomm2.filenm, "UF", iostat);
        if (stpnow(m, io)) {
            return;
        }
        oqi(1) = nref;
        od.outp_files(oqi(2)) = m.ocpcomm2.filenm;
        io.write(nref, "('SWAN', I4, T41, 'Swan standard spectral file, version')") << iverf;
        io.write(nref, "('$   Data produced by SWAN version ', A)") << m.ocpcomm2.vertxt;
        io.write(nref, "('$   Project: ', A, ';  run number: ', A)")
            << m.ocpcomm2.projid << m.ocpcomm2.projnr;
        if (c3.nstatm == 1) {
            io.write(nref, fmt102) << "TIME" << "time-dependent data";
            io.write(nref, fmt103) << m.ocpcomm4.itmopt << "time coding option";
        }
        if (m.swcomm4.kspher == 0) {
            io.write(nref, fmt102) << "LOCATIONS" << "locations in x-y-space";
            crform = "(2F14.4)";
        } else {
            io.write(nref, fmt102) << "LONLAT" << "locations in spherical coordinates";
            crform = "(2F12.6)";
        }
        if (!par.parll || !od.lcompgrd) {
            io.write(nref, fmt103) << mip << "number of locations";
            for (int ip = 1; ip <= mip; ++ip) {
                io.write(nref, crform.view()) << static_cast<double>(voq(ip, voqr(1)))
                                              << static_cast<double>(voq(ip, voqr(2)));
            }
        }
        if (rtype[2] == 'R' || rtype[2] == 'L') {
            io.write(nref, fmt102) << "RFREQ" << "relative frequencies in Hz";
        } else {
            io.write(nref, fmt102) << "AFREQ" << "absolute frequencies in Hz";
        }
        io.write(nref, fmt103) << msc << "number of frequencies";
        for (int is = 1; is <= msc; ++is) {
            io.write(nref, "(F10.4)") << spcsig(is) / c3.pi2;
        }
        if (rtype[3] == 'C') {
            if (c3.bnaut) {
                io.write(nref, fmt102) << "NDIR" << "spectral nautical directions in degr";
            } else {
                io.write(nref, fmt102) << "CDIR" << "spectral Cartesian directions in degr";
            }
            io.write(nref, fmt103) << mdc << "number of directions";
            for (int id = 1; id <= mdc; ++id) {
                if (c3.bnaut) {
                    io.write(nref, "(F10.4)")
                        << (180.F + c3.dnorth) - ((spcdir(id, 1) * 180.F) / c3.pi);
                } else {
                    io.write(nref, "(F10.4)") << (spcdir(id, 1) * 180.F) / c3.pi;
                }
            }
            io.write(nref, fmt132) << 1;
            if (c1.inrhog == 1) {
                io.write(nref, fmt102) << "EnDens" << "energy densities in J/m2/Hz/degr";
                io.write(nref, fmt102) << "J/m2/Hz/degr" << "unit";
                io.write(nref, fmt104) << c1.ovexcv(22) << "exception value";
            } else {
                io.write(nref, fmt102) << "VaDens" << "variance densities in m2/Hz/degr";
                io.write(nref, fmt102) << "m2/Hz/degr" << "unit";
                io.write(nref, fmt104) << c1.ovexcv(22) << "exception value";
            }
        } else {
            io.write(nref, fmt132) << 3;
            if (c1.inrhog == 1) {
                io.write(nref, fmt102) << "EnDens" << "energy densities in J/m2/Hz";
                io.write(nref, fmt102) << "J/m2/Hz" << "unit";
                io.write(nref, fmt104) << c1.ovexcv(22) << "exception value";
            } else {
                io.write(nref, fmt102) << "VaDens" << "variance densities in m2/Hz";
                io.write(nref, fmt102) << "m2/Hz" << "unit";
                io.write(nref, fmt104) << c1.ovexcv(22) << "exception value";
            }
            if (c3.bnaut) {
                io.write(nref, fmt102) << "NDIR" << "average nautical direction in degr";
            } else {
                io.write(nref, fmt102) << "CDIR" << "average Cartesian direction in degr";
            }
            io.write(nref, fmt102) << c1.ovunit(13) << "unit";
            io.write(nref, fmt104) << c1.ovexcv(13) << "exception value";
            io.write(nref, fmt102) << "DSPRDEGR" << c1.ovlnam(16);
            io.write(nref, fmt102) << c1.ovunit(16) << "unit";
            io.write(nref, fmt104) << c1.ovexcv(16) << "exception value";
        }
    }
    if (c3.nstatm == 1) {
        io.write(nref, "(A18, T41, 'date and time')") << c1.chtime;
    }
    int otype = 0;
    if (rtype[3] == 'C') {
        if (rtype == "SPEC") {
            otype = -2;
        } else {
            otype = 2;
        }
    } else {
        if (rtype == "SPE1") {
            otype = -1;
        } else {
            otype = 1;
        }
    }
    // With OPTG = 5, SWAN leaves XC and YC undefined at a first point whose
    // coordinates are exception values, and at later ones as the point
    // before left them; here they start as 0.
    float xc = 0.F;
    float yc = 0.F;
    for (int ip = 1; ip <= mip; ++ip) {
        if (m.swcomm2.optg != 5) {
            xc = voq(ip, voqr(24));
            yc = voq(ip, voqr(25));
        } else {
            if (!eqreal(m, io, voq(ip, 1), c1.ovexcv(1))) {
                xc = voq(ip, 1) - m.swcomm2.xoffs;
            }
            if (!eqreal(m, io, voq(ip, 2), c1.ovexcv(2))) {
                yc = voq(ip, 2) - m.swcomm2.yoffs;
            }
        }
        const float dep = voq(ip, voqr(4));
        if (dep <= 0.F || eqreal(m, io, dep, c1.ovexcv(4))) {
            if (!par.parll || ionod(ip) == par.inode) {
                io.write(nref, "(A6)") << "NODATA";
            }
            continue;
        }
        if (par.parll && ionod(ip) != par.inode) {
            continue;
        }
        float ux = 0.F;
        float uy = 0.F;
        if (c3.icur > 0) {
            ux = voq(ip, voqr(5));
            uy = voq(ip, voqr(5) + 1);
        } else {
            ux = 0.F;
            uy = 0.F;
        }
        swcmsp(m, io, otype, xc, yc, ac2_, acloc_, spcsig_, dep, dep2_, ux, uy, &spcdir(1, 2),
               &spcdir(1, 3), ofac, kgrpnt_, &cross(1, ip), ierr);
        if (ierr > 0) {
            io.write(nref, "(A6)") << "NODATA";
        } else {
            if (std::abs(otype) == 2) {
                wrspec(m, io, nref, acloc_);
            } else {
                if (m.swcomm2.optg != 5 || !par.parll || !od.lcompgrd) {
                    io.write(nref, "('LOCATION', I6)") << ip;
                } else {
                    io.write(nref, "('LOCATION', I6)") << m.swangriddata.ivertg(ip);
                }
                for (int ifr = 1; ifr <= msc; ++ifr) {
                    auto line = io.write(nref, "(E12.4, 2F7.1)");
                    for (int jj = 0; jj <= 2; ++jj) {
                        line << acloc(ifr + (jj * msc));
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
