// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swblok.hpp"

#include <cstddef>
#include <cstdlib>
#include <string>

#include "command/for.hpp"
#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "fortran/unported.hpp"
#include "grid/txpbla.hpp"
#include "mathlib/math.hpp"
#include "output/sblkpt.hpp"
#include "output/srawpt.hpp"
#include "output/substring.hpp"
#include "output/swrmat.hpp"

namespace barracuda::swan {

void swblok(model::Modules& m, fortran::Io& io, std::string_view rtype, int* oqi_,
            const double* /*oqr_*/, const int* ivtyp_, const float* fac_, std::string_view psname,
            int mxk, int myk, int irq, const int* voqr_, float* voq_) {
    // The next record of each request's MATLAB file.
    static fortran::Fixed<int, model::OutpData::max_outp_req> irec{};
    static bool matlab = false;
    static bool rawprt = false;
#ifdef BARRACUDA_NETCDF
    // Whether the request's file is NetCDF, by its name.
    static bool ncf = false;
#else
    constexpr bool ncf = false;
#endif
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBLOK");
    }
    const auto& c1 = m.swcomm1;
    const auto& c4 = m.ocpcomm4;
    auto& c2 = m.ocpcomm2;
    auto& od = m.outp_data;
    const fortran::Bounds assumed(1, fortran::kAssumedSize);
    const fortran::ArrayView<int, 1> oqi(oqi_, {4});
    const fortran::ArrayView<const int, 1> ivtyp(ivtyp_, {oqi(3)});
    const fortran::ArrayView<const float, 1> fac(fac_, {oqi(3)});
    const fortran::ArrayView<const int, 1> voqr(voqr_, {assumed});
    const fortran::ArrayView<float, 2> voq(voq_, {static_cast<fortran::Index>(mxk) * myk, assumed});
    // VOQ(1,jcol), whose address SWAN passes on even when the frame is empty.
    const auto column = [&](int jcol) {
        return voq_ + ((static_cast<std::ptrdiff_t>(jcol) - 1) * mxk * myk);
    };

    int nref = oqi(1);
    int ipd = 0;
    if (rtype == "BLKP") {
        ipd = 1;
        if (nref == c4.printf) {
            tabhed(m, io, "SWAN", c4.printf);
        }
    } else if (rtype == "BLKD") {
        ipd = 2;
    } else {
        ipd = 3;
    }
    if (c4.itest >= 90) {
        io.write(c4.prtest, "(' Test SWBLOK: RTYPE NREF NVAR ',A4,2(1X,I6))")
            << rtype << nref << oqi(3);
    }
    c2.filenm = od.outp_files(oqi(2));
    matlab = fortran::index(c2.filenm.view(), ".MAT") != 0 ||
             fortran::index(c2.filenm.view(), ".mat") != 0;
#ifdef BARRACUDA_NETCDF
    ncf = fortran::index(c2.filenm.view(), ".NC") != 0 ||
          fortran::index(c2.filenm.view(), ".nc") != 0;
#endif
    rawprt = fortran::index(c2.filenm.view(), ".RAW") != 0 ||
             fortran::index(c2.filenm.view(), ".raw") != 0;
    if (!ncf && nref == 0) {
        int iostat = -1;
        for_(m, io, nref, c2.filenm, "UF", iostat);
        if (stpnow(m, io)) {
            return;
        }
        oqi(1) = nref;
        od.outp_files(oqi(2)) = c2.filenm;
        if (matlab) {
            io.close(nref);
            io.open({.unit = nref,
                     .file = c2.filenm.view(),
                     .status = "REPLACE",
                     .form = "UNFORMATTED",
                     .access = "DIRECT",
                     .recl = 4});
            irec(irq) = 1;
        }
        if (rawprt && ipd == 1) {
            fortran::Fixed<fortran::Character<80>, 3> htxt;
            if (m.swcomm3.nstatm == 1) {
                fortran::write_internal(htxt(1).span(), "(a)") << " yyyymmdd hhmmss";
            } else {
                fortran::write_internal(htxt(1).span(), "(a)") << "";
            }
            if (m.swcomm4.kspher == 0) {
                fortran::write_internal(htxt(2).span(), "(a)") << "         x             y";
            } else {
                fortran::write_internal(htxt(2).span(), "(a)") << "       lat           lon";
            }
            fortran::write_internal(htxt(3).span(), "(a)")
                << "       name       nprt depth uabs  udir cabs  cdir";
            io.write(nref, "(A26)") << "SWAN PARTITIONED DATA FILE";
            io.write(nref, "(A16,A24,A50)")
                << htxt(1).trimmed() << htxt(2).trimmed() << htxt(3).trimmed();
            io.write(nref, "(A31,A20)") << "        hs     tp     lp       "
                                        << "theta     sp      wf";
        }
    }
#ifdef BARRACUDA_NETCDF
    else if (ncf) {
        // IF (NCOFFSET(IRQ).EQ.0): INQUIRE (FILE=FILENM, EXIST=EXIST), CALL
        // FOR (NREF, TRIM(FILENM)//'.dum', 'UF', IOSTAT) to take a unit, and
        // CALL swn_outnc_openblockfile
        fortran::unported("swn_outnc_openblockfile");
    }
#endif
    const int idla = oqi(4);
    const int nvar = oqi(3);
    if (c4.itest >= 90) {
        io.write(c4.prtest, "(' Test SWBLOK: NREF FILENM  ', I6, A40)") << nref << c2.filenm;
    }

    fortran::Character<20> ctim = c1.chtime;
    int if_ = 0;
    int il = 0;
    txpbla(ctim.view(), if_, il);
    assign(ctim.span(9, 9), "_");

    if (rawprt) {
        srawpt(m, io, nref, voqr_, voq_, mxk, myk);
    } else {
        // SWAN leaves FMAX undefined until a quantity of kind 1, 2 or 3 sets
        // it; zero stands in for that.
        float fmax = 0.F;
        for (int jvar = 1; jvar <= nvar; ++jvar) {
            const int ivtype = ivtyp(jvar);
            float dfac = fac(jvar);
            if (ipd == 1) {
                if (dfac <= 0.F) {
                    int ifac = 0;
                    if (c1.ovhexp(ivtype) < 0.5E10F) {
                        ifac = static_cast<int>(10.F + math::log10(c1.ovhexp(ivtype))) - 13;
                    } else {
                        if (c1.ovsvty(ivtype) == 1) {
                            fmax = 1.E-8F;
                            for (int ip = 1; ip <= mxk * myk; ++ip) {
                                const float ftip = std::abs(voq(ip, voqr(ivtype)));
                                // swanout2.f:260: maxss, FMAX the source.
                                fmax = fortran::maxss(ftip, fmax);
                            }
                        } else if (c1.ovsvty(ivtype) == 2) {
                            fmax = 1000.F;
                        } else if (c1.ovsvty(ivtype) == 3) {
                            fmax = 1.E-8F;
                            for (int ip = 1; ip <= mxk * myk; ++ip) {
                                const float ftip1 = std::abs(voq(ip, voqr(ivtype)));
                                const float ftip2 = std::abs(voq(ip, voqr(ivtype) + 1));
                                // swanout2.f:269: maxss with FTIP1 the destination
                                // and FTIP2 the source, then maxss, FMAX the source.
                                fmax = fortran::maxss(fortran::maxss(ftip1, ftip2), fmax);
                            }
                        }
                        ifac = static_cast<int>(10.F + math::log10(fmax)) - 13;
                    }
                    dfac = fortran::powi(10.F, ifac);
                }
            } else {
                if (dfac <= 0.F) {
                    dfac = 1.F;
                }
            }
            if (c4.itest >= 80) {
                io.write(c4.prtest,
                         "(' Test SWBLOK: jvar, ivtype, dfac, coscq, sincq', 2I10,3E12.5)")
                    << jvar << ivtype << dfac << c1.coscq << c1.sincq;
            }
            const std::string snam(c1.ovsnam(ivtype).trimmed());
            if (c1.ovsvty(ivtype) < 3) {
                if (matlab) {
                    fortran::Character<30> namvar;
                    if (il == 1 || ivtype < 3 || ivtype == 52) {
                        namvar = c1.ovsnam(ivtype);
                    } else {
                        namvar = snam + "_" + ctim.str();
                    }
                    swrmat(m, io, myk, mxk, namvar.view(), column(voqr(ivtype)), nref, irec(irq),
                           idla, c1.ovexcv(ivtype));
                } else {
                    sblkpt(m, io, ipd, nref, dfac, psname, c1.ovunit(ivtype).view(), mxk, myk, idla,
                           c1.ovlnam(ivtype).view(), column(voqr(ivtype)));
                }
            } else {
                if (matlab) {
                    fortran::Character<30> namvar;
                    if (il == 1) {
                        namvar = snam + "_x";
                    } else {
                        namvar = snam + "_x_" + ctim.str();
                    }
                    swrmat(m, io, myk, mxk, namvar.view(), column(voqr(ivtype)), nref, irec(irq),
                           idla, c1.ovexcv(ivtype));
                    if (il == 1) {
                        namvar = snam + "_y";
                    } else {
                        namvar = snam + "_y_" + ctim.str();
                    }
                    swrmat(m, io, myk, mxk, namvar.view(), column(voqr(ivtype) + 1), nref,
                           irec(irq), idla, c1.ovexcv(ivtype));
                } else {
                    sblkpt(m, io, ipd, nref, dfac, psname, c1.ovunit(ivtype).view(), mxk, myk, idla,
                           c1.ovlnam(ivtype).str() + "X-comp", column(voqr(ivtype)));
                    sblkpt(m, io, ipd, nref, dfac, psname, c1.ovunit(ivtype).view(), mxk, myk, idla,
                           c1.ovlnam(ivtype).str() + "Y-comp", column(voqr(ivtype) + 1));
                }
            }
        }
    }
    if (ipd == 1 && nref == c4.printf) {
        io.write(c4.printf, "(///)");
    }
}

}  // namespace barracuda::swan
