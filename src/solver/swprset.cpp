// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "solver/swprset.hpp"

#include <string_view>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// FORMAT 8511, 9418 and 6136, which SWPRSET writes from several branches.
constexpr std::string_view kScheme = "(' Scheme for geographic propagation is ',A6)";
constexpr std::string_view kWidth = "(' Directional integration width:',E12.4)";
constexpr std::string_view kBattjes = "(' W-cap Battjes/Janssen: BJSTP  ',E12.4,' BJALF ',E12.4)";
constexpr std::string_view kKomen = " W-cap Komen (`84)    : ";

}  // namespace

void swprset(model::Modules& m, fortran::Io& io, const float* spcsig_, const float* spcdir_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWPRSET");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& iem = m.swaniem;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {c3.msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {c3.mdc, 6});

    io.write(printf,
             "(/,'----------------------------------------------------------------',/,"
             "'                  COMPUTATIONAL PART OF ',A,/,"
             "'----------------------------------------------------------------',/)")
        << "SWAN";

    if (c3.oned) {
        io.write(printf, "*") << "One-dimensional mode of SWAN is activated";
    }

    if (c2.optg != 5) {
        io.write(printf, "(' Gridresolution       : MXC    ',I12,' MYC   ',I12)")
            << c3.mxc << c3.myc;
        io.write(printf, "('                      : MCGRD  ',I12)") << c3.mcgrd;
        io.write(printf, "('                      : MSC    ',I12,' MDC   ',I12)")
            << c3.msc << c3.mdc;
    } else {
        io.write(printf, "(' Gridresolution       : MSC    ',I12,' MDC   ',I12)")
            << c3.msc << c3.mdc;
    }
    io.write(printf, "('                      : MTC    ',I12)") << c3.mtc;
    io.write(printf, "('                      : NSTATC ',I12,' ITERMX',I12)")
        << c3.nstatc << c3.itermx;
    io.write(printf, "(' Propagation flags    : ITFRE  ',I12,' IREFR ',I12)")
        << c3.itfre << c3.irefr;
    io.write(printf, "(' Source term flags    : IBOT   ',I12,' ISURF ',I12)")
        << c3.ibot << c3.isurf;
    io.write(printf, "('                      : IWCAP  ',I12,' IWIND ',I12)")
        << c3.iwcap << c3.iwind;
    io.write(printf, "('                      : ITRIAD ',I12,' IQUAD ',I12)")
        << c3.itriad << c3.iquad;
    io.write(printf, "('                      : IBRAG  ',I12,' IQCM  ',I12)")
        << c3.ibrag << c3.iqcm;
    io.write(printf, "('                      : IVEG   ',I12,' ITURBV',I12)")
        << c3.iveg << c3.iturbv;
    io.write(printf, "('                      : IMUD   ',I12,' IICE  ',I12)") << c3.imud << c3.iice;
    if (c2.optg != 5) {
        io.write(printf, "(' Spatial step         : DX     ',E12.4,' DY    ',E12.4)")
            << c3.dx << c3.dy;
    }
    const float ddir = c3.ddir / c3.degrad;
    if (c3.lsrfb && iem.ntf > 0 && !iem.sflog) {
        io.write(printf, "(' Spectral bin         : df     ',E12.4,' DDIR  ',E12.4)")
            << iem.dfiem << ddir;
    } else {
        const float frinc =
            math::exp(math::log(c3.shig / c3.slow) / static_cast<float>(c3.msc - 1)) - 1.F;
        io.write(printf, "(' Spectral bin         : df/f   ',E12.4,' DDIR  ',E12.4)")
            << frinc << ddir;
    }
    io.write(printf, "(' Physical constants   : GRAV   ',E12.4,' RHO   ',E12.4)")
        << c3.grav << c3.rho;
    io.write(printf, "(' Wind input           : WSPEED ',E12.4,' DIR   ',E12.4)")
        << c3.u10 << c3.wdic / c3.degrad;
    io.write(printf, "(A,F5.2)") << "                      : ICEWIND " << c3.icewind;
    io.write(printf, "(' Tail parameters      : E(f)   ',E12.4,' E(k)  ',E12.4)")
        << c3.pwtail(1) << c3.pwtail(2);
    io.write(printf, "('                      : A(f)   ',E12.4,' A(k)  ',E12.4)")
        << c3.pwtail(3) << c3.pwtail(4);
    io.write(printf, "(' Accuracy parameters  : DREL   ',E12.4,' NPNTS ',E12.4)")
        << c3.pnums(1) << c3.pnums(4);
    if (c3.pnums(21) == 0.F) {
        io.write(printf, "('                      : DHOVAL ',E12.4,' DTOVAL',E12.4)")
            << c3.pnums(15) << c3.pnums(16);
    } else if (c3.pnums(21) == 1.F) {
        io.write(printf, "('                      : DHABS  ',E12.4,' CURVAT',E12.4)")
            << c3.pnums(2) << c3.pnums(15);
    }
    io.write(printf, "('                      : GRWMX  ',E12.4)") << c3.pnums(20);
    io.write(printf, "(' Drying/flooding      : LEVEL  ',E12.4,' DEPMIN',E12.4)")
        << c3.wlev << c3.depmin;
    io.write(printf, "(' The ',A9,' convention for wind and wave directions is used')")
        << (c3.bnaut ? "nautical " : "Cartesian");
    // ICMX, the stencil size, is set and printed only on structured grids.
    int icmx = 0;
    const int propsc = m.swcomm4.propsc;
    if (c2.optg == 5) {
        io.write(printf, kScheme) << "BSBT  ";
    } else if (propsc == 3) {
        io.write(printf, kScheme) << "S&L   ";
        icmx = 13;
    } else if (propsc == 2) {
        io.write(printf, kScheme) << "SORDUP";
        icmx = 7;
    } else {
        io.write(printf, kScheme) << "BSBT  ";
        icmx = 5;
    }
    if (c2.optg != 5) {
        io.write(printf, "(' Scheme geogr. space  : PROPSC ',I12,' ICMAX ',I12)") << propsc << icmx;
    }
    io.write(printf, "(' Scheme spectral space: CSS    ',E12.4,' CDD   ',E12.4)")
        << c3.pnums(7) << c3.pnums(6);

    if ((c2.dyndep || c3.icur == 1) && static_cast<int>(c3.pnums(8)) == 1) {
        io.write(printf, "*") << "Solver is SIP";
        io.write(printf, "('                      : EPS2   ',E12.4,' OUTPUT',I12)")
            << c3.pnums(12) << static_cast<int>(c3.pnums(13));
        io.write(printf, "('                      : NITER  ',I12)")
            << static_cast<int>(c3.pnums(14));
    }

    io.write(printf, "(' Current is ',A3)") << (c3.icur > 0 ? "on" : "off");

    if (c3.iquad > 0) {
        io.write(printf, "(' Quadruplets          : IQUAD  ',I12)") << c3.iquad;
        if (c3.iquad <= 3 || c3.iquad == 8) {
            io.write(printf, "('                      : LAMBDA ',E12.4,' CNL4  ',E12.4)")
                << c3.pquad(1) << c3.pquad(2);
            io.write(printf, "('                      : CSH1   ',E12.4,' CSH2  ',E12.4)")
                << c3.pquad(3) << c3.pquad(4);
            io.write(printf, "('                      : CSH3   ',E12.4)") << c3.pquad(5);
        }
        io.write(printf, "(' Maximum Ursell nr for Snl4 :  ',E12.4)") << c3.ptriad(3);
    } else if (c3.igen < 4) {
        io.write(printf, "*") << "Quadruplets is off";
    }
    if (c3.itriad > 0) {
        io.write(printf, "(' Triads               : ITRIAD ',I12,' TRFAC ',E12.4)")
            << c3.itriad << c3.ptriad(1);
        const bool lta = c3.itriad == 1 || c3.itriad == 11;
        if (c3.ibiph == 1) {
            if (lta) {
                io.write(printf, "('                      : CUTFR  ',E12.4,' URCRI ',E12.4)")
                    << c3.ptriad(2) << c3.ptriad(4);
            } else if (c3.itriad == 3) {
                io.write(printf, "('                      : URCRI  ',E12.4)") << c3.ptriad(4);
            } else if (c3.itriad == 5) {
                io.write(printf, "('                      : POWER  ',E12.4,' URCRI ',E12.4)")
                    << c3.ptriad(2) << c3.ptriad(4);
            }
        } else if (c3.ibiph == 3) {
            if (lta) {
                io.write(printf, "('                      : CUTFR  ',E12.4,' LPAR  ',E12.4)")
                    << c3.ptriad(2) << c3.ptriad(9);
            } else if (c3.itriad == 3) {
                io.write(printf, "('                      : LPAR   ',E12.4)") << c3.ptriad(9);
            } else if (c3.itriad == 5) {
                io.write(printf, "('                      : POWER  ',E12.4,' LPAR  ',E12.4)")
                    << c3.ptriad(2) << c3.ptriad(9);
            }
        } else {
            if (lta) {
                io.write(printf, "('                      : CUTFR  ',E12.4)") << c3.ptriad(2);
            } else if (c3.itriad == 5) {
                io.write(printf, "('                      : POWER  ',E12.4)") << c3.ptriad(2);
            }
        }
        io.write(printf, "(' Minimum Ursell nr for Snl3 :  ',E12.4)") << c3.ptriad(5);
        if (c3.itriad == 1) {
            io.write(printf, "*") << "extended LTA is employed";
        } else if (c3.itriad == 2) {
            io.write(printf, "*") << "SPB (Becq-Girard et al, 1999) is employed";
        } else if (c3.itriad == 3) {
            io.write(printf, "*") << "FTIM is employed with parametrized biphase";
        } else if (c3.itriad == 5) {
            io.write(printf, "*") << "DCTA (Booij et al, 2009) is employed";
        } else if (c3.itriad == 11) {
            io.write(printf, "*") << "LTA (Eldeberky, 1996) is employed";
        }
        if (c3.itriad != 5) {
            // .NOT.PTRIAD(8).NE.-1.
            if (c3.ptriad(8) == -1.F) {
                if (c3.fulcir) {
                    io.write(printf, kWidth) << 360.F;
                } else {
                    io.write(printf, kWidth) << (spcdir(c3.mdc, 1) - spcdir(1, 1)) / c3.degrad;
                }
            } else if (c3.ptriad(8) != 0.F) {
                io.write(printf, kWidth) << c3.ptriad(8);
            } else {
                io.write(printf, "*") << "Original collinear approximation is used";
            }
        } else if (!m.m_snl3.tcoll) {
            io.write(printf, "*") << "Noncollinear effects are included";
        }
    } else {
        io.write(printf, "*") << "Triads is off";
    }
    if (c3.itriad != 2) {
        if (c3.ibiph == 1) {
            io.write(printf, "*") << "Biphase based on Eldeberky (1996)";
        } else if (c3.ibiph == 2) {
            io.write(printf, "*") << "Biphase based on Saprykina et al. (2017)";
        } else if (c3.ibiph == 3) {
            io.write(printf, "*") << "Biphase based on De Wit (2022)";
        }
    }
    if (c3.itriad != 5) {
        if (c3.ptriad(10) == 1.F) {
            io.write(printf, "(' Transfer function based on Freilich and Guza (1984)')");
        } else if (c3.ptriad(10) == 2.F) {
            io.write(printf, "(' Transfer function based on Madsen and Sorensen (1993)')");
        } else if (c3.ptriad(10) == 3.F) {
            io.write(printf, "(' Transfer function based on Bredmose et al (2005)')");
        } else if (c3.ptriad(10) == 4.F) {
            io.write(printf, "(' Transfer function based on Akrish et al (2024)')");
        }
    }
    if (c3.ibrag > 0) {
        io.write(printf, "(' Bragg scattering     : IBRAG  ',I12,' CUTOFF',E12.4)")
            << c3.ibrag << c3.pbrag(2);
    } else {
        io.write(printf, "*") << "Bragg scattering is off";
    }
    if (c3.iqcm > 0) {
        if (c3.iqcm == 1) {
            io.write(printf, "*") << "QC scattering due to medium variations";
        } else if (c3.iqcm == 2) {
            io.write(printf, "*") << "Wave-current interaction";
        }
        // swancom1.f:4168: minss, PSCAT(2) the source.
        const float qmax = fortran::minss(c3.pscat(1), c3.pscat(2));
        io.write(printf, "(' QC source term       : QMAX   ',E12.4)") << qmax;
    } else {
        io.write(printf, "*") << "QC scattering is off";
    }
    if (c3.lsrfb) {
        if (iem.ntf < 0) {
            io.write(printf, "(' Surfbeat (bound)     : DF     ',E12.4)") << iem.dfiem;
        } else {
            io.write(printf, "(' Surfbeat (reflected) : DF     ',E12.4,' NTF   ',I12)")
                << iem.dfiem << iem.ntf;
        }
    } else {
        io.write(printf, "*") << "Surfbeat (IEM) is off";
    }
    if (c3.ibot == 2) {
        io.write(printf, "(' Collins (`72)        : CFW    ',E12.4,' CFC   ',E12.4)")
            << c3.pbot(2) << c3.pbot(1);
    } else if (c3.ibot == 3) {
        io.write(printf, "(' Madsen et al. (`84)  : MF     ',E12.4,' KN    ',E12.4)")
            << c3.pbot(4) << c3.pbot(5);
    } else if (c3.ibot == 1) {
        io.write(printf, "(' JONSWAP (`73)        : GAMMA  ',E12.4)") << c3.pbot(3);
    } else if (c3.ibot == 4) {
        io.write(printf, "(' JONSWAP (`73)        : GAMMA1 ',E12.4,' GAMMA2',E12.4)")
            << c3.pbot(6) << c3.pbot(7);
        io.write(printf, "('                      : DSPR1  ',E12.4,' DSPR2 ',E12.4)")
            << c3.pbot(8) << c3.pbot(9);
    } else if (c3.ibot == 5) {
        io.write(printf, "(' RIPPLES (`07)        : CF     ',E12.4)") << c3.pbot(6);
    } else {
        io.write(printf, "*") << "Bottom friction is off";
    }

    if (c3.iveg == 1) {
        io.write(printf, "(' Vegetation due to Dalrymple (1984)')");
    } else if (c3.iveg == 2) {
        io.write(printf, "(' Vegetation due to Jacobsen et al. (2019)')");
    } else {
        io.write(printf, "*") << "Vegetation is off";
    }

    if (c3.iturbv == 1) {
        io.write(printf, "(' Turbulent viscosity  : CTB    ',E12.4,' TBCUR ',E12.4)")
            << c3.pturbv(1) << c3.pturbv(2);
    } else {
        io.write(printf, "*") << "Turbulence is off";
    }

    if (c3.imud == 1) {
        io.write(printf, "(' Mud Ng (2000)        : RHOM   ',E12.4,' KINVIS',E12.4)")
            << c3.pmud(2) << c3.pmud(3);
    } else {
        io.write(printf, "*") << "Fluid mud is off";
    }

    if (c3.iice == 1) {
        io.write(printf, "(A)") << "Sea ice: CTGA with CICE";
    } else if (c3.iice == 2) {
        io.write(printf, "(A)") << "Sea ice: CTGA with CICE ADCICE";
    } else if (c3.iice == 3) {
        io.write(printf, "(A)") << "Sea ice: R19 with parameters:";
        // C0 is PSICE(2) etc.
        for (int ii = 2; ii <= 8; ++ii) {
            io.write(printf, "(A,I1,A,E12.4)") << "     C" << ii - 2 << " :: " << c3.psice(ii);
        }
    } else if (c3.iice == 4) {
        io.write(printf, "(A)") << "Sea ice: D15 with parameter:";
        io.write(printf, "(A,E12.4)") << " Chf=    " << c3.psice(1);
    } else if (c3.iice == 5) {
        io.write(printf, "(A)") << "Sea ice: M18 with parameter:";
        io.write(printf, "(A,E12.4)") << " Chf=    " << c3.psice(1);
    } else if (c3.iice == 6) {
        io.write(printf, "(A)") << "Sea ice: R21B with parameters:";
        io.write(printf, "(A,E12.4)") << " Chf=    " << c3.psice(1);
        io.write(printf, "(A,E12.4)") << " npf=    " << c3.psice(2);
    } else {
        io.write(printf, "*") << "Dissipation by sea ice is off";
    }

    if (c3.iwcap == 1) {
        io.write(printf, "(2A,E12.4)") << kKomen << "EMPCOF (CDS2): " << c3.pwcap(1);
        io.write(printf, "(2A,E12.4)") << kKomen << "APM (STPM)   : " << c3.pwcap(2);
        io.write(printf, "(2A,E12.4)") << kKomen << "POWST        : " << c3.pwcap(9);
        io.write(printf, "(2A,E12.4)") << kKomen << "DELTA        : " << c3.pwcap(10);
        io.write(printf, "(2A,E12.4)") << kKomen << "POWK         : " << c3.pwcap(11);
    } else if (c3.iwcap == 2) {
        io.write(printf, "(' W-cap Janssen (`90)  : CFJANS ',E12.4,' DELTA ',E12.4)")
            << c3.pwcap(3) << c3.pwcap(4);
    } else if (c3.iwcap == 3) {
        io.write(printf, "(' W-cap Longuet-Higgins: CFLHIG ',E12.4)") << c3.pwcap(5);
    } else if (c3.iwcap == 4) {
        io.write(printf, kBattjes) << c3.pwcap(6) << c3.pwcap(7);
    } else if (c3.iwcap == 5) {
        io.write(printf, kBattjes) << c3.pwcap(6) << c3.pwcap(7);
        io.write(printf, "('                      : KCONV  ',E12.4)") << c3.pwcap(8);
    } else if (c3.iwcap == 7) {
        io.write(printf, "(' W-cap Alves-Banner   : CDS2   ',E12.4,' BR    ',E12.4)")
            << c3.pwcap(1) << c3.pwcap(12);
        if (c3.iwccur == 1) {
            io.write(printf, "(' current-induced W-cap: CDS3   ',E12.4)") << c3.pwcap(14);
        }
    } else if (c3.iwcap == 8) {
        io.write(printf, "(' W-cap Babanin        : A1     ',E12.4,' A2    ',E12.4)")
            << c3.a1sds << c3.a2sds;
        io.write(printf, "('                      : P1     ',E12.4,' P2    ',E12.4)")
            << c3.p1sds << c3.p2sds;
        io.write(printf, "('                      : CDSV   ',E12.4)") << c3.cdsv;
        io.write(printf, "(' Babanin Sds:  concave up behavior   : ',L3)") << c3.upwards;
        io.write(printf, "(' DBYB Sin: tau calculated from vector: ',L3)") << c3.vector_tau;
        io.write(printf, "(' DBYB Sin: true U10 used             : ',L3)") << c3.true_u10;
        io.write(printf, "(' DBYB Sin: U10PROXY = ',F6.1,' * Ustar')") << c3.wndscl;
        io.write(printf, "(' DBYB Sin: factor on Cdrag to counter wind bias:',F6.3)") << c3.cdfac;
    } else if (c3.igen < 4) {
        io.write(printf, "*") << "Whitecapping is off";
    }

    if (c3.iwind > 0) {
        if (c3.idrag == 1) {
            io.write(printf, "*") << "Wind drag is Wu";
        } else if (c3.idrag == 2) {
            io.write(printf, "*") << "Wind drag is fit";
        } else if (c3.idrag == 3) {
            io.write(printf, "*") << "Wind drag is swell";
        } else if (c3.idrag == 4) {
            io.write(printf, "*") << "Wind drag is Hwang";
        } else if (c3.idrag == 5) {
            io.write(printf, "*") << "Wind drag is Fan";
        } else if (c3.idrag == 6) {
            io.write(printf, "*") << "Wind drag is ECMWF";
        }
    }

    if (c3.iwind == 3) {
        io.write(printf, "*") << "Snyder/Komen wind input";
    } else if (c3.iwind == 4) {
        io.write(printf, "*") << "Janssen wind input";
    } else if (c3.iwind == 5) {
        io.write(printf, "*") << "Yan/Westhuysen wind input";
    } else if (c3.iwind == 8) {
        io.write(printf, "*") << "DBYB/Tsagareli/Rogers wind input";
    }

    if (c3.isurf == 1) {
        io.write(printf, "(' Battjes&Janssen (`78): ALPHA  ',E12.4,' GAMMA ',E12.4)")
            << c3.psurf(1) << c3.psurf(2);
    } else if (c3.isurf == 2) {
        io.write(printf, "(' Nelson (`94)         : ALPHA  ',E12.4,' GAMmin',E12.4)")
            << c3.psurf(1) << c3.psurf(4);
        io.write(printf, "('                        GAMmax ',E12.4)") << c3.psurf(5);
    } else if (c3.isurf == 3) {
        io.write(printf, "(' Ruessink et al (2003): ALPHA  ',E12.4,' A     ',E12.4)")
            << c3.psurf(1) << c3.psurf(4);
        io.write(printf, "('                        B      ',E12.4)") << c3.psurf(5);
    } else if (c3.isurf == 4) {
        io.write(printf, "(' Thornton&Guza (`83)  : ALPHA  ',E12.4,' GAMMA ',E12.4)")
            << c3.psurf(1) << c3.psurf(4);
        io.write(printf, "('                        N      ',E12.4)") << c3.psurf(5);
    } else if (c3.isurf == 6) {
        io.write(printf, "(' beta-kd (2013)       : ALPHA  ',E12.4,' GAMMA0',E12.4)")
            << c3.psurf(1) << c3.psurf(4);
        io.write(printf, "('                        A1     ',E12.4,' A2    ',E12.4)")
            << c3.psurf(5) << c3.psurf(6);
        io.write(printf, "('                        A3     ',E12.4)") << c3.psurf(7);
    } else if (c3.isurf == 7) {
        io.write(printf, "(' Surf asymmetry       : ALPHA  ',E12.4,' GAMMA0',E12.4)")
            << c3.psurf(1) << c3.psurf(4);
        io.write(printf, "('                        A      ',E12.4)") << c3.psurf(5);
    } else {
        io.write(printf, "*") << "Surf breaking is off";
    }

    if (c3.lsetup > 0) {
        io.write(printf, "(' Set-up               : SUPCOR ',E12.4)") << c3.psetup(2);
    } else if (c3.igen < 4) {
        io.write(printf, "*") << "Set-up is off";
    }

    if (c3.idiffr == 1) {
        io.write(printf, "(' Diffraction          : SMPAR  ',E12.4,' SMNUM ',I12)")
            << c3.pdiffr(1) << fortran::nint(c3.pdiffr(2));
    } else if (c3.igen < 4) {
        io.write(printf, "*") << "Diffraction is off";
    }

    if (c3.igen < 4) {
        io.write(printf, "(' Janssen (`89,`90)    : ALPHA  ',E12.4,' KAPPA ',E12.4)")
            << c3.pwind(14) << c3.pwind(15);
        io.write(printf, "(' Janssen (`89,`90)    : RHOA   ',E12.4,' RHOW  ',E12.4)")
            << c3.pwind(16) << c3.pwind(17);
        io.write(printf, "*");
        io.write(printf, "(' 1st and 2nd gen. wind: CF10   ',E12.4,' CF20  ',E12.4)")
            << c3.pwind(1) << c3.pwind(2);
        io.write(printf, "('                      : CF30   ',E12.4,' CF40  ',E12.4)")
            << c3.pwind(3) << c3.pwind(4);
        io.write(printf, "('                      : CF50   ',E12.4,' CF60  ',E12.4)")
            << c3.pwind(5) << c3.pwind(6);
        io.write(printf, "('                      : CF70   ',E12.4,' CF80  ',E12.4)")
            << c3.pwind(7) << c3.pwind(8);
        io.write(printf, "('                      : RHOAW  ',E12.4,' EDMLPM',E12.4)")
            << c3.pwind(9) << c3.pwind(10);
        io.write(printf, "('                      : CDRAG  ',E12.4,' UMIN  ',E12.4)")
            << c3.pwind(11) << c3.pwind(12);
        io.write(printf, "('                      : LIM_PM ',E12.4)") << c3.pwind(13);
    }

    io.write(printf, "*");
    if (m.ocpcomm4.itest > 2) {
        for (int is = 1; is <= c3.msc; ++is) {
            io.write(printf, "*") << " IS and SPCSIG(IS)    :" << is << spcsig(is);
        }
        io.write(printf, "*");
    }
}

}  // namespace barracuda::swan
