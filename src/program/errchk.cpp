// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn, SUBROUTINE ERRCHK.

#include "program/errchk.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "command/ocpmix.hpp"
#include "fortran/character.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {
namespace {

// INT(A) of a REAL, which gfortran emits as cvttss2si: INT_MIN for NaN and
// for values outside int's range.
int int_of(float a) {
    return a >= -2147483648.F && a < 2147483648.F ? static_cast<int>(a)
                                                  : std::numeric_limits<int>::min();
}

}  // namespace

void errchk(model::Modules& m, fortran::Io& io) {
    static int ient = 0;
    const model::Ocpcomm4& o4 = m.ocpcomm4;
    const model::Swcomm2& c2 = m.swcomm2;
    model::Swcomm3& c3 = m.swcomm3;
    model::Swcomm4& c4 = m.swcomm4;
    if (o4.ltrace) {
        strace(m, io, ient, "ERRCHK");
    }
    fortran::Character<80> msgstr;

    // --- choose scheme for stationary or nonstationary computation
    if (c3.nstatc == 1) {
        c4.propsc = c4.propsn;
    } else {
        c4.propsc = c4.propss;
    }

    // --- reset PWIND(9) and PWIND(17) if RHO has a user value
    c3.pwind(9) = c3.pwind(16) / c3.rho;
    c3.pwind(17) = c3.rho;

    // *** WARNINGS AND ERROR MESSAGES ***

    // check 4th generation model
    if (c3.igen == 4) {
        if (c3.iwind != 0 || c3.iquad != 0 || c3.iwcap != 0) {
            msgerr(m, io, 0, "the deep water physics are excluded from");
            msgerr(m, io, 0, "the fourth-generation mode");
        }
        c3.iwind = 0;
        c3.iquad = 0;
        c3.iwcap = 0;
        c3.pnums(20) = 1.E20F;
        if (c3.pwtail(1) < 1.E8F) {
            msgerr(m, io, 1, "the shape of the spectral tail cannot be");
            msgerr(m, io, 1, "specified as it is not fixed");
        }
        c3.pwtail(1) = 1.E8F;
        for (int i = 2; i <= 10; ++i) {
            c3.pwtail(i) = 0.F;
        }
        if (c4.kspher > 0) {
            msgerr(m, io, 3,
                   "spherical coordinates not supported "
                   "in case of fourth-generation mode");
        }
        if (c3.lsetup > 0) {
            msgerr(m, io, 1, "wave-induced setup has not been tested");
            msgerr(m, io, 1, "within the fourth-generation mode");
        }
        if (c3.idiffr > 0) {
            msgerr(m, io, 0, "the phase-decoupled diffraction cannot be");
            msgerr(m, io, 0, "applied in case of fourth-generation mode");
        }
        c3.idiffr = 0;
    }

    // *** Check formulation for whitecapping ***
    if (c3.iwcap > 8) {
        fortran::write_internal(msgstr.span(), "(A,I2,A)")
            << "Unknown method for whitecapping (IWCAP=" << c3.iwcap << ")";
        msgerr(m, io, 1, msgstr.trimmed());
        msgerr(m, io, 1, "Whitecapping according to Komen et al. (1984) will be used");
        c3.iwcap = 1;
        c3.pwcap(1) = 2.36E-5F;
        c3.pwcap(2) = 3.02E-3F;
        c3.pwcap(9) = 2.F;
        c3.pwcap(10) = 1.F;
        c3.pwcap(11) = 1.F;
    }

    // *** WAM cycle 3 physics ***
    if ((c3.iwind == 3 || c3.iwind == 5) && c3.iwcap != 1 && c3.iwcap != 7) {
        msgerr(m, io, 1, "Activate whitecapping mechanism according to");
        msgerr(m, io, 1, "Komen et al. (1984) for wind option G3/YAN");
    }

    if (c3.iwcap == 7 && c3.iwind != 5) {
        msgerr(m, io, 1, "Activate wind option Yan (1987) in case of");
        msgerr(m, io, 1, "Alves & Banner (2003) white-capping method");
    }

    if (c3.iwcap == 8 && c3.iwind != 8) {
        msgerr(m, io, 1, "Babanin dissipation with non-Babanin input");
        msgerr(m, io, 1, "has not been tested                       ");
    }
    if (c3.iwind == 8 && c3.iwcap != 8) {
        msgerr(m, io, 1, "Babanin input with non-Babanin dissipation");
        msgerr(m, io, 1, "has not been tested                       ");
    }

    // *** WAM cycle 4 physics ***
    if (c3.iwind == 4 && c3.iwcap != 2) {
        msgerr(m, io, 1, "Activate whitecapping mechanism according to");
        msgerr(m, io, 1, "Janssen (1991) for wind option JANS        ");
    }

    // check QC scattering without ambient current
    if (c3.icur == 0 && c3.iqcm > 1) {
        msgerr(m, io, 1,
               "Wave-current interaction is deactivated "
               "in case of zero current");
        c3.iqcm = 1;
    }

    if (c3.iqcm != 0 && c3.idiffr > 0) {
        msgerr(m, io, 1, "the phase-decoupled diffraction should not");
        msgerr(m, io, 1, "be activated in case of QC scattering");
        c3.idiffr = 0;
    }

    // check refraction scheme in case of QC scattering
    if (c3.iqcm == 1 && int_of(c3.pnums(17)) == -1) {
        msgerr(m, io, 1, "numerical scheme for refraction should not");
        msgerr(m, io, 1, "be activated in case of QC scattering");
        c3.irefr = 0;
    }

    // check numerical scheme for transport in frequency space
    if (int_of(c3.pnums(8)) == -999) {
        if (c3.iqcm == 0) {
            c3.pnums(8) = 1.F;
        } else {
            c3.pnums(8) = 0.F;
        }
    } else {
        if (c3.iqcm != 0) {
            msgerr(m, io, 1, "numerical scheme for transport in frequency space");
            msgerr(m, io, 1, "should not be activated in case of QC scattering");
            c3.pnums(8) = 0.F;
            c3.itfre = 0;
        }
    }

    // *** check option numerical scheme in presence of a current ***
    if (c3.icur == 1 && c3.iqcm == 0) {
        if (c3.pnums(6) == 0.F) {
            msgerr(m, io, 1, "In presence of a current it is recommended to");
            msgerr(m, io, 1, "use an implicit upwind scheme in theta space ");
            msgerr(m, io, 1, "-> set CDD = 1.");
            io.write(o4.printf, "*");
        }
        if (c3.pnums(7) == 0.F) {
            msgerr(m, io, 1, "In presence of a current it is recommended to");
            msgerr(m, io, 1, "use an implicit upwind scheme in sigma space ");
            msgerr(m, io, 1, "-> set CSS = 1.");
            io.write(o4.printf, "*");
        }
    }

    // check absolute stopping criterion
    if (!(c3.pnums(2) != -1.F)) {
        if (c3.iqcm == 0) {
            if (c3.itriad != 3) {
                c3.pnums(2) = 0.005F;
            } else {
                c3.pnums(2) = 0.01F;
            }
        } else {
            c3.pnums(2) = 0.05F;
        }
    }

    // check transfer function for triads, if appropriate
    if (c3.itriad > 0) {
        if (!(c3.ptriad(10) != -1.F)) {
            if (c3.itriad == 2 || c3.itriad == 11) {
                // SPB or original LTA: use Madsen and Sorensen (1993)
                c3.ptriad(10) = 2.F;
            } else {
                // otherwise use QuadWave of Akrish et al (2024)
                c3.ptriad(10) = 4.F;
            }
        }
    }

    // *** check vegetation Jacobsen in presence of a current ***
    if (c3.icur == 1) {
        if (c3.iveg == 2) {
            msgerr(m, io, 1, "Current effects are not included in");
            msgerr(m, io, 1, "vegetation approach of Jacobsen et al (2019)");
        }
    }

    if (c3.lspnar && c3.brescl) {
        msgerr(m, io, 1, "Rescaling is turned off since the directional");
        msgerr(m, io, 1, "resolution is too coarse to represent energy");
        msgerr(m, io, 1, "distribution properly, which deteriorates");
        msgerr(m, io, 1, "the act of rescaling.");
        msgerr(m, io, 1, "Also full upwind scheme in theta space is set.");
        c3.brescl = false;
        c3.pnums(6) = 1.F;
    }

    // check combination of REPeating option and grid type and dimension
    if (c4.kreptx > 0) {
        // --- "GE" changed to "EQ" since OPTG.EQ.3 FOR CURVILINEAR
        if (c2.optg == 3) {
            msgerr(m, io, 3, "Curvilinear grid cannot be REPeating");
        }
        if (c2.optg == 5) {
            msgerr(m, io, 3, "Unstructured grid cannot be REPeating");
        }
        if (c4.propsc == 1 && c3.mxc < 1) {
            msgerr(m, io, 3, "MXC must be >=1 for REPeating option");
        }
        if (c4.propsc == 2 && c3.mxc < 2) {
            msgerr(m, io, 3, "MXC must be >=2 for REPeating option");
        }
        if (c4.propsc == 3 && c3.mxc < 3) {
            msgerr(m, io, 3, "MXC must be >=3 for REPeating option");
        }
    }

    if (c4.propsc == 2 && c3.nstatc > 0) {
        msgerr(m, io, 3, "SORDUP scheme only in stationary run");
    }
    if (c4.propsc == 3 && c3.nstatc == 0) {
        msgerr(m, io, 3, "S&L scheme not in stationary run");
    }

    // --- A warning about curvilinear and S&L scheme
    if (c4.propsc == 3 && c2.optg == 3) {
        msgerr(m, io, 1, "the S&L scheme (higher order nonstationary");
        msgerr(m, io, 1, "IS NOT fully implemented for curvilinear");
        msgerr(m, io, 1, "coordinates. This may or may not be noticeable");
        msgerr(m, io, 1, "in simulations. DX and DY are approximated");
        msgerr(m, io, 1, "with DX and DY of two nearest cells.");
        msgerr(m, io, 1, "Note that SORDUP (higher order stationary)");
        msgerr(m, io, 1, "IS fully implemented for curvilinear coord.");
        msgerr(m, io, 1, "and differences are usually negligible.");
    }

    // Here the various problems with quadruplets are checked
    if (c3.icur != 0 && (c3.iquad == 1 || c3.iquad == 2)) {
        msgerr(m, io, 0, "In presence of a current it is recommended to");
        msgerr(m, io, 0, "update quadruplets per iteration instead of");
        msgerr(m, io, 0, "per sweep. This will, however, increase the");
        msgerr(m, io, 0, "amount of internal memory with a factor 2.");
    }

    if (c3.iwind == 3 || c3.iwind == 4 || c3.iwind == 8) {
        if (c3.iquad == 0) {
            msgerr(m, io, 2, "Quadruplets should be activated when SWAN  ");
            msgerr(m, io, 2, "is running in a third generation mode and  ");
            msgerr(m, io, 2, "wind is present                            ");
        }
    }

    // The combination of quadruplets and sectors is an error in the
    // calculation of quadruplets when the SECTOR option is used in the CGRID
    // command. This error should be corrected in the future.
    if (c3.iquad >= 1) {
        if (!c3.fulcir) {
            if ((c3.spdir2 - c3.spdir1) < (c3.pi / 12.F)) {
                msgerr(m, io, 2, "A combination of using quadruplets with a");
                msgerr(m, io, 2, "sector of less than 30 degrees should be");
                msgerr(m, io, 2, "avoided at all times, it is likely to produce");
                msgerr(m, io, 2, "unreliable results and unexpected errors.");
                msgerr(m, io, 2, "Refer to the manual (CGRID) for details");
            } else {
                msgerr(m, io, 1, "It is not recommended to use quadruplets");
                msgerr(m, io, 1, "in combination with calculations on a sector.");
                msgerr(m, io, 1, "Refer to the manual (CGRID) for details");
            }
        }

        if (c3.iwind == 0) {
            msgerr(m, io, 2, "It is not recommended to use quadruplets");
            msgerr(m, io, 2, "in combination with zero wind conditions.");
        }

        if (c3.msc == 3) {
            msgerr(m, io, 4, "Do not activate quadruplets for boundary ");
            msgerr(m, io, 4, "option BIN -> use other option           ");
            return;
        }
    }

    // check parameters for Bragg scattering
    if (c3.ibrag != 0) {
        if (c2.igtype(1) != 1) {
            msgerr(m, io, 2, "A regular bottom grid is required");
            msgerr(m, io, 2, "in case of Bragg scattering");
        } else {
            if (c3.pbrag(1) > 0.5F * static_cast<float>(std::max(c2.mxg(1), c2.myg(1)))) {
                msgerr(m, io, 2, "region size over which a bottom spectrum");
                msgerr(m, io, 2, "needs to be computed is too large");
            }
        }
    }

    // check whether limiter should be de-activated
    if (c3.iquad == 0 && c3.pnums(20) < 100.F) {
        msgerr(m, io, 1, "Limiter is de-activated in case of no quadruplets");
        c3.pnums(20) = 1.E+20F;
    }

    // check resolution in frequency-space when DIA is used
    if ((c3.iquad > 0 && c3.iquad <= 3) || c3.iquad == 8) {
        const float gamma =
            math::exp(math::log(c3.shig / c3.slow) / static_cast<float>(c3.msc - 1));
        if (std::abs(gamma - 1.1F) > 0.055F) {
            msgerr(m, io, 1, "relative frequency resolution (df/f) deviates more");
            msgerr(m, io, 1, "than 5% from 10%-resolution. This may be problematic");
            msgerr(m, io, 1, "when quadruplets are approximated by means of DIA.");
        }
    }

    // When Alves and Banner and XNL are applied change the parameters
    if (c3.iwcap == 7 && (c3.iquad == 51 || c3.iquad == 52 || c3.iquad == 53)) {
        if (eqreal(m, io, c3.pwcap(1), 5.0E-5F)) {
            c3.pwcap(1) = 5.0E-5F;
        }
        if (eqreal(m, io, c3.pwcap(12), 1.75E-3F)) {
            c3.pwcap(12) = 1.95E-3F;
        }
    }

    // check stopping criterion in case of 4th generation model
    if (c3.igen == 4) {
        if (c3.pnums(21) == 0.F) {
            msgerr(m, io, 1, "command NUM ACCUR is obsolete");
            msgerr(m, io, 0, "default stopping criterion is used instead");
            c3.pnums(21) = 1.F;
            c3.pnums(1) = 0.01F;
            c3.pnums(2) = 0.05F;
            c3.pnums(4) = 99.F;
        }
    }

    if (o4.itest >= 120) {
        io.write(o4.printf, "(' ERRCHK : IWIND QUAD CUR WCAP MSC   : ',5I4)")
            << c3.iwind << c3.iquad << c3.icur << c3.iwcap << c3.msc;
        if (c3.iwind > 0) {
            for (int ii = 1; ii <= model::Swcomm3::mwind; ++ii) {
                io.write(o4.printf, "(' PWIND(',I2,') = ',E11.4)") << ii << c3.pwind(ii);
            }
        }
    }
}

}  // namespace barracuda::swan
