// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanout2.ftn.

#include "output/swcmsp.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "output/swaninterpolateac.hpp"
#include "output/swoina.hpp"
#include "service/degcnv.hpp"

namespace barracuda::swan {
namespace {

// DEALLOCATE of an array not allocated, without STAT=: gfortran stops the
// run with this message and status 2.
[[noreturn]] void deallocate_unallocated() {
    (void)std::fprintf(stderr,
                       "At line 2415 of file swanout2.f\n"
                       "Fortran runtime error: Attempt to DEALLOCATE unallocated 'acl'\n");
    std::exit(2);
}

}  // namespace

void swcmsp(model::Modules& m, fortran::Io& io, int otype, float xc, float yc, const float* ac2_,
            float* acloc_, const float* spcsig_, float dep, const float* dep2_, float ux, float uy,
            const float* ecos_, const float* esin_, float ofac, const int* kgrpnt_,
            const bool* cross_, int& ierr) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWCMSP");
    }
    const auto& c3 = m.swcomm3;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const fortran::ArrayView<float, 1> acloc(acloc_, {fortran::Bounds(1, fortran::kAssumedSize)});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 1> ecos(ecos_, {mdc});
    const fortran::ArrayView<const float, 1> esin(esin_, {mdc});
    const bool test = m.ocpcomm4.itest >= 250 || m.swcomm4.ioutes >= 40;

    // make initial value of energy density 0
    if (std::abs(otype) == 1) {
        // 1-D spectra
        for (int ii = 1; ii <= 3 * msc; ++ii) {
            acloc(ii) = 0.F;
        }
    } else {
        // 2-D spectra
        for (int ii = 1; ii <= mdc * msc; ++ii) {
            acloc(ii) = 0.F;
        }
    }

    // ***** determine energy densities *****
    if (dep <= 0.F) {
        // GOTO 800 sets IERR and goes on to DEALLOCATE(ACL), not yet allocated.
        // SWSPEC, the only caller, never passes DEP <= 0.
        ierr = 1;
        deallocate_unallocated();
    }

    // the action density spectrum is interpolated
    fortran::Array<float, 2> acl({mdc, msc});
    bool excpt = false;
    if (m.swcomm2.optg == 5) {
        swaninterpolateac(m, io, acl.data(), xc, yc, ac2_, excpt);
    } else {
        if (m.swcomm4.kreptx == 0) {
            // non-repeating grid
            if (xc < -0.01F || xc > static_cast<float>(c3.mxc - 1) + 0.01F) {
                ierr = 1;
                return;
            }
        }
        if (yc < -0.01F || yc > static_cast<float>(c3.myc - 1) + 0.01F) {
            ierr = 1;
            return;
        }
        swoina(m, io, xc, yc, ac2_, acl.data(), kgrpnt_, dep2_, cross_, excpt);
    }
    if (excpt) {
        ierr = 1;
        return;
    }

    std::array<float, 1> cg{};
    std::array<float, 1> k1{};
    std::array<float, 1> k2{};
    std::array<float, 1> n{};
    std::array<float, 1> nd{};
    std::array<float, 1> sig1{};
    std::array<float, 1> sig2{};
    float udir = 0.F;
    for (int id = 1; id <= mdc; ++id) {
        if (c3.icur > 0 && otype < 0) {
            udir = ux * ecos(id) + uy * esin(id);
        }
        for (int isigm = 1; isigm <= msc; ++isigm) {
            const float acll = acl(id, isigm);

            // energy density interpolated in space:
            float ecll = (ofac * acll) * spcsig(isigm);

            if (c3.icur == 0 || otype > 0) {
                // spectrum as function of relative frequency (SPCSIG)
                if (std::abs(otype) == 2) {
                    acloc(id + (isigm - 1) * mdc) = ecll;
                } else {
                    // 1-D spectrum of rel. frequency
                    ecll = ecll * c3.ddir;
                    acloc(isigm) = acloc(isigm) + ecll;
                    acloc(isigm + msc) = acloc(isigm + msc) + ecll * ecos(id);
                    acloc(isigm + 2 * msc) = acloc(isigm + 2 * msc) + ecll * esin(id);
                    if (test) {
                        auto line =
                            io.write(m.ocpcomm4.prtest, "(' Test SWCMSP ', I6, 4(1X,E12.4))");
                        line << isigm << ecll;
                        for (int jj = 0; jj <= 2; ++jj) {
                            line << acloc(isigm + jj * msc);
                        }
                    }
                }
            } else {
                // spectrum as function of absolute frequency (OMEGA); energy
                // density is assumed constant over the interval from SIG1 to SIG2
                sig1[0] = spcsig(isigm) / c3.frinth;
                kscip1(m, io, 1, sig1.data(), dep, k1.data(), cg.data(), n.data(), nd.data());
                float omeg1 = sig1[0] + k1[0] * udir;
                sig2[0] = spcsig(isigm) * c3.frinth;
                kscip1(m, io, 1, sig2.data(), dep, k2.data(), cg.data(), n.data(), nd.data());
                float omeg2 = sig2[0] + k2[0] * udir;
                const float dsig = c3.frintf * spcsig(isigm);

                // EE is energy density in Omega:
                float ee = 0.F;
                if (!eqreal(m, io, omeg1, omeg2)) {
                    ee = (ecll * dsig) / std::abs(omeg2 - omeg1);
                } else {
                    ee = ecll * dsig;
                }
                if (test) {
                    io.write(m.ocpcomm4.prtest, "(' Test SWCMSP/86 ', 2I6, 8(1X,E12.4))")
                        << id << isigm << sig1[0] << k1[0] << omeg1 << sig2[0] << k2[0] << omeg2;
                }

                // assign the energy to omega interval
                if (omeg1 > omeg2) {
                    // swap the two values
                    const float rr = omeg2;
                    omeg2 = omeg1;
                    omeg1 = rr;
                }
                for (int iom = 1; iom <= msc; ++iom) {
                    const float omega = spcsig(iom) / c3.frinth;
                    const float omegb = spcsig(iom) * c3.frinth;
                    if (!(omeg1 < omegb)) {
                        continue;
                    }
                    // swanout2.f:2334: maxss, OMEGA the source.
                    const float rlow = fortran::maxss(omeg1, omega);
                    if (!(omeg2 > omega)) {
                        continue;
                    }
                    // swanout2.f:2339: minss, OMEG2 the source.
                    const float rupp = fortran::minss(omegb, omeg2);
                    if (rupp < rlow) {
                        io.write(m.ocpcomm4.printf, "(' error SWCMSP:', 2I4, 8(1X,E12.4))")
                            << isigm << iom << omeg1 << omeg2 << omega << omegb << rupp << rlow;
                    } else {
                        float domeg = 0.F;
                        if (!eqreal(m, io, omeg1, omeg2)) {
                            domeg = rupp - rlow;
                        } else {
                            domeg = 1.F;
                        }
                        if (otype == -2) {
                            acloc(id + (iom - 1) * mdc) = acloc(id + (iom - 1) * mdc) + ee * domeg;
                        } else {
                            const float eadd = (ee * c3.ddir) * domeg;
                            acloc(iom) = acloc(iom) + eadd;
                            acloc(iom + msc) = acloc(iom + msc) + eadd * ecos(id);
                            acloc(iom + 2 * msc) = acloc(iom + 2 * msc) + eadd * esin(id);
                        }
                    }
                }
            }
        }
        if (otype == -2 && c3.icur > 0) {
            for (int iom = 1; iom <= msc; ++iom) {
                const float domeg = c3.frintf * spcsig(iom);
                acloc(id + (iom - 1) * mdc) = acloc(id + (iom - 1) * mdc) / domeg;
                if (test) {
                    io.write(m.ocpcomm4.prtest, "(' Test SWCMSP ', 2I6, 4(1X,E12.4))")
                        << id << iom << acloc(id + (iom - 1) * mdc) << domeg;
                }
            }
        }
    }
    if (std::abs(otype) == 1) {
        // 1-D spectrum
        if (c3.icur > 0 && otype == -1) {
            for (int iom = 1; iom <= msc; ++iom) {
                const float domeg = c3.frintf * spcsig(iom);
                for (int jj = 0; jj <= 2; ++jj) {
                    acloc(iom + jj * msc) = acloc(iom + jj * msc) / domeg;
                }
            }
        }
        for (int iom = 1; iom <= msc; ++iom) {
            if (acloc(iom) > 1.E-12F || c3.iqcm != 0) {
                const float ex = acloc(iom + msc) / acloc(iom);
                const float ey = acloc(iom + 2 * msc) / acloc(iom);
                acloc(iom + msc) = degcnv(m, io, (math::atan2(ey, ex) * 180.F) / c3.pi);
                // swanout2.f:2392: minss, 1. the source.
                const float ff = fortran::minss(math::sqrt(ex * ex + ey * ey), 1.F);
                acloc(iom + 2 * msc) = (math::sqrt(2.F - 2.F * ff) * 180.F) / c3.pi;

                // To convert ACLOC from m^2/rad/s to m^2/Hz (1D spectrum)
                acloc(iom) = acloc(iom) * c3.pi2;
            } else {
                // exception values for VaDens, DIR and DSPR
                acloc(iom) = m.swcomm1.ovexcv(22);
                acloc(iom + msc) = m.swcomm1.ovexcv(13);
                acloc(iom + 2 * msc) = m.swcomm1.ovexcv(16);
            }
        }
    }

    ierr = 0;
}

}  // namespace barracuda::swan
