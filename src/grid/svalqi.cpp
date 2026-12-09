// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "grid/svalqi.hpp"

#include <cmath>
#include <type_traits>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/swaninterpolatepoint.hpp"

namespace barracuda::swan {

namespace {

// SVALQI's bilinear interpolation of arrinp, whose element n arrinp(n)
// gives, on a grid of mxg points in x, from the cell whose lower left corner
// is ii, giving the weights of exception values excfld to the other corners
// unless they outweigh them. A template on the module type, as SVALQI's body
// is, for EQREAL's trace.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M, typename Field>
BARRACUDA_HD float interpolate(M& m, fortran::Io& io, const Field& arrinp, int mxg, float excfld,
                               int ii, float sxb1, float sxb2, float syb1, float syb2) {
    float wf1 = sxb1 * syb1;
    float wf2 = sxb1 * syb2;
    float wf3 = sxb2 * syb1;
    float wf4 = sxb2 * syb2;
    float sumwexc = 0.F;
    if (eqreal(m, io, arrinp(ii), excfld)) {
        sumwexc = sumwexc + wf1;
        wf1 = 0.F;
    }
    if (eqreal(m, io, arrinp(ii + mxg), excfld)) {
        sumwexc = sumwexc + wf2;
        wf2 = 0.F;
    }
    if (eqreal(m, io, arrinp(ii + 1), excfld)) {
        sumwexc = sumwexc + wf3;
        wf3 = 0.F;
    }
    if (eqreal(m, io, arrinp(ii + 1 + mxg), excfld)) {
        sumwexc = sumwexc + wf4;
        wf4 = 0.F;
    }
    const float sumwreg = 1.F - sumwexc;
    if (sumwexc >= sumwreg) {
        return excfld;
    }
    return ((wf1 * arrinp(ii)) + (wf2 * arrinp(ii + mxg)) + (wf3 * arrinp(ii + 1)) +
            (wf4 * arrinp(ii + 1 + mxg))) /
           sumwreg;
}

// SVALQI for the module type M: model::Modules for host code, which then
// copies no Sweep, and model::Sweep in the sweep. nvcc makes no device code
// of the host's instance, whose calls of host code it needn't check.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename M>
BARRACUDA_HD float svalqi_body(M& m, fortran::Io& io, float xp, float yp, int igrid,
                               const float* arrinp_, int zero, int ixc, int iyc) {
#if defined(__CUDA_ARCH__) && defined(BARRACUDA_DEVICE_DIAGNOSTICS)
    // The diagnostic image records the trace, which the host replays with
    // the host's count (backend/cuda/ring.cu).
    int entries = 0;
    strace(m, io, entries, "SVALQI");
#elif defined(__CUDA_ARCH__)
    // The normal image never traces, as the CUDA backend runs TRACE only in
    // its diagnostic image.
#else
    strace(m, io, detail::svalqi_entries(), "SVALQI");
#endif
    const model::Swcomm2& c2 = m.swcomm2;
    const int mxg = c2.mxg(igrid);
    const int myg = c2.myg(igrid);
    // gfortran addresses ARRINP(II) without checking II against the field's
    // MXG*MYG elements. On a staggered curvilinear grid SWAN takes the mesh
    // after a point's, so next to the last column II runs into the next row,
    // and next to the far corner past the field's end. An element past the
    // end is undefined in SWAN, and 0 here.
    const fortran::Index size = static_cast<fortran::Index>(mxg) * myg;
    const auto arrinp = [arrinp_, size](fortran::Index n) {
        return n >= 1 && n <= size ? arrinp_[n - 1] : 0.F;
    };
    const float excfld = c2.excfld(igrid);
    const float stagx = c2.stagx(igrid);
    const float stagy = c2.stagy(igrid);

    const int ixcgl = ixc + m.m_parall.mxf - 1;
    const int iycgl = iyc + m.m_parall.myf - 1;
    // IXB and IYB are set only on a regular input grid; SWAN prints them
    // regardless.
    float ixb = 0.F;
    float iyb = 0.F;
    float svalqi = 0.F;
    if (c2.igtype(igrid) == 1) {
        ixb =
            (((xp - c2.xpg(igrid)) * c2.cospg(igrid)) + ((yp - c2.ypg(igrid)) * c2.sinpg(igrid))) /
            c2.dxg(igrid);
        bool ingrd = true;
        int ib1 = 0;
        float sxb2 = 0.F;
        if (ixb <= 0.F) {
            ib1 = 1;
            sxb2 = 0.F;
            if (ixb < -0.1F) {
                ingrd = false;
            }
        } else if (ixb >= static_cast<float>(mxg - 1)) {
            ib1 = mxg - 1;
            sxb2 = 1.F;
            if (ixb > static_cast<float>(mxg) - 0.9F) {
                ingrd = false;
            }
        } else {
            ib1 = static_cast<int>(ixb);
            sxb2 = ixb - static_cast<float>(ib1);
            ib1 = ib1 + 1;
        }
        int jb1 = 0;
        float syb2 = 0.F;
        if (myg > 1) {
            iyb = (-((xp - c2.xpg(igrid)) * c2.sinpg(igrid)) +
                   ((yp - c2.ypg(igrid)) * c2.cospg(igrid))) /
                  c2.dyg(igrid);
            if (iyb <= 0.F) {
                jb1 = 1;
                syb2 = 0.F;
                if (iyb < -0.1F) {
                    ingrd = false;
                }
            } else if (iyb >= static_cast<float>(myg - 1)) {
                jb1 = myg - 1;
                syb2 = 1.F;
                if (iyb > static_cast<float>(myg) - 0.9F) {
                    ingrd = false;
                }
            } else {
                jb1 = static_cast<int>(iyb);
                syb2 = iyb - static_cast<float>(jb1);
                jb1 = jb1 + 1;
            }
        }
        if (!ingrd && zero == 0) {
            svalqi = 0.F;
        } else if (myg > 1) {
            const float sxb1 = 1.F - sxb2;
            const float syb1 = 1.F - syb2;
            const int ii = ib1 + ((jb1 - 1) * mxg);
            svalqi = interpolate(m, io, arrinp, mxg, excfld, ii, sxb1, sxb2, syb1, syb2);
        } else {
            const float sxb1 = 1.F - sxb2;
            if (eqreal(m, io, arrinp(ib1), excfld) || eqreal(m, io, arrinp(ib1 + 1), excfld)) {
                svalqi = excfld;
            } else {
                svalqi = (sxb1 * arrinp(ib1)) + (sxb2 * arrinp(ib1 + 1));
            }
        }
    } else if (c2.igtype(igrid) == 3) {
        // Only the host's instance reads an unstructured input grid: the CUDA
        // backend refuses the quasi-coherent model on one (unsupported.hpp).
        if constexpr (std::is_same_v<M, model::Modules>) {
            swaninterpolatepoint(m, io, svalqi, xp, yp, arrinp_, excfld);
        }
    } else if (std::abs(stagx) < 0.01F && std::abs(stagy) < 0.01F) {
        const int ib1 = ixcgl;
        const int jb1 = iycgl;
        const int ii = ib1 + ((jb1 - 1) * mxg);
        svalqi = arrinp(ii);
    } else {
        bool ingrd = true;
        int ib1 = 0;
        float sxb2 = 0.F;
        if (ixcgl == 1) {
            ib1 = 1;
            sxb2 = 0.F;
            if (stagy > 0.F) {
                ingrd = false;
            }
        } else if (ixcgl > mxg - 1) {
            ib1 = mxg - 1;
            sxb2 = 1.F;
            if (stagy > 0.F) {
                ingrd = false;
            }
        } else {
            ib1 = ixcgl + 1;
            sxb2 = 1.F - stagx;
        }
        int jb1 = 0;
        float syb2 = 0.F;
        // SWAN tests STAGX here, where the other three edges test STAGY.
        if (iycgl == 1) {
            jb1 = 1;
            syb2 = 0.F;
            if (stagx > 0.F) {
                ingrd = false;
            }
        } else if (iycgl > myg - 1) {
            jb1 = myg - 1;
            syb2 = 1.F;
            if (stagy > 0.F) {
                ingrd = false;
            }
        } else {
            jb1 = iycgl + 1;
            syb2 = 1.F - stagy;
        }
        if (!ingrd && zero == 0) {
            svalqi = 0.F;
        } else {
            const float sxb1 = stagx;
            const float syb1 = stagy;
            const int ii = ib1 + ((jb1 - 1) * mxg);
            svalqi = interpolate(m, io, arrinp, mxg, excfld, ii, sxb1, sxb2, syb1, syb2);
        }
    }
    if (m.ocpcomm4.itest >= 280) {
        io.write(m.ocpcomm4.printf, "(' Test SVALQI:',5F10.3)") << xp << yp << ixb << iyb << svalqi;
    }
    return svalqi;
}

}  // namespace

int& detail::svalqi_entries() {
    static int ient = 0;
    return ient;
}

float svalqi(model::Modules& m, fortran::Io& io, float xp, float yp, int igrid,
             const float* arrinp_, int zero, int ixc, int iyc) {
    return svalqi_body(m, io, xp, yp, igrid, arrinp_, zero, ixc, iyc);
}

#if defined(__CUDACC__)
BARRACUDA_HD float svalqi(model::Sweep& m, fortran::Io& io, float xp, float yp, int igrid,
                          const float* arrinp_, int zero, int ixc, int iyc) {
    return svalqi_body(m, io, xp, yp, igrid, arrinp_, zero, ixc, iyc);
}
#endif

}  // namespace barracuda::swan
