// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.ftn.

#include "physics/swbipm.hpp"

#include <algorithm>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "kinematics/kscip1.hpp"
#include "mathlib/math.hpp"
#include "service/swreduce.hpp"

namespace barracuda::swan {

void swbipm(model::Modules& m, fortran::Io& io, float* biphas_, const float* dep2_,
            const int* hsibc_) {
    const auto& c3 = m.swcomm3;
    const auto& par = m.m_parall;
    const int mcgrd = c3.mcgrd;
    const int mxc = c3.mxc;
    const int myc = c3.myc;
    const fortran::ArrayView<float, 1> biphas(biphas_, {mcgrd});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const int, 1> hsibc(hsibc_, {mcgrd});
    const auto& kgrpnt = m.m_genarr.kgrpnt;
    const auto& ac2 = m.m_genarr.ac2;
    const auto& spcsig = m.m_genarr.spcsig;
    const auto& bphtmp = m.m_snl3.bphtmp;

    float sigma = 0.F;
    float kwave = 0.F;
    float arr = 0.F;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBIPM");
    }

    float lpar = c3.ptriad(9);

    // --- peak wave length at boundary
    int k = 0;
    float kw = 0.F;
    if (lpar != 0.F) {
        for (int iy = myc; iy >= 1; --iy) {
            for (int ix = 1; ix <= mxc; ++ix) {
                const int ind = kgrpnt(ix, iy);
                if (static_cast<float>(hsibc(ind)) > 1.E-25F) {
                    k = k + 1;
                    float emax = 0.F;
                    int ispk = -1;
                    for (int is = 1; is <= c3.msc; ++is) {
                        float et = 0.F;
                        for (int id = 1; id <= c3.mdc; ++id) {
                            et = et + (spcsig(is) * ac2(id, is, ind));
                        }
                        if (et > emax) {
                            emax = et;
                            ispk = is;
                        }
                    }
                    if (ispk > 0) {
                        sigma = spcsig(ispk);
                    } else {
                        sigma = spcsig(1);
                    }
                    const float deploc = dep2(ind);
                    if (deploc > c3.depmin) {
                        kscip1(m, io, 1, &sigma, deploc, &kwave, &arr, &arr, &arr);
                    } else {
                        kwave = 0.F;
                    }
                    kw = kw + kwave;
                }
            }
        }
        // perform global reductions in parallel run
        swreduce(m, io, &k, 1, par.swint, par.swsum);
        swreduce(m, io, &kw, 1, par.swreal, par.swsum);
        if (stpnow(m, io)) {
            return;
        }
    }
    if (k >= 1) {
        kw = kw / static_cast<float>(k);
    } else {
        kw = 1.F;
        lpar = 0.F;  // no smoothing...
    }

    const float lw = (lpar * c3.pi2) / kw;
    if (m.ocpcomm4.itest >= 80 && par.iammaster) {
        io.write(m.ocpcomm4.printf, "(A,2F12.5)") << "SWBIPM: KWAVE, LW " << kw << lw;
    }

    // --- compute computational area for smoothing purposes
    int mlx = 0;
    int mly = 0;
    if (!c3.oned) {
        // --- first, estimate average step sizes
        float dxa = 0.F;
        float dya = 0.F;
        if (m.swcomm2.optg == 1) {
            // rectilinear grid
            dxa = (c3.dx * (c3.cospc * c3.cospc)) + (c3.dy * (c3.sinpc * c3.sinpc));
            dya = (c3.dx * (c3.sinpc * c3.sinpc)) + (c3.dy * (c3.cospc * c3.cospc));
        } else if (m.swcomm2.optg == 3) {
            // curvilinear grid
            dxa = (c3.xclen + c3.yclen) / static_cast<float>(par.mxcgl + par.mycgl);
            dya = dxa;
        } else {
            dxa = 1.F;
            dya = 1.F;
        }
        // --- next, compute the number of step sizes per
        //     peak wave length
        mlx = fortran::floor(static_cast<float>(fortran::ceiling((lw / dxa) / math::sqrt(2.F))) /
                             2.F);
        mly = fortran::floor(static_cast<float>(fortran::ceiling((lw / dya) / math::sqrt(2.F))) /
                             2.F);
        if (lpar != 0.F) {
            mlx = std::max(mlx, 1);
            mly = std::max(mly, 1);
        }
    } else {
        mlx = fortran::floor(static_cast<float>(fortran::ceiling(lw / c3.dx)) / 2.F);
        if (lpar != 0.F) {
            mlx = std::max(mlx, 1);
        }
        mly = 0;
    }
    if (m.ocpcomm4.itest >= 80) {
        io.write(m.ocpcomm4.printf, "(A,2I4)") << "       MLX, MLY = " << mlx << mly;
    }
    const int is = -mlx;
    const int ie = mlx;
    const int js = -mly;
    const int je = mly;

    if (m.swcomm2.optg != 5) {
        // --- 2D smoothing of the De Wit's biphase around
        //     each structured internal grid point
        int ix1 = 1;
        if (!par.lmxf) {
            ix1 = 1 + model::MParall::ihalox;
        }
        int ix2 = mxc;
        if (!par.lmxl) {
            ix2 = mxc - model::MParall::ihalox;
        }
        int iy1 = 1;
        if (!par.lmyf) {
            iy1 = 1 + model::MParall::ihaloy;
        }
        int iy2 = myc;
        if (!par.lmyl) {
            iy2 = myc - model::MParall::ihaloy;
        }
        for (int iy = iy1; iy <= iy2; ++iy) {
            for (int ix = ix1; ix <= ix2; ++ix) {
                const int ind = kgrpnt(ix, iy);
                if (ind > 1) {
                    k = 0;
                    float beta = 0.F;
                    for (int j = js; j <= je; ++j) {
                        for (int i = is; i <= ie; ++i) {
                            k = k + 1;
                            const int ixi = std::min(std::max(ix + i, ix1), ix2);
                            const int iyj = std::min(std::max(iy + j, iy1), iy2);
                            const int indl = kgrpnt(ixi, iyj);
                            if (indl > 1) {
                                beta = beta + bphtmp(indl);
                            }
                        }
                    }
                    // --- store the spatially filtered biphase for triads
                    if (k >= 1) {
                        biphas(ind) = beta / static_cast<float>(k);
                    } else {
                        biphas(ind) = bphtmp(ind);
                    }
                }
            }
        }
    } else {
        // unstructered mesh: remain unfiltered
        std::copy_n(bphtmp.data(), biphas.size(), biphas.data());
    }
}

}  // namespace barracuda::swan
