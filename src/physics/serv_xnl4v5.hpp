#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The procedures of MODULE SERV_XNL4V5 (serv_xnl4v5.f90), the service
// routines of the exact quadruplets:
//
// - Y_GAULEG: the n points x and weights w of Gauss-Legendre quadrature on
//   [x1, x2];
// - Z_CMPCG: the group velocity cg of radian frequency sigma at depth;
// - Z_INTP1: y2 at x2, interpolated linearly in (x1, y1), and the nearest
//   end value outside x1's range;
// - Z_POLYAREA: the area of the closed polygon (xpol, ypol);
// - Z_STEPS: the widths dx of the bins around the values x;
// - Z_ROOT2: a zero of func between x1 and x2 by Ridders' method, with test
//   output to unit iprint when that is connected;
// - Z_UPPER: str in upper case;
// - Z_WNUMB: the wave number of radian frequency w at depth d, by Hunt's
//   Pade approximation.
//
// Z_CMPCG, Z_STEPS and Z_WNUMB are code of both backends (BARRACUDA_HD), for
// the exact quadruplets at a point on a device (xnl_device.hpp).

#include <cmath>
#include <span>

#include "fortran/intrinsics.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void y_gauleg(float x1, float x2, float* x_, float* w_, int n);

BARRACUDA_HD void z_cmpcg(float sigma, float depth, float grav, float& cg);

void z_intp1(fortran::Io& io, const float* x1_, const float* y1_, const float* x2_, float* y2_,
             int n1, int n2, int& ierr);

void z_polyarea(const float* xpol_, const float* ypol_, int npol, float& area);

BARRACUDA_HD void z_steps(const float* x_, float* dx_, int nx);

// func(x) is the Fortran function FUNC, called with x by reference.
template <typename F>
float z_root2(fortran::Io& io, F&& func, float x1, float x2, float xacc, int iprint, int& ierr);

void z_upper(std::span<char> str);

BARRACUDA_HD float z_wnumb(float w, float d, float grav);

template <typename F>
float z_root2(fortran::Io& io, F&& func, float x1, float x2, float xacc, int iprint, int& ierr) {
    constexpr int maxit = 20;
    // The result, which SWAN leaves undefined when the root is not
    // bracketed; -finit-local-zero makes it zero there in the reference.
    float result = 0.F;
    // ITER, XL and XH, which the last test output reads, are zero where SWAN
    // has not set them, as -finit-local-zero makes them.
    int iter = 0;
    float xl = 0.F;
    float xh = 0.F;
    float zriddr = 0.F;

    ierr = 0;
    const float unused = -1.11e30F;

    float xx1 = x1;
    float xx2 = x2;

    int luprint = iprint;

    if (luprint > 0) {
        const bool lopen = io.inquire_unit(luprint).opened;
        if (!lopen) {
            luprint = 0;
            io.write(6, "(a,i4)") << "Z_ROOT2: invalid unit number:" << iprint;
        }
    }

    // Check that x2 > x1.
    if (xx1 > xx2) {
        const float xx = xx1;
        xx1 = xx2;
        xx2 = xx;
    }

    float fl = func(xx1);
    float fh = func(xx2);

    const auto end = [&] {
        result = zriddr;
        if (luprint > 0) {
            io.write(luprint, "(a,2i3,5e13.5)")
                << "Z_ROOT2: ierr,iter,xl,xh,acc,x0,z0:" << ierr << iter << xl << xh << xacc
                << result << func(result);
        }
        return result;
    };

    if ((fl > 0.F && fh < 0.F) || (fl < 0.F && fh > 0.F)) {
        xl = xx1;
        xh = xx2;
        zriddr = unused;

        for (iter = 1; iter <= maxit; ++iter) {
            const float xm = 0.5F * (xl + xh);
            const float fm = func(xm);
            const float s = math::sqrt((fm * fm) - (fl * fh));
            if (s == 0.F) {
                return end();
            }
            const float xnew = xm + ((xm - xl) * ((fortran::sign(1.F, fl - fh) * fm) / s));

            if (std::abs(xnew - zriddr) <= xacc) {
                return end();
            }

            zriddr = xnew;
            const float fnew = func(zriddr);
            if (fnew == 0.F) {
                return end();
            }

            if (fortran::sign(fm, fnew) != fm) {
                xl = xm;
                fl = fm;
                xh = zriddr;
                fh = fnew;
            } else if (fortran::sign(fl, fnew) != fl) {
                xh = zriddr;
                fh = fnew;
            } else if (fortran::sign(fh, fnew) != fh) {
                xl = zriddr;
                fl = fnew;
            } else {
                ierr = 1;
                return end();
            }

            if (std::abs(xh - xl) <= xacc) {
                return end();
            }

            if (luprint > 0) {
                io.write(luprint, "(a,i4,5e14.6)") << "Z_ROOT2: iter,x1,x2,|x1-x2|,xacc,z:" << iter
                                                   << xl << xh << std::abs(xl - xh) << xacc << fnew;
            }
        }
        ierr = 2;
        if (luprint > 0) {
            io.write(luprint, "(a)") << "Z_ROOT2: -> ierr=2";
        }
        return end();
    }
    if (fl == 0.F) {
        zriddr = xx1;
    } else if (fh == 0.F) {
        zriddr = xx2;
    } else {
        // The root must be bracketed.
        ierr = 3;
        return result;
    }
    return end();
}

}  // namespace barracuda::swan
