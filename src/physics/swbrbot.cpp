// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanBraggScat.f90.

#include "physics/swbrbot.hpp"

#include <algorithm>
#include <complex>
#include <new>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"
#include "service/cfft2.hpp"

namespace barracuda::swan {

namespace {

// gfortran's STAT value for a failed ALLOCATE (LIBERROR_ALLOCATION).
constexpr int kAllocationFailure = 5014;

// FIT2, SWBRBOT's internal subroutine: the least-squares plane
// z = a + b x + c y through the n points (x, y, z), with ierr 0, or ierr 1
// and a, b and c unchanged if the points don't determine one.
void fit2(const double* x_, const double* y_, const double* z_, int n, double& a, double& b,
          double& c, int& ierr) {
    const fortran::ArrayView<const double, 1> x(x_, {n});
    const fortran::ArrayView<const double, 1> y(y_, {n});
    const fortran::ArrayView<const double, 1> z(z_, {n});
    ierr = 1;
    const auto ss = static_cast<double>(n);
    double sx = 0.;
    double sy = 0.;
    double sz = 0.;
    double sxx = 0.;
    double sxy = 0.;
    double sxz = 0.;
    double syy = 0.;
    double syz = 0.;
    for (int i = 1; i <= n; ++i) {
        sx = sx + x(i);
        sy = sy + y(i);
        sz = sz + z(i);
        sxx = sxx + (x(i) * x(i));
        sxy = sxy + (x(i) * y(i));
        sxz = sxz + (x(i) * z(i));
        syy = syy + (y(i) * y(i));
        syz = syz + (y(i) * z(i));
    }
    const double d =
        (((((((ss * sxx) * syy) + ((sy * sx) * sxy)) + ((sx * sxy) * sy)) - ((sy * sxx) * sy)) -
          ((ss * sxy) * sxy)) -
         ((sx * sx) * syy));
    if (d != 0.) {
        ierr = 0;
        a = (((((((sz * sxx) * syy) + ((syz * sx) * sxy)) + ((sxz * sxy) * sy)) -
               ((syz * sxx) * sy)) -
              ((sz * sxy) * sxy)) -
             ((sxz * sx) * syy)) /
            d;
        b = (((((((ss * sxz) * syy) + ((sy * sz) * sxy)) + ((sx * syz) * sy)) - ((sy * sxz) * sy)) -
              ((ss * syz) * sxy)) -
             ((sx * sz) * syy)) /
            d;
        c = (((((((ss * sxx) * syz) + ((sy * sx) * sxz)) + ((sx * sxy) * sz)) - ((sy * sxx) * sz)) -
              ((ss * sxy) * sxz)) -
             ((sx * sx) * syz)) /
            d;
    }
}

// Where SWBRBOT works on a computational grid point at (xpc, ypc): the work
// arrays of the bilinear fit and of the FFT, and what the point leaves.
struct Work {
    int nreg = 0;
    int ish = 0;
    int lensav = 0;
    int lenwrk = 0;
    bool filb = false;
    fortran::Array<double, 1> x;
    fortran::Array<double, 1> y;
    fortran::Array<double, 1> z;
    fortran::Array<std::complex<double>, 2> c;
    fortran::Array<double, 2> r;
    fortran::Array<double, 1> work;
    fortran::Array<double, 1> wsave;
    double p0 = 0.;
    double p1 = 0.;
    double p2 = 0.;
};

// CSHIFT (C, SHIFT=ISH, DIM=dim) of the square array c, for dim 1 or 2.
void cshift(fortran::Array<std::complex<double>, 2>& c, int ish, int dim, int n) {
    const fortran::Array<std::complex<double>, 2> from = c;
    for (int j = 1; j <= n; ++j) {
        for (int i = 1; i <= n; ++i) {
            if (dim == 1) {
                c(i, j) = from(1 + fortran::modulo(i - 1 + ish, n), j);
            } else {
                c(i, j) = from(i, 1 + fortran::modulo(j - 1 + ish, n));
            }
        }
    }
}

// What SWBRBOT does at the computational grid point ic at (xpc, ypc), the
// same for both kinds of grid. Returns false where SWAN EXITs the loop over
// the points, after the FFT fails.
bool point(model::Modules& m, fortran::Io& io, Work& w, int ic, float xpc, float ypc, int& ierr) {
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    auto& bragg = m.swanbraggscat;
    const auto& depth = m.m_genarr.depth;
    const int nreg = w.nreg;

    bool ingrd = true;

    // find computational point in depth grid

    const float ixf =
        (((xpc - c2.xpg(1)) * c2.cospg(1)) + ((ypc - c2.ypg(1)) * c2.sinpg(1))) / c2.dxg(1);

    int ixg = 0;
    if (ixf <= 0.F) {
        ixg = 1;
        if (ixf < -0.1F) {
            ingrd = false;
        }
    } else if (ixf >= static_cast<float>(c2.mxg(1) - 1)) {
        ixg = c2.mxg(1) - 1;
        if (ixf > static_cast<float>(c2.mxg(1)) - 0.9F) {
            ingrd = false;
        }
    } else {
        ixg = static_cast<int>(ixf) + 1;
    }

    int iyg = 0;
    if (c2.myg(1) > 1) {
        const float iyf =
            (-((xpc - c2.xpg(1)) * c2.sinpg(1)) + ((ypc - c2.ypg(1)) * c2.cospg(1))) / c2.dyg(1);

        if (iyf <= 0.F) {
            iyg = 1;
            if (iyf < -0.1F) {
                ingrd = false;
            }
        } else if (iyf >= static_cast<float>(c2.myg(1) - 1)) {
            iyg = c2.myg(1) - 1;
            if (iyf > static_cast<float>(c2.myg(1)) - 0.9F) {
                ingrd = false;
            }
        } else {
            iyg = static_cast<int>(iyf) + 1;
        }
    } else {
        iyg = 1;
    }

    // determine region of surronding points with respect to computational point

    const int ixs = std::max(1, ixg - (nreg - 1) / 2);
    const int ixe = std::min(c2.mxg(1), ixg + (nreg - 1) / 2);

    const int iys = std::max(1, iyg - (nreg - 1) / 2);
    const int iye = std::min(c2.myg(1), iyg + (nreg - 1) / 2);

    // compute the mean depth and bottom spectrum in given region

    if (!ingrd) {
        return true;
    }

    int k = 0;
    float s = 0.F;

    for (int ix = ixs; ix <= ixe; ++ix) {
        for (int iy = iys; iy <= iye; ++iy) {
            const int ip = ix + (iy - 1) * c2.mxg(1);
            if (!eqreal(m, io, depth(ip), c2.excfld(1))) {
                k = k + 1;
                w.x(k) = static_cast<double>(
                    (c2.xpg(1) + ((c2.cospg(1) * static_cast<float>(ix - 1)) * c2.dxg(1))) -
                    ((c2.sinpg(1) * static_cast<float>(iy - 1)) * c2.dyg(1)));
                w.y(k) = static_cast<double>(
                    (c2.ypg(1) + ((c2.sinpg(1) * static_cast<float>(ix - 1)) * c2.dxg(1))) +
                    ((c2.cospg(1) * static_cast<float>(iy - 1)) * c2.dyg(1)));
                w.z(k) = static_cast<double>(depth(ip));
                s = static_cast<float>(static_cast<double>(s) + w.z(k));
            }
        }
    }

    if (k == 0) {
        bragg.dpmean(ic) = c2.excfld(1);
        return true;
    }
    bragg.dpmean(ic) = s / static_cast<float>(k);

    auto& fb = bragg.fb;
    if (w.filb) {
        const auto& botspc = bragg.botspc;
        for (int jk = 1; jk <= bragg.mkby; ++jk) {
            for (int ik = 1; ik <= bragg.mkbx; ++ik) {
                fb(ik, jk, ic) = botspc(ik, jk);
            }
        }
        return true;
    }

    // bi-linear fit
    fit2(w.x.data(), w.y.data(), w.z.data(), k, w.p0, w.p1, w.p2, ierr);
    if (ierr != 0) {
        return true;
    }

    auto& r = w.r;
    auto& c = w.c;
    k = 0;
    r.fill(0.);

    // compute modulation (small scale bathymetry)

    for (int ix = ixs; ix <= ixe; ++ix) {
        for (int iy = iys; iy <= iye; ++iy) {
            const int ip = ix + (iy - 1) * c2.mxg(1);
            if (!eqreal(m, io, depth(ip), c2.excfld(1))) {
                k = k + 1;
                r(ix - ixs + 1, iy - iys + 1) =
                    ((static_cast<double>(depth(ip)) - w.p0) - (w.p1 * w.x(k))) - (w.p2 * w.y(k));
            }
        }
    }

    double sum = 0.;
    for (int j = 1; j <= nreg; ++j) {
        for (int i = 1; i <= nreg; ++i) {
            sum = sum + (r(i, j) * r(i, j));
        }
    }
    const auto vard = static_cast<float>((sum / static_cast<double>(c3.pbrag(1))) /
                                         static_cast<double>(c3.pbrag(1)));

    // CMPLX(R) without KIND is a default (single precision) COMPLEX.
    for (int j = 1; j <= nreg; ++j) {
        for (int i = 1; i <= nreg; ++i) {
            c(i, j) = {static_cast<double>(static_cast<float>(r(i, j))), 0.};
        }
    }

    // compute amplitudes

    // use back transform to prevent normalization!
    cfft2b(io, nreg, nreg, nreg, c.data(), w.wsave.data(), w.lensav, w.work.data(), w.lenwrk, ierr);
    if (ierr != 0) {
        return false;
    }

    // compute bed elevation spectrum

    cshift(c, w.ish, 2, nreg);
    cshift(c, w.ish, 1, nreg);

    // ABS of a DOUBLE COMPLEX is cabs, which the shim serves as hypot.
    for (int j = 1; j <= nreg; ++j) {
        for (int i = 1; i <= nreg; ++i) {
            const double a = math::hypot(c(i, j).real(), c(i, j).imag());
            r(i, j) = static_cast<double>(0.5F) * (a * a);
        }
    }

    sum = 0.;
    for (int j = 1; j <= nreg; ++j) {
        for (int i = 1; i <= nreg; ++i) {
            sum = sum + r(i, j);
        }
    }
    const auto vars = static_cast<float>((sum * static_cast<double>(bragg.dkbx)) *
                                         static_cast<double>(bragg.dkby));

    // scale to get the correct variance

    if (vars != 0.F) {
        for (int j = 1; j <= nreg; ++j) {
            for (int i = 1; i <= nreg; ++i) {
                r(i, j) = (r(i, j) * static_cast<double>(vard)) / static_cast<double>(vars);
            }
        }
    }

    for (int j = 1; j <= nreg; ++j) {
        for (int i = 1; i <= nreg; ++i) {
            fb(i, j, ic) = static_cast<float>(r(i, j));
        }
    }
    return true;
}

}  // namespace

void swbrbot(model::Modules& m, fortran::Io& io) {
    const auto& c3 = m.swcomm3;
    const auto& c2 = m.swcomm2;
    const auto& g = m.m_genarr;
    const auto& grid = m.swangriddata;
    auto& bragg = m.swanbraggscat;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SWBRBOT");
    }

    Work w;

    // check if bottom spectrum is available

    w.filb = bragg.botspc.allocated();

    w.nreg = static_cast<int>(c3.pbrag(1));
    const int nreg = w.nreg;
    const int n = nreg * nreg;

    // allocate data for bi-linear fit

    w.x.allocate({n});
    w.y.allocate({n});
    w.z.allocate({n});

    // allocate and initialize mean depth and bed elevation spectrum

    int istat = 0;
    try {
        if (!bragg.dpmean.allocated()) {
            bragg.dpmean.allocate({c3.mcgrd});
        }
        if (!bragg.fb.allocated()) {
            bragg.fb.allocate({bragg.mkbx, bragg.mkby, c3.mcgrd});
        }
    } catch (const std::bad_alloc&) {
        istat = kAllocationFailure;
    }
    if (istat != 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,i6)")
            << "allocation problem: Bragg scattering data and return code is " << istat;
        msgerr(m, io, 4, msgstr.trimmed());
        return;
    }

    bragg.dpmean.fill(0.F);
    bragg.fb.fill(0.F);

    int ierr = 0;

    // do some preparation for FFT, if necessary

    if (!w.filb) {
        w.ish = nreg / 2 + fortran::mod(nreg, 2);

        bragg.dkbx = (((2.F * c3.pi) * 1.F) / c2.dxg(1)) / c3.pbrag(1);
        bragg.dkby = (((2.F * c3.pi) * 1.F) / c2.dyg(1)) / c3.pbrag(1);

        // allocate work arrays for FFT

        w.lenwrk = 2 * n;
        w.lensav = 2 * nreg + static_cast<int>(math::log(c3.pbrag(1)) / math::log(2.F)) + 4;
        w.lensav = 2 * w.lensav;

        w.r.allocate({nreg, nreg});
        w.c.allocate({nreg, nreg});

        w.work.allocate({w.lenwrk});
        w.wsave.allocate({w.lensav});

        // initialization FFT

        cfft2i(io, nreg, nreg, w.wsave.data(), w.lensav, ierr);
    }

    // IF ( IERR /= 0 ) GOTO 10, from CFFT2I: skip both grids.
    if (ierr == 0) {
        // compute mean depth and bed elevation spectrum in all active grid points

        // --- rectilinear / curvilinear computational grid

        for (int ixc = 1; ixc <= c3.mxc; ++ixc) {
            for (int iyc = 1; iyc <= c3.myc; ++iyc) {
                const int ic = g.kgrpnt(ixc, iyc);
                if (ic == 1) {
                    continue;
                }
                if (!point(m, io, w, ic, g.xcgrid(ixc, iyc), g.ycgrid(ixc, iyc), ierr)) {
                    break;
                }
            }
        }

        // --- unstructured computational grid

        for (int ic = 1; ic <= grid.nverts; ++ic) {
            if (!point(m, io, w, ic, grid.xcugrd(ic), grid.ycugrd(ic), ierr)) {
                break;
            }
        }
    }

    if (ierr != 0) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,i6)")
            << "something went wrong with the Fourier transform - return code is " << ierr;
        msgerr(m, io, 4, msgstr.trimmed());
        return;
    }
}

}  // namespace barracuda::swan
