// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom4.f.

#include "physics/swintfxnl.hpp"

#include "fortran/array.hpp"
#include "physics/m_xnldata.hpp"

namespace barracuda::swan {

void swintfxnl(model::Modules& m, fortran::Io& io, const float* aswan_, const float* sigma_,
               const float* dir_, int ndir, int nsig, int ngrid, const float* depth_, int iqtype,
               float* snl_, const int* kcgrd_, int icmax, int& ierror) {
    const fortran::ArrayView<const float, 3> aswan(aswan_, {ndir, nsig, ngrid});
    const fortran::ArrayView<const float, 2> dir(dir_, {ndir, 6});
    const fortran::ArrayView<const float, 1> depth(depth_, {ngrid});
    const fortran::ArrayView<float, 3> snl(snl_, {ndir, nsig, ngrid});
    const fortran::ArrayView<const int, 1> kcgrd(kcgrd_, {icmax});

    // The spectrum, the transfer rate and the diagonal term, in the order
    // of indices of the QUAD system, and the directions in radians.
    fortran::Array<float, 2> aquad({nsig, ndir});
    fortran::Array<float, 2> xnl({nsig, ndir});
    fortran::Array<float, 2> diag({nsig, ndir});
    fortran::Array<float, 1> dirr({ndir});

    ierror = 0;

    const int igrid = kcgrd(1);
    for (int idir = 1; idir <= ndir; ++idir) {
        dirr(idir) = dir(idir, 1);
    }

    for (int isig = 1; isig <= nsig; ++isig) {
        for (int idir = 1; idir <= ndir; ++idir) {
            snl(idir, isig, igrid) = 0.F;
        }
    }
    diag.fill(0.F);

    if (iqtype != 51 && iqtype != 52 && iqtype != 53) {
        ierror = 1;
        return;
    }

    for (int isig = 1; isig <= nsig; ++isig) {
        for (int idir = 1; idir <= ndir; ++idir) {
            aquad(isig, idir) = aswan(idir, isig, igrid);
        }
    }

    // IQUAD 1: deep water; 2: deep water with WAM depth scaling; 3: finite
    // depth.
    const int iquad = iqtype - 50;

    xnl.fill(0.F);
    diag.fill(0.F);
    xnl_main(m, io, aquad.data(), sigma_, dirr.data(), nsig, ndir, depth(igrid), iquad, xnl.data(),
             diag.data(), m.m_parall.inode, ierror);

    if (ierror != 0) {
        return;
    }

    for (int isig = 1; isig <= nsig; ++isig) {
        for (int idir = 1; idir <= ndir; ++idir) {
            snl(idir, isig, igrid) = xnl(isig, idir);
        }
    }
}

}  // namespace barracuda::swan
