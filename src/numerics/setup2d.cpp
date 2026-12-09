// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "numerics/setup2d.hpp"

#include <algorithm>
#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

void setup2d(model::Modules& m, fortran::Io& io, float* setup_, const float* xcgrid_,
             const float* ycgrid_, const float* wfrcx_, const float* wfrcy_, const int* kgrpnt_,
             const float* depth_, float* amat_, float* rhs_, float* jcta_) {
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int mcgrd = m.swcomm3.mcgrd;
    const float depmin = m.swcomm3.depmin;
    const int printf = m.ocpcomm4.printf;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 1> depth(depth_, {mcgrd});
    const fortran::ArrayView<float, 1> setup(setup_, {mcgrd});
    const fortran::ArrayView<const float, 1> wfrcx(wfrcx_, {mcgrd});
    const fortran::ArrayView<const float, 1> wfrcy(wfrcy_, {mcgrd});
    const fortran::ArrayView<float, 2> amat(amat_, {mcgrd, 9});
    const fortran::ArrayView<float, 1> rhs(rhs_, {mcgrd});
    const fortran::ArrayView<float, 4> jcta(jcta_, {mcgrd, 2, 2, 2});

    // The relaxation parameter: -1 bases it on the grid size.
    constexpr float relax = -1.F;

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SETUP2D");
    }

    int indx = 0;
    int indxb = 0;
    int indxl = 0;
    int indxlb = 0;
    int indxlu = 0;
    int indxr = 0;
    int indxrb = 0;
    int indxru = 0;
    int indxu = 0;
    float contrb = 0.F;
    float depf = 0.F;
    float fact = 0.F;
    float jac = 0.F;

    const auto wet = [&](int index) { return index > 1 && depth(index) > depmin; };

    // The contributions of the four fluxes to the matrix row of point INDX
    // are the same in every region; only the water depth in the flux point,
    // DEPF, differs: inside the domain it is the mean of the two depths, and
    // across a boundary the flux normal to it counts double.
    const auto right_flux = [&] {
        jac = (jcta(indx, 1, 1, 1) * jcta(indx, 1, 2, 2)) -
              (jcta(indx, 1, 1, 2) * jcta(indx, 1, 2, 1));
        if (jac != 0.F) {
            fact = -(depf / jac);
        } else {
            fact = 0.F;
        }
        contrb = fact * ((jcta(indx, 1, 1, 1) * jcta(indx, 1, 1, 1)) +
                         (jcta(indx, 1, 1, 2) * jcta(indx, 1, 1, 2)));
        amat(indx, 1) = amat(indx, 1) - contrb;
        amat(indx, 6) = amat(indx, 6) + contrb;
        contrb = fact * ((jcta(indx, 1, 1, 1) * jcta(indx, 1, 2, 1)) +
                         (jcta(indx, 1, 1, 2) * jcta(indx, 1, 2, 2)));
        amat(indx, 3) = amat(indx, 3) - (0.25F * contrb);
        amat(indx, 4) = amat(indx, 4) - (0.25F * contrb);
        amat(indx, 8) = amat(indx, 8) + (0.25F * contrb);
        amat(indx, 9) = amat(indx, 9) + (0.25F * contrb);
    };
    const auto left_flux = [&] {
        jac = (jcta(indxl, 1, 1, 1) * jcta(indxl, 1, 2, 2)) -
              (jcta(indxl, 1, 1, 2) * jcta(indxl, 1, 2, 1));
        if (jac != 0.F) {
            fact = -(depf / jac);
        } else {
            fact = 0.F;
        }
        contrb = -(fact * ((jcta(indxl, 1, 1, 1) * jcta(indxl, 1, 1, 1)) +
                           (jcta(indxl, 1, 1, 2) * jcta(indxl, 1, 1, 2))));
        amat(indx, 1) = amat(indx, 1) + contrb;
        amat(indx, 5) = amat(indx, 5) - contrb;
        contrb = -(fact * ((jcta(indxl, 1, 1, 1) * jcta(indxl, 1, 2, 1)) +
                           (jcta(indxl, 1, 1, 2) * jcta(indxl, 1, 2, 2))));
        amat(indx, 2) = amat(indx, 2) - (0.25F * contrb);
        amat(indx, 3) = amat(indx, 3) - (0.25F * contrb);
        amat(indx, 7) = amat(indx, 7) + (0.25F * contrb);
        amat(indx, 8) = amat(indx, 8) + (0.25F * contrb);
    };
    const auto upper_flux = [&] {
        jac = (jcta(indx, 2, 1, 1) * jcta(indx, 2, 2, 2)) -
              (jcta(indx, 2, 1, 2) * jcta(indx, 2, 2, 1));
        if (jac != 0.F) {
            fact = -(depf / jac);
        } else {
            fact = 0.F;
        }
        contrb = fact * ((jcta(indx, 2, 2, 1) * jcta(indx, 2, 2, 1)) +
                         (jcta(indx, 2, 2, 2) * jcta(indx, 2, 2, 2)));
        amat(indx, 1) = amat(indx, 1) - contrb;
        amat(indx, 8) = amat(indx, 8) + contrb;
        contrb = fact * ((jcta(indx, 2, 2, 1) * jcta(indx, 2, 1, 1)) +
                         (jcta(indx, 2, 2, 2) * jcta(indx, 2, 1, 2)));
        amat(indx, 5) = amat(indx, 5) - (0.25F * contrb);
        amat(indx, 6) = amat(indx, 6) + (0.25F * contrb);
        amat(indx, 7) = amat(indx, 7) - (0.25F * contrb);
        amat(indx, 9) = amat(indx, 9) + (0.25F * contrb);
    };
    const auto bottom_flux = [&] {
        jac = (jcta(indxb, 2, 1, 1) * jcta(indxb, 2, 2, 2)) -
              (jcta(indxb, 2, 1, 2) * jcta(indxb, 2, 2, 1));
        if (jac != 0.F) {
            fact = -(depf / jac);
        } else {
            fact = 0.F;
        }
        contrb = -(fact * ((jcta(indxb, 2, 2, 1) * jcta(indxb, 2, 2, 1)) +
                           (jcta(indxb, 2, 2, 2) * jcta(indxb, 2, 2, 2))));
        amat(indx, 1) = amat(indx, 1) + contrb;
        amat(indx, 3) = amat(indx, 3) - contrb;
        contrb = -(fact * ((jcta(indxb, 2, 2, 1) * jcta(indxb, 2, 1, 1)) +
                           (jcta(indxb, 2, 2, 2) * jcta(indxb, 2, 1, 2))));
        amat(indx, 2) = amat(indx, 2) - (0.25F * contrb);
        amat(indx, 4) = amat(indx, 4) + (0.25F * contrb);
        amat(indx, 5) = amat(indx, 5) - (0.25F * contrb);
        amat(indx, 6) = amat(indx, 6) + (0.25F * contrb);
    };
    // A row without a diagonal becomes the equation SETUP = 0.
    const auto identity_if_empty = [&] {
        if (amat(indx, 1) == 0.F) {
            for (int j = 1; j <= 9; ++j) {
                amat(indx, j) = 0.F;
            }
            amat(indx, 1) = 1.F;
            rhs(indx) = 0.F;
        }
    };

    // --- initialize some arrays

    std::fill_n(amat_, amat.size(), 0.F);
    std::fill_n(jcta_, jcta.size(), 0.F);
    std::fill_n(rhs_, rhs.size(), 0.F);

    // --- determine contravariant base vector a^(1) times Jacobian
    //     in point type 1

    for (int ix = 1; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, 1);
        if (indx > 1) {
            jcta(indx, 1, 1, 1) =
                0.5F * (((ycgrid(ix + 1, 2) + ycgrid(ix, 2)) - ycgrid(ix + 1, 1)) - ycgrid(ix, 1));
            jcta(indx, 1, 1, 2) =
                0.5F * (((xcgrid(ix + 1, 1) + xcgrid(ix, 1)) - xcgrid(ix + 1, 2)) - xcgrid(ix, 2));
        }
    }
    for (int iy = 2; iy <= myc - 1; ++iy) {
        for (int ix = 1; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, iy);
            if (indx > 1) {
                jcta(indx, 1, 1, 1) =
                    0.25F *
                    (((ycgrid(ix + 1, iy + 1) + ycgrid(ix, iy + 1)) - ycgrid(ix + 1, iy - 1)) -
                     ycgrid(ix, iy - 1));
                jcta(indx, 1, 1, 2) =
                    0.25F *
                    (((xcgrid(ix + 1, iy - 1) + xcgrid(ix, iy - 1)) - xcgrid(ix + 1, iy + 1)) -
                     xcgrid(ix, iy + 1));
            }
        }
    }
    for (int ix = 1; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, myc);
        if (indx > 1) {
            jcta(indx, 1, 1, 1) =
                0.5F * (((ycgrid(ix + 1, myc) + ycgrid(ix, myc)) - ycgrid(ix + 1, myc - 1)) -
                        ycgrid(ix, myc - 1));
            jcta(indx, 1, 1, 2) =
                0.5F * (((xcgrid(ix + 1, myc - 1) + xcgrid(ix, myc - 1)) - xcgrid(ix + 1, myc)) -
                        xcgrid(ix, myc));
        }
    }

    // --- determine contravariant base vector a^(1) times Jacobian
    //     in point type 2

    for (int iy = 1; iy <= myc - 1; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            indx = kgrpnt(ix, iy);
            if (indx > 1) {
                jcta(indx, 2, 1, 1) = ycgrid(ix, iy + 1) - ycgrid(ix, iy);
                jcta(indx, 2, 1, 2) = xcgrid(ix, iy) - xcgrid(ix, iy + 1);
            }
        }
    }

    // --- determine contravariant base vector a^(2) times Jacobian
    //     in point type 1

    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, iy);
            if (indx > 1) {
                jcta(indx, 1, 2, 1) = ycgrid(ix, iy) - ycgrid(ix + 1, iy);
                jcta(indx, 1, 2, 2) = xcgrid(ix + 1, iy) - xcgrid(ix, iy);
            }
        }
    }

    // --- determine contravariant base vector a^(2) times Jacobian
    //     in point type 2

    for (int iy = 1; iy <= myc - 1; ++iy) {
        indx = kgrpnt(1, iy);
        if (indx > 1) {
            jcta(indx, 2, 2, 1) =
                0.5F * (((ycgrid(1, iy + 1) + ycgrid(1, iy)) - ycgrid(2, iy + 1)) - ycgrid(2, iy));
            jcta(indx, 2, 2, 2) =
                0.5F * (((xcgrid(2, iy + 1) + xcgrid(2, iy)) - xcgrid(1, iy + 1)) - xcgrid(1, iy));
        }
        for (int ix = 2; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, iy);
            if (indx > 1) {
                jcta(indx, 2, 2, 1) =
                    0.25F *
                    (((ycgrid(ix - 1, iy + 1) + ycgrid(ix - 1, iy)) - ycgrid(ix + 1, iy + 1)) -
                     ycgrid(ix + 1, iy));
                jcta(indx, 2, 2, 2) =
                    0.25F *
                    (((xcgrid(ix + 1, iy + 1) + xcgrid(ix + 1, iy)) - xcgrid(ix - 1, iy + 1)) -
                     xcgrid(ix - 1, iy));
            }
        }
        indx = kgrpnt(mxc, iy);
        if (indx > 1) {
            jcta(indx, 2, 2, 1) =
                0.5F * (((ycgrid(mxc - 1, iy + 1) + ycgrid(mxc - 1, iy)) - ycgrid(mxc, iy + 1)) -
                        ycgrid(mxc, iy));
            jcta(indx, 2, 2, 2) =
                0.5F * (((xcgrid(mxc, iy + 1) + xcgrid(mxc, iy)) - xcgrid(mxc - 1, iy + 1)) -
                        xcgrid(mxc - 1, iy));
        }
    }

    // --- build right-hand side of the system of equations

    // --- interior domain
    for (int iy = 2; iy <= myc - 1; ++iy) {
        for (int ix = 2; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, iy);
            indxl = kgrpnt(ix - 1, iy);
            indxr = kgrpnt(ix + 1, iy);
            indxb = kgrpnt(ix, iy - 1);
            indxu = kgrpnt(ix, iy + 1);
            if (wet(indx)) {
                // --- contribution of right flux
                if (wet(indxr)) {
                    rhs(indx) = (rhs(indx) -
                                 ((0.5F * jcta(indx, 1, 1, 1)) * (wfrcx(indx) + wfrcx(indxr)))) -
                                ((0.5F * jcta(indx, 1, 1, 2)) * (wfrcy(indx) + wfrcy(indxr)));
                }
                // --- contribution of left flux
                if (wet(indxl)) {
                    rhs(indx) = (rhs(indx) +
                                 ((0.5F * jcta(indxl, 1, 1, 1)) * (wfrcx(indxl) + wfrcx(indx)))) +
                                ((0.5F * jcta(indxl, 1, 1, 2)) * (wfrcy(indxl) + wfrcy(indx)));
                }
                // --- contribution of upper flux
                if (wet(indxu)) {
                    rhs(indx) = (rhs(indx) -
                                 ((0.5F * jcta(indx, 2, 2, 1)) * (wfrcx(indx) + wfrcx(indxu)))) -
                                ((0.5F * jcta(indx, 2, 2, 2)) * (wfrcy(indx) + wfrcy(indxu)));
                }
                // --- contribution of bottom flux
                if (wet(indxb)) {
                    rhs(indx) = (rhs(indx) +
                                 ((0.5F * jcta(indxb, 2, 2, 1)) * (wfrcx(indxb) + wfrcx(indx)))) +
                                ((0.5F * jcta(indxb, 2, 2, 2)) * (wfrcy(indxb) + wfrcy(indx)));
                }
            }
        }
    }

    // --- lower boundary (IY=1)
    for (int ix = 2; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, 1);
        indxl = kgrpnt(ix - 1, 1);
        indxr = kgrpnt(ix + 1, 1);
        indxu = kgrpnt(ix, 2);
        if (wet(indx)) {
            // --- contribution of right flux
            if (wet(indxr)) {
                rhs(indx) =
                    (rhs(indx) - ((0.5F * jcta(indx, 1, 1, 1)) * (wfrcx(indx) + wfrcx(indxr)))) -
                    ((0.5F * jcta(indx, 1, 1, 2)) * (wfrcy(indx) + wfrcy(indxr)));
            }
            // --- contribution of left flux
            if (wet(indxl)) {
                rhs(indx) =
                    (rhs(indx) + ((0.5F * jcta(indxl, 1, 1, 1)) * (wfrcx(indxl) + wfrcx(indx)))) +
                    ((0.5F * jcta(indxl, 1, 1, 2)) * (wfrcy(indxl) + wfrcy(indx)));
            }
            // --- contribution of upper flux
            if (wet(indxu)) {
                rhs(indx) = (rhs(indx) - (jcta(indx, 2, 2, 1) * (wfrcx(indx) + wfrcx(indxu)))) -
                            (jcta(indx, 2, 2, 2) * (wfrcy(indx) + wfrcy(indxu)));
            }
        }
    }

    // --- upper boundary (IY=MYC)
    for (int ix = 2; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, myc);
        indxl = kgrpnt(ix - 1, myc);
        indxr = kgrpnt(ix + 1, myc);
        indxb = kgrpnt(ix, myc - 1);
        if (wet(indx)) {
            // --- contribution of right flux
            if (wet(indxr)) {
                rhs(indx) =
                    (rhs(indx) - ((0.5F * jcta(indx, 1, 1, 1)) * (wfrcx(indx) + wfrcx(indxr)))) -
                    ((0.5F * jcta(indx, 1, 1, 2)) * (wfrcy(indx) + wfrcy(indxr)));
            }
            // --- contribution of left flux
            if (wet(indxl)) {
                rhs(indx) =
                    (rhs(indx) + ((0.5F * jcta(indxl, 1, 1, 1)) * (wfrcx(indxl) + wfrcx(indx)))) +
                    ((0.5F * jcta(indxl, 1, 1, 2)) * (wfrcy(indxl) + wfrcy(indx)));
            }
            // --- contribution of bottom flux
            if (wet(indxb)) {
                rhs(indx) = (rhs(indx) + (jcta(indxb, 2, 2, 1) * (wfrcx(indxb) + wfrcx(indx)))) +
                            (jcta(indxb, 2, 2, 2) * (wfrcy(indxb) + wfrcy(indx)));
            }
        }
    }

    // --- left boundary (IX=1)
    for (int iy = 2; iy <= myc - 1; ++iy) {
        indx = kgrpnt(1, iy);
        indxr = kgrpnt(2, iy);
        indxb = kgrpnt(1, iy - 1);
        indxu = kgrpnt(1, iy + 1);
        if (wet(indx)) {
            // --- contribution of right flux
            if (wet(indxr)) {
                rhs(indx) = (rhs(indx) - (jcta(indx, 1, 1, 1) * (wfrcx(indx) + wfrcx(indxr)))) -
                            (jcta(indx, 1, 1, 2) * (wfrcy(indx) + wfrcy(indxr)));
            }
            // --- contribution of upper flux
            if (wet(indxu)) {
                rhs(indx) =
                    (rhs(indx) - ((0.5F * jcta(indx, 2, 2, 1)) * (wfrcx(indx) + wfrcx(indxu)))) -
                    ((0.5F * jcta(indx, 2, 2, 2)) * (wfrcy(indx) + wfrcy(indxu)));
            }
            // --- contribution of bottom flux
            if (wet(indxb)) {
                rhs(indx) =
                    (rhs(indx) + ((0.5F * jcta(indxb, 2, 2, 1)) * (wfrcx(indxb) + wfrcx(indx)))) +
                    ((0.5F * jcta(indxb, 2, 2, 2)) * (wfrcy(indxb) + wfrcy(indx)));
            }
        }
    }

    // --- right boundary (IX=MXC)
    for (int iy = 2; iy <= myc - 1; ++iy) {
        indx = kgrpnt(mxc, iy);
        indxl = kgrpnt(mxc - 1, iy);
        indxb = kgrpnt(mxc, iy - 1);
        indxu = kgrpnt(mxc, iy + 1);
        if (wet(indx)) {
            // --- contribution of left flux
            if (wet(indxl)) {
                rhs(indx) = (rhs(indx) + (jcta(indxl, 1, 1, 1) * (wfrcx(indxl) + wfrcx(indx)))) +
                            (jcta(indxl, 1, 1, 2) * (wfrcy(indxl) + wfrcy(indx)));
            }
            // --- contribution of upper flux
            if (wet(indxu)) {
                rhs(indx) =
                    (rhs(indx) - ((0.5F * jcta(indx, 2, 2, 1)) * (wfrcx(indx) + wfrcx(indxu)))) -
                    ((0.5F * jcta(indx, 2, 2, 2)) * (wfrcy(indx) + wfrcy(indxu)));
            }
            // --- contribution of bottom flux
            if (wet(indxb)) {
                rhs(indx) =
                    (rhs(indx) + ((0.5F * jcta(indxb, 2, 2, 1)) * (wfrcx(indxb) + wfrcx(indx)))) +
                    ((0.5F * jcta(indxb, 2, 2, 2)) * (wfrcy(indxb) + wfrcy(indx)));
            }
        }
    }

    // --- left-lower corner (IX=1,IY=1)
    indx = kgrpnt(1, 1);
    indxr = kgrpnt(2, 1);
    indxu = kgrpnt(1, 2);
    if (wet(indx)) {
        // --- contribution of right flux
        if (wet(indxr)) {
            rhs(indx) = (rhs(indx) - (jcta(indx, 1, 1, 1) * (wfrcx(indx) + wfrcx(indxr)))) -
                        (jcta(indx, 1, 1, 2) * (wfrcy(indx) + wfrcy(indxr)));
        }
        // --- contribution of upper flux
        if (wet(indxu)) {
            rhs(indx) = (rhs(indx) - (jcta(indx, 2, 2, 1) * (wfrcx(indx) + wfrcx(indxu)))) -
                        (jcta(indx, 2, 2, 2) * (wfrcy(indx) + wfrcy(indxu)));
        }
    }

    // --- right-lower corner (IX=MXC,IY=1)
    indx = kgrpnt(mxc, 1);
    indxl = kgrpnt(mxc - 1, 1);
    indxu = kgrpnt(mxc, 2);
    if (wet(indx)) {
        // --- contribution of left flux
        if (wet(indxl)) {
            rhs(indx) = (rhs(indx) + (jcta(indxl, 1, 1, 1) * (wfrcx(indxl) + wfrcx(indx)))) +
                        (jcta(indxl, 1, 1, 2) * (wfrcy(indxl) + wfrcy(indx)));
        }
        // --- contribution of upper flux
        if (wet(indxu)) {
            rhs(indx) = (rhs(indx) - (jcta(indx, 2, 2, 1) * (wfrcx(indx) + wfrcx(indxu)))) -
                        (jcta(indx, 2, 2, 2) * (wfrcy(indx) + wfrcy(indxu)));
        }
    }

    // --- left-upper corner (IX=1,IY=MYC)
    indx = kgrpnt(1, myc);
    indxr = kgrpnt(2, myc);
    indxb = kgrpnt(1, myc - 1);
    if (wet(indx)) {
        // --- contribution of right flux
        if (wet(indxr)) {
            rhs(indx) = (rhs(indx) - (jcta(indx, 1, 1, 1) * (wfrcx(indx) + wfrcx(indxr)))) -
                        (jcta(indx, 1, 1, 2) * (wfrcy(indx) + wfrcy(indxr)));
        }
        // --- contribution of bottom flux
        if (wet(indxb)) {
            rhs(indx) = (rhs(indx) + (jcta(indxb, 2, 2, 1) * (wfrcx(indxb) + wfrcx(indx)))) +
                        (jcta(indxb, 2, 2, 2) * (wfrcy(indxb) + wfrcy(indx)));
        }
    }

    // --- right-upper corner (IX=MXC,IY=MYC)
    indx = kgrpnt(mxc, myc);
    indxl = kgrpnt(mxc - 1, myc);
    indxb = kgrpnt(mxc, myc - 1);
    if (wet(indx)) {
        // --- contribution of left flux
        if (wet(indxl)) {
            rhs(indx) = (rhs(indx) + (jcta(indxl, 1, 1, 1) * (wfrcx(indxl) + wfrcx(indx)))) +
                        (jcta(indxl, 1, 1, 2) * (wfrcy(indxl) + wfrcy(indx)));
        }
        // --- contribution of bottom flux
        if (wet(indxb)) {
            rhs(indx) = (rhs(indx) + (jcta(indxb, 2, 2, 1) * (wfrcx(indxb) + wfrcx(indx)))) +
                        (jcta(indxb, 2, 2, 2) * (wfrcy(indxb) + wfrcy(indx)));
        }
    }

    // --- build the matrix of the linear system

    // --- interior domain
    for (int iy = 2; iy <= myc - 1; ++iy) {
        for (int ix = 2; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, iy);
            indxl = kgrpnt(ix - 1, iy);
            indxr = kgrpnt(ix + 1, iy);
            indxb = kgrpnt(ix, iy - 1);
            indxu = kgrpnt(ix, iy + 1);
            if (wet(indx)) {
                if (wet(indxr)) {
                    depf = 0.5F * (depth(indx) + depth(indxr));
                    right_flux();
                }
                if (wet(indxl)) {
                    depf = 0.5F * (depth(indxl) + depth(indx));
                    left_flux();
                }
                if (wet(indxu)) {
                    depf = 0.5F * (depth(indx) + depth(indxu));
                    upper_flux();
                }
                if (wet(indxb)) {
                    depf = 0.5F * (depth(indxb) + depth(indx));
                    bottom_flux();
                }
            }
            identity_if_empty();
        }
    }

    // --- lower boundary (IY=1)
    for (int ix = 2; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, 1);
        indxl = kgrpnt(ix - 1, 1);
        indxr = kgrpnt(ix + 1, 1);
        indxu = kgrpnt(ix, 2);
        if (wet(indx)) {
            if (wet(indxr)) {
                depf = 0.5F * (depth(indx) + depth(indxr));
                right_flux();
            }
            if (wet(indxl)) {
                depf = 0.5F * (depth(indxl) + depth(indx));
                left_flux();
            }
            if (wet(indxu)) {
                depf = depth(indx) + depth(indxu);
                upper_flux();
            }
            amat(indx, 5) = amat(indx, 5) + (2.F * amat(indx, 2));
            amat(indx, 7) = amat(indx, 7) - amat(indx, 2);
            amat(indx, 2) = 0.F;
            amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 3));
            amat(indx, 8) = amat(indx, 8) - amat(indx, 3);
            amat(indx, 3) = 0.F;
            amat(indx, 6) = amat(indx, 6) + (2.F * amat(indx, 4));
            amat(indx, 9) = amat(indx, 9) - amat(indx, 4);
            amat(indx, 4) = 0.F;
        }
        identity_if_empty();
    }

    // --- upper boundary (IY=MYC)
    for (int ix = 2; ix <= mxc - 1; ++ix) {
        indx = kgrpnt(ix, myc);
        indxl = kgrpnt(ix - 1, myc);
        indxr = kgrpnt(ix + 1, myc);
        indxb = kgrpnt(ix, myc - 1);
        if (wet(indx)) {
            if (wet(indxr)) {
                depf = 0.5F * (depth(indx) + depth(indxr));
                right_flux();
            }
            if (wet(indxl)) {
                depf = 0.5F * (depth(indxl) + depth(indx));
                left_flux();
            }
            if (wet(indxb)) {
                depf = depth(indxb) + depth(indx);
                bottom_flux();
            }
            amat(indx, 5) = amat(indx, 5) + (2.F * amat(indx, 7));
            amat(indx, 2) = amat(indx, 2) - amat(indx, 7);
            amat(indx, 7) = 0.F;
            amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 8));
            amat(indx, 3) = amat(indx, 3) - amat(indx, 8);
            amat(indx, 8) = 0.F;
            amat(indx, 6) = amat(indx, 6) + (2.F * amat(indx, 9));
            amat(indx, 4) = amat(indx, 4) - amat(indx, 9);
            amat(indx, 9) = 0.F;
        }
        identity_if_empty();
    }

    // --- left boundary (IX=1)
    for (int iy = 2; iy <= myc - 1; ++iy) {
        indx = kgrpnt(1, iy);
        indxr = kgrpnt(2, iy);
        indxb = kgrpnt(1, iy - 1);
        indxu = kgrpnt(1, iy + 1);
        if (wet(indx)) {
            if (wet(indxr)) {
                depf = depth(indx) + depth(indxr);
                right_flux();
            }
            if (wet(indxu)) {
                depf = 0.5F * (depth(indx) + depth(indxu));
                upper_flux();
            }
            if (wet(indxb)) {
                depf = 0.5F * (depth(indxb) + depth(indx));
                bottom_flux();
            }
            amat(indx, 3) = amat(indx, 3) + (2.F * amat(indx, 2));
            amat(indx, 4) = amat(indx, 4) - amat(indx, 2);
            amat(indx, 2) = 0.F;
            amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 5));
            amat(indx, 6) = amat(indx, 6) - amat(indx, 5);
            amat(indx, 5) = 0.F;
            amat(indx, 8) = amat(indx, 8) + (2.F * amat(indx, 7));
            amat(indx, 9) = amat(indx, 9) - amat(indx, 7);
            amat(indx, 7) = 0.F;
        }
        identity_if_empty();
    }

    // --- right boundary (IX=MXC)
    for (int iy = 2; iy <= myc - 1; ++iy) {
        indx = kgrpnt(mxc, iy);
        indxl = kgrpnt(mxc - 1, iy);
        indxb = kgrpnt(mxc, iy - 1);
        indxu = kgrpnt(mxc, iy + 1);
        if (wet(indx)) {
            if (wet(indxl)) {
                depf = depth(indxl) + depth(indx);
                left_flux();
            }
            if (wet(indxu)) {
                depf = 0.5F * (depth(indx) + depth(indxu));
                upper_flux();
            }
            if (wet(indxb)) {
                depf = 0.5F * (depth(indxb) + depth(indx));
                bottom_flux();
            }
            amat(indx, 3) = amat(indx, 3) + (2.F * amat(indx, 4));
            amat(indx, 2) = amat(indx, 2) - amat(indx, 4);
            amat(indx, 4) = 0.F;
            amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 6));
            amat(indx, 5) = amat(indx, 5) - amat(indx, 6);
            amat(indx, 6) = 0.F;
            amat(indx, 8) = amat(indx, 8) + (2.F * amat(indx, 9));
            amat(indx, 7) = amat(indx, 7) - amat(indx, 9);
            amat(indx, 9) = 0.F;
        }
        identity_if_empty();
    }

    // --- left-lower corner (IX=1,IY=1)
    indx = kgrpnt(1, 1);
    indxr = kgrpnt(2, 1);
    indxu = kgrpnt(1, 2);
    if (wet(indx)) {
        if (wet(indxr)) {
            depf = depth(indx) + depth(indxr);
            right_flux();
        }
        if (wet(indxu)) {
            depf = depth(indx) + depth(indxu);
            upper_flux();
        }
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 3));
        amat(indx, 8) = amat(indx, 8) - amat(indx, 3);
        amat(indx, 3) = 0.F;
        amat(indx, 6) = amat(indx, 6) + (2.F * amat(indx, 4));
        amat(indx, 9) = amat(indx, 9) - amat(indx, 4);
        amat(indx, 4) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 5));
        amat(indx, 6) = amat(indx, 6) - amat(indx, 5);
        amat(indx, 5) = 0.F;
        amat(indx, 8) = amat(indx, 8) + (2.F * amat(indx, 7));
        amat(indx, 9) = amat(indx, 9) - amat(indx, 7);
        amat(indx, 7) = 0.F;
    }
    identity_if_empty();

    // --- right-lower corner (IX=MXC,IY=1)
    indx = kgrpnt(mxc, 1);
    indxl = kgrpnt(mxc - 1, 1);
    indxu = kgrpnt(mxc, 2);
    if (wet(indx)) {
        if (wet(indxl)) {
            depf = depth(indxl) + depth(indx);
            left_flux();
        }
        if (wet(indxu)) {
            depf = depth(indx) + depth(indxu);
            upper_flux();
        }
        amat(indx, 5) = amat(indx, 5) + (2.F * amat(indx, 2));
        amat(indx, 7) = amat(indx, 7) - amat(indx, 2);
        amat(indx, 2) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 3));
        amat(indx, 8) = amat(indx, 8) - amat(indx, 3);
        amat(indx, 3) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 6));
        amat(indx, 5) = amat(indx, 5) - amat(indx, 6);
        amat(indx, 6) = 0.F;
        amat(indx, 8) = amat(indx, 8) + (2.F * amat(indx, 9));
        amat(indx, 7) = amat(indx, 7) - amat(indx, 9);
        amat(indx, 9) = 0.F;
    }
    identity_if_empty();

    // --- left-upper corner (IX=1,IY=MYC)
    indx = kgrpnt(1, myc);
    indxr = kgrpnt(2, myc);
    indxb = kgrpnt(1, myc - 1);
    if (wet(indx)) {
        if (wet(indxr)) {
            depf = depth(indx) + depth(indxr);
            right_flux();
        }
        if (wet(indxb)) {
            depf = depth(indxb) + depth(indx);
            bottom_flux();
        }
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 8));
        amat(indx, 3) = amat(indx, 3) - amat(indx, 8);
        amat(indx, 8) = 0.F;
        amat(indx, 6) = amat(indx, 6) + (2.F * amat(indx, 9));
        amat(indx, 4) = amat(indx, 4) - amat(indx, 9);
        amat(indx, 9) = 0.F;
        amat(indx, 3) = amat(indx, 3) + (2.F * amat(indx, 2));
        amat(indx, 4) = amat(indx, 4) - amat(indx, 2);
        amat(indx, 2) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 5));
        amat(indx, 6) = amat(indx, 6) - amat(indx, 5);
        amat(indx, 5) = 0.F;
    }
    identity_if_empty();

    // --- right-upper corner (IX=MXC,IY=MYC)
    indx = kgrpnt(mxc, myc);
    indxl = kgrpnt(mxc - 1, myc);
    indxb = kgrpnt(mxc, myc - 1);
    if (wet(indx)) {
        if (wet(indxl)) {
            depf = depth(indxl) + depth(indx);
            left_flux();
        }
        if (wet(indxb)) {
            depf = depth(indxb) + depth(indx);
            bottom_flux();
        }
        amat(indx, 5) = amat(indx, 5) + (2.F * amat(indx, 7));
        amat(indx, 2) = amat(indx, 2) - amat(indx, 7);
        amat(indx, 7) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 8));
        amat(indx, 3) = amat(indx, 3) - amat(indx, 8);
        amat(indx, 8) = 0.F;
        amat(indx, 3) = amat(indx, 3) + (2.F * amat(indx, 4));
        amat(indx, 2) = amat(indx, 2) - amat(indx, 4);
        amat(indx, 4) = 0.F;
        amat(indx, 1) = amat(indx, 1) + (2.F * amat(indx, 6));
        amat(indx, 5) = amat(indx, 5) - amat(indx, 6);
        amat(indx, 6) = 0.F;
    }
    identity_if_empty();

    // --- in case of nesting put Dirichlet boundary condition

    if (m.swcomm3.lsetup == 2) {
        const auto dirichlet = [&](int ix, int iy) {
            indx = kgrpnt(ix, iy);
            for (int j = 1; j <= 9; ++j) {
                amat(indx, j) = 0.F;
            }
            amat(indx, 1) = 1.F;
            if (wet(indx)) {
                rhs(indx) = setup(indx);
            } else {
                rhs(indx) = 0.F;
            }
        };
        // --- left and right boundaries: DO IX = 1, MXC, MXC-1
        for (int iy = 1; iy <= myc; ++iy) {
            for (int ix = 1; ix <= mxc; ix += mxc - 1) {
                dirichlet(ix, iy);
            }
        }
        // --- lower and upper boundaries: DO IY = 1, MYC, MYC-1
        for (int iy = 1; iy <= myc; iy += myc - 1) {
            for (int ix = 1; ix <= mxc; ++ix) {
                dirichlet(ix, iy);
            }
        }
    }

    // --- set parameters for the solver

    const float reps = m.swcomm3.pnums(23);
    const int iamout = static_cast<int>(m.swcomm3.pnums(24));
    const int maxit = static_cast<int>(m.swcomm3.pnums(25));

    m.swcomm3.csetup = true;

    // --- determine relaxation factor

    float rhov = 0.F;
    float xomeg = 0.F;
    if constexpr (relax == -1.F) {
        if (mcgrd < 100) {
            rhov = 1.F - (1.F / static_cast<float>(mcgrd));
        } else if (mcgrd < 1000) {
            rhov = 1.F - (3.F / static_cast<float>(mcgrd));
        } else {
            rhov = 1.F - (10.F / static_cast<float>(mcgrd));
        }
        xomeg = 2.F / (1.F + math::sqrt(1.F - (rhov * rhov)));
    } else {
        xomeg = relax;
    }

    int it = 0;
    int iconv = 0;
    float resm = 1.F;
    float xom = 1.F;

    int ii = 0;
    int ixinf = 0;
    int iyinf = 0;
    float res = 0.F;
    float resmi = 0.F;
    float resmo = 0.F;
    float resm0 = 0.F;
    float setpi = 0.F;
    float xl = 0.F;

    // The relaxation of point INDX at (ix, iy), once SETPI holds the
    // residual of its equation, is the same in every region.
    const auto relax_point = [&](int ix, int iy) {
        setpi = ((xom * setpi) / amat(indx, 1)) + ((1.F - xom) * setup(indx));

        res = std::abs(setup(indx) - setpi);
        if (res > resm) {
            resm = res;
            ixinf = ix;
            iyinf = iy;
        }
        setup(indx) = setpi;
    };

    // --- solve the system of equations: the loop of label 10

    while (iconv == 0 && it < maxit) {
        it = it + 1;
        iconv = 1;

        resmo = resm;
        resm = 0.F;
        ixinf = 0;
        iyinf = 0;

        // --- interior domain
        for (int iy = 2; iy <= myc - 1; ++iy) {
            for (int ix = 2; ix <= mxc - 1; ++ix) {
                indx = kgrpnt(ix, iy);
                indxl = kgrpnt(ix - 1, iy);
                indxr = kgrpnt(ix + 1, iy);
                indxb = kgrpnt(ix, iy - 1);
                indxu = kgrpnt(ix, iy + 1);
                indxlb = kgrpnt(ix - 1, iy - 1);
                indxrb = kgrpnt(ix + 1, iy - 1);
                indxlu = kgrpnt(ix - 1, iy + 1);
                indxru = kgrpnt(ix + 1, iy + 1);

                setpi = (((((((rhs(indx) - (amat(indx, 2) * setup(indxlb))) -
                              (amat(indx, 3) * setup(indxb))) -
                             (amat(indx, 4) * setup(indxrb))) -
                            (amat(indx, 5) * setup(indxl))) -
                           (amat(indx, 6) * setup(indxr))) -
                          (amat(indx, 7) * setup(indxlu))) -
                         (amat(indx, 8) * setup(indxu))) -
                        (amat(indx, 9) * setup(indxru));
                relax_point(ix, iy);
            }
        }

        // --- lower boundary (IY=1)
        for (int ix = 2; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, 1);
            indxl = kgrpnt(ix - 1, 1);
            indxr = kgrpnt(ix + 1, 1);
            indxu = kgrpnt(ix, 2);
            indxlu = kgrpnt(ix - 1, 2);
            indxru = kgrpnt(ix + 1, 2);

            setpi =
                ((((rhs(indx) - (amat(indx, 5) * setup(indxl))) - (amat(indx, 6) * setup(indxr))) -
                  (amat(indx, 7) * setup(indxlu))) -
                 (amat(indx, 8) * setup(indxu))) -
                (amat(indx, 9) * setup(indxru));
            relax_point(ix, 1);
        }

        // --- upper boundary (IY=MYC)
        for (int ix = 2; ix <= mxc - 1; ++ix) {
            indx = kgrpnt(ix, myc);
            indxl = kgrpnt(ix - 1, myc);
            indxr = kgrpnt(ix + 1, myc);
            indxb = kgrpnt(ix, myc - 1);
            indxlb = kgrpnt(ix - 1, myc - 1);
            indxrb = kgrpnt(ix + 1, myc - 1);

            setpi =
                ((((rhs(indx) - (amat(indx, 2) * setup(indxlb))) - (amat(indx, 3) * setup(indxb))) -
                  (amat(indx, 4) * setup(indxrb))) -
                 (amat(indx, 5) * setup(indxl))) -
                (amat(indx, 6) * setup(indxr));
            relax_point(ix, myc);
        }

        // --- left boundary (IX=1)
        for (int iy = 2; iy <= myc - 1; ++iy) {
            indx = kgrpnt(1, iy);
            indxr = kgrpnt(2, iy);
            indxb = kgrpnt(1, iy - 1);
            indxu = kgrpnt(1, iy + 1);
            indxrb = kgrpnt(2, iy - 1);
            indxru = kgrpnt(2, iy + 1);

            setpi =
                ((((rhs(indx) - (amat(indx, 3) * setup(indxb))) - (amat(indx, 4) * setup(indxrb))) -
                  (amat(indx, 6) * setup(indxr))) -
                 (amat(indx, 8) * setup(indxu))) -
                (amat(indx, 9) * setup(indxru));
            relax_point(1, iy);
        }

        // --- right boundary (IX=MXC)
        for (int iy = 2; iy <= myc - 1; ++iy) {
            indx = kgrpnt(mxc, iy);
            indxl = kgrpnt(mxc - 1, iy);
            indxb = kgrpnt(mxc, iy - 1);
            indxu = kgrpnt(mxc, iy + 1);
            indxlb = kgrpnt(mxc - 1, iy - 1);
            indxlu = kgrpnt(mxc - 1, iy + 1);

            setpi =
                ((((rhs(indx) - (amat(indx, 2) * setup(indxlb))) - (amat(indx, 3) * setup(indxb))) -
                  (amat(indx, 5) * setup(indxl))) -
                 (amat(indx, 7) * setup(indxlu))) -
                (amat(indx, 8) * setup(indxu));
            relax_point(mxc, iy);
        }

        // --- left-lower corner (IX=1,IY=1)
        indx = kgrpnt(1, 1);
        indxr = kgrpnt(2, 1);
        indxu = kgrpnt(1, 2);
        indxru = kgrpnt(2, 2);

        setpi = ((rhs(indx) - (amat(indx, 6) * setup(indxr))) - (amat(indx, 8) * setup(indxu))) -
                (amat(indx, 9) * setup(indxru));
        relax_point(1, 1);

        // --- right-lower corner (IX=MXC,IY=1)
        indx = kgrpnt(mxc, 1);
        indxl = kgrpnt(mxc - 1, 1);
        indxu = kgrpnt(mxc, 2);
        indxlu = kgrpnt(mxc - 1, 2);

        setpi = ((rhs(indx) - (amat(indx, 5) * setup(indxl))) - (amat(indx, 7) * setup(indxlu))) -
                (amat(indx, 8) * setup(indxu));
        relax_point(mxc, 1);

        // --- left-upper corner (IX=1,IY=MYC)
        indx = kgrpnt(1, myc);
        indxr = kgrpnt(2, myc);
        indxb = kgrpnt(1, myc - 1);
        indxrb = kgrpnt(2, myc - 1);

        setpi = ((rhs(indx) - (amat(indx, 3) * setup(indxb))) - (amat(indx, 4) * setup(indxrb))) -
                (amat(indx, 6) * setup(indxr));
        relax_point(1, myc);

        // --- right-upper corner (IX=MXC,IY=MYC)
        indx = kgrpnt(mxc, myc);
        indxl = kgrpnt(mxc - 1, myc);
        indxb = kgrpnt(mxc, myc - 1);
        indxlb = kgrpnt(mxc - 1, myc - 1);

        setpi = ((rhs(indx) - (amat(indx, 2) * setup(indxlb))) - (amat(indx, 3) * setup(indxb))) -
                (amat(indx, 5) * setup(indxl));
        relax_point(mxc, myc);

        if (resm > 1.E8F) {
            // Divergence: GOTO 10 with IT past MAXIT ends the iteration.
            it = maxit + 1;
            iconv = 0;
            continue;
        }
        if (iamout == 2) {
            io.write(printf, "(A,I3,A,E12.6,A,I3,A,I3,A)")
                << " ++ SETUP2D: iter = " << it << "    res = " << resm << " in (IX,IY) = ("
                << ixinf << "," << iyinf << ")";
        }
        if (iamout == 3 && it == 1) {
            resm0 = resm;
        }

        if (resm > reps) {
            if (xom != 1.F) {
                ii = ii + 1;
                if (ii == 0) {
                    resmi = resm;
                }
                if (ii > 0 && resm > ((10.F * resmi) * fortran::powi(xomeg - 1.F, ii))) {
                    xom = 1.F;
                }
            } else {
                xl = resm / resmo;
                if (xl > ((0.9F * rhov) * rhov)) {
                    xom = xomeg;
                    ii = -10;
                }
            }
            iconv = 0;
        }
    }

    // --- investigate the reason to stop

    if (iconv == 0) {
        m.swcomm3.csetup = false;
        if (resm > 1.E8F) {
            std::fill_n(setup_, setup.size(), 0.F);
        }
    }
    if (iconv == 0 && iamout >= 1) {
        io.write(printf, "(A)") << " ++ SETUP2D: no convergence for 2D Poisson equation";
        io.write(printf, "(A,I4)") << "             total number of iterations       = " << it;
        io.write(printf, "(A,E12.6)") << "             inf-norm of the residual         = " << resm;
        io.write(printf, "(A,E12.6)") << "             required accuracy                = " << reps;
    } else if (iamout == 3) {
        io.write(printf, "(A,E12.6)")
            << " ++ SETUP2D: inf-norm of the initial residual = " << resm0;
        io.write(printf, "(A,I4)") << "             total number of iterations       = " << it;
        io.write(printf, "(A,E12.6)") << "             inf-norm of the residual         = " << resm;
    }
}

}  // namespace barracuda::swan
