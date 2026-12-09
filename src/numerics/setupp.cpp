// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom1.ftn.

#include "numerics/setupp.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "grid/txpbla.hpp"
#include "kinematics/kscip1.hpp"
#include "numerics/setup2d.hpp"
#include "service/intstr.hpp"

namespace barracuda::swan {

void setupp(model::Modules& m, fortran::Io& io, const int* kgrpnt_, int mstpda, float* setpda_,
            const float* ac2_, float* dep2_, const float* depsav_, float* setup2_,
            const float* xcgrid_, const float* ycgrid_, const float* spcsig_,
            const float* spcdir_) {
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int mcgrd = m.swcomm3.mcgrd;
    const int msc = m.swcomm3.msc;
    const int mdc = m.swcomm3.mdc;
    const float depmin = m.swcomm3.depmin;
    const float ddir = m.swcomm3.ddir;
    const float frintf = m.swcomm3.frintf;
    const float cospc = m.swcomm3.cospc;
    const float sinpc = m.swcomm3.sinpc;
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});
    const fortran::ArrayView<float, 2> setpda(setpda_, {mcgrd, mstpda});
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, mcgrd});
    const fortran::ArrayView<float, 1> dep2(dep2_, {mcgrd});
    const fortran::ArrayView<const float, 1> depsav(depsav_, {mcgrd});
    const fortran::ArrayView<float, 1> setup2(setup2_, {mcgrd});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 1> spcsig(spcsig_, {msc});
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});

    static int ient = 0;
    strace(m, io, ient, "SETUPP");

    float depmax = 0.F;
    int idxmax = 0;

    // --- initializing SETPDA array
    std::fill_n(setpda.data(), setpda.size(), 0.F);

    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const int indx = kgrpnt(ix, iy);
            if (indx > 1) {
                if (dep2(indx) > depmin) {
                    // --- seek deepest point
                    if (depsav(indx) > depmax) {
                        depmax = depsav(indx);
                        idxmax = indx;
                    }

                    // --- compute radiation stress components RSXX, RSXY and RSYY
                    float rsxx = 0.F;
                    float rsxy = 0.F;
                    float rsyy = 0.F;
                    const float deploc = dep2(indx);
                    for (int is = 1; is <= msc; ++is) {
                        const float sig = spcsig(is);
                        float k = 0.F;
                        float cg = 0.F;
                        float n = 0.F;
                        float nd = 0.F;
                        kscip1(m, io, 1, &sig, deploc, &k, &cg, &n, &nd);
                        const float ck = cg * k;
                        for (int id = 1; id <= mdc; ++id) {
                            const float eloc = sig * ac2(id, is, indx);
                            // SPCDIR(ID,4:6) are cos(Theta)**2, sin(Theta)cos(Theta)
                            // and sin(Theta)**2.
                            rsxx = rsxx + ((((ck * spcdir(id, 4)) + ck) - (sig / 2.F)) * eloc);
                            rsxy = rsxy + ((ck * spcdir(id, 5)) * eloc);
                            rsyy = rsyy + ((((ck * spcdir(id, 6)) + ck) - (sig / 2.F)) * eloc);
                        }
                    }

                    // --- store radiation stress components in array SETPDA
                    if (m.swcomm3.oned) {
                        // transform to computational direction
                        setpda(indx, 3) =
                            (ddir * frintf) * ((((cospc * rsxx) + (sinpc * rsxy)) * cospc) +
                                               (((cospc * rsxy) + (sinpc * rsyy)) * sinpc));
                    } else {
                        setpda(indx, 3) = (rsxx * ddir) * frintf;
                        setpda(indx, 4) = (rsxy * ddir) * frintf;
                        setpda(indx, 5) = (rsyy * ddir) * frintf;
                    }
                }
            }
        }
    }

    if (m.swcomm3.oned) {
        // *** compute on the basis of the radiation stresses the setup ***
        for (int iy = 1; iy <= myc; ++iy) {
            // *** boundary condition ***
            setup2(kgrpnt(1, iy)) = 0.F;
            for (int ix = 1; ix <= mxc - 1; ++ix) {
                const int indx = kgrpnt(ix, iy);
                const int indxr = kgrpnt(ix + 1, iy);
                const float dp1 = dep2(indx);
                const float dp2 = dep2(indxr);
                if (indx > 1 && dp1 > depmin && indxr > 1 && dp2 > depmin) {
                    const float eta1 = setup2(indx);
                    const float sxx1 = setpda(indx, 3);
                    const float sxx2 = setpda(indxr, 3);
                    const float eta2 = eta1 + ((sxx1 - sxx2) / (0.5F * (dp2 + dp1)));
                    setup2(indxr) = eta2;
                } else {
                    setup2(indxr) = 0.F;
                }
            }
        }
    } else {
        // --- compute forces by taking derivative of radiation stress
        for (int iy = 1; iy <= myc; ++iy) {
            for (int ix = 1; ix <= mxc; ++ix) {
                const int indx = kgrpnt(ix, iy);
                const float deploc = dep2(indx);
                if (indx > 1 && deploc > depmin) {
                    int ixlo = 0;
                    int ixup = 0;
                    if (ix == 1) {
                        ixlo = 1;
                        ixup = 2;
                    } else if (ix == mxc) {
                        ixlo = mxc - 1;
                        ixup = mxc;
                    } else {
                        ixlo = ix - 1;
                        ixup = ix + 1;
                    }
                    if (dep2(kgrpnt(ixlo, iy)) <= depmin) {
                        ixlo = ix;
                    }
                    if (dep2(kgrpnt(ixup, iy)) <= depmin) {
                        ixup = ix;
                    }
                    const int indxl = kgrpnt(ixlo, iy);
                    const int indxr = kgrpnt(ixup, iy);
                    float rrdi = 0.F;
                    if (ixlo == ixup) {
                        rrdi = 1.E-20F;
                    } else {
                        rrdi = 1.F / static_cast<float>(ixup - ixlo);
                    }
                    int iylo = 0;
                    int iyup = 0;
                    if (iy == 1) {
                        iylo = 1;
                        iyup = 2;
                    } else if (iy == myc) {
                        iylo = myc - 1;
                        iyup = myc;
                    } else {
                        iylo = iy - 1;
                        iyup = iy + 1;
                    }
                    if (dep2(kgrpnt(ix, iylo)) <= depmin) {
                        iylo = iy;
                    }
                    if (dep2(kgrpnt(ix, iyup)) <= depmin) {
                        iyup = iy;
                    }
                    const int indxb = kgrpnt(ix, iylo);
                    const int indxu = kgrpnt(ix, iyup);
                    float rrdj = 0.F;
                    if (iylo == iyup) {
                        rrdj = 1.E-20F;
                    } else {
                        rrdj = 1.F / static_cast<float>(iyup - iylo);
                    }

                    // --- determine (x,y) derivatives w.r.t. i and j
                    const float dxi = rrdi * (xcgrid(ixup, iy) - xcgrid(ixlo, iy));
                    const float dyi = rrdi * (ycgrid(ixup, iy) - ycgrid(ixlo, iy));
                    const float dxj = rrdj * (xcgrid(ix, iyup) - xcgrid(ix, iylo));
                    const float dyj = rrdj * (ycgrid(ix, iyup) - ycgrid(ix, iylo));

                    const float rsxxi = rrdi * (setpda(indxr, 3) - setpda(indxl, 3));
                    const float rsxxj = rrdj * (setpda(indxu, 3) - setpda(indxb, 3));
                    const float rsxyi = rrdi * (setpda(indxr, 4) - setpda(indxl, 4));
                    const float rsxyj = rrdj * (setpda(indxu, 4) - setpda(indxb, 4));
                    const float rsyyi = rrdi * (setpda(indxr, 5) - setpda(indxl, 5));
                    const float rsyyj = rrdj * (setpda(indxu, 5) - setpda(indxb, 5));

                    float dix = 0.F;
                    float diy = 0.F;
                    float djx = 0.F;
                    float djy = 0.F;
                    if (ixlo == ixup && iylo == iyup) {
                        // point surrounded by dry points
                        dix = 0.F;
                        diy = 0.F;
                        djx = 0.F;
                        djy = 0.F;
                    } else if (ixlo == ixup) {
                        // no forces in i-direction
                        const float ds2 = (dxj * dxj) + (dyj * dyj);
                        dix = 0.F;
                        diy = 0.F;
                        djx = dxj / ds2;
                        djy = dyj / ds2;
                    } else if (iylo == iyup) {
                        // no forces in j-direction
                        const float ds2 = (dxi * dxi) + (dyi * dyi);
                        dix = dxi / ds2;
                        diy = dyi / ds2;
                        djx = 0.F;
                        djy = 0.F;
                    } else {
                        // coefficients for transformation from
                        // (i,j)-gradients to (x,y)-gradients
                        const float ddet = (dxi * dyj) - (dxj * dyi);
                        dix = dyj / ddet;
                        diy = -(dxj / ddet);
                        djx = -(dyi / ddet);
                        djy = dxi / ddet;
                    }

                    // --- forces based on spatial gradients of radiation stresses
                    setpda(indx, 1) =
                        -((((rsxxi * dix) + (rsxxj * djx)) + (rsxyi * diy)) + (rsxyj * djy));
                    setpda(indx, 2) =
                        -((((rsxyi * dix) + (rsxyj * djx)) + (rsyyi * diy)) + (rsyyj * djy));
                }
            }
        }

        // --- compute set-up in two dimensions
        setup2d(m, io, setup2_, xcgrid_, ycgrid_, setpda.at(1, 1), setpda.at(1, 2), kgrpnt_, dep2_,
                setpda.at(1, 6), setpda.at(1, 15), setpda.at(1, 16));
    }

    if (m.swcomm3.lsetup == 1) {
        // set set-up to 0 for deepest point (This is allowed because the
        // solution of a Poisson equation + constant is again a solution of
        // the same Poisson equation)
        // Without a wet point deeper than 0, IDXMAX stays 0 and SWAN reads
        // SETUP2(0), outside the array; the port takes zero there.
        const float s_updp = idxmax > 0 ? setup2(idxmax) : 0.F;
        const float s_upcor = s_updp - m.swcomm3.psetup(2);
        for (int iy = 1; iy <= myc; ++iy) {
            for (int ix = 1; ix <= mxc; ++ix) {
                int indx = kgrpnt(ix, iy);
                if (indx > 1) {
                    if (dep2(indx) > depmin) {
                        setup2(indx) = setup2(indx) - s_upcor;
                    } else {
                        if (std::abs(setup2(indx)) > 1.E-7F) {
                            // INTSTR leaves INDX zero, as in SWAN.
                            const fortran::Character<20> chars = intstr(indx);
                            int if1 = 0;
                            int il1 = 0;
                            txpbla(chars.view(), if1, il1);
                            const fortran::Character<80> msgstr(
                                std::string("Set-up in dry point with index ") +
                                std::string(chars.substr(if1, il1)));
                            msgerr(m, io, 2, msgstr.view());
                        }
                    }
                }
            }
        }
    }

    // --- include computed set-up to depth
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const int indx = kgrpnt(ix, iy);
            if (indx > 1) {
                dep2(indx) = depsav(indx) + setup2(indx);
            }
        }
    }

    // --- check whether dry points should be inundated
    for (int iy = 1; iy <= myc; ++iy) {
        for (int ix = 1; ix <= mxc; ++ix) {
            const int indx = kgrpnt(ix, iy);
            // Note: KGRPNT(.,.) = 1 means a permanently dry point!
            if (indx > 1) {
                if (dep2(indx) <= depmin) {
                    for (int link = 1; link <= 4; ++link) {
                        bool neighb = true;
                        int indxl = 0;
                        if (link == 1) {
                            if (ix == 1) {
                                neighb = false;
                            } else {
                                indxl = kgrpnt(ix - 1, iy);
                                if (indxl <= 1) {
                                    neighb = false;
                                }
                            }
                        } else if (link == 2) {
                            if (iy == 1) {
                                neighb = false;
                            } else {
                                indxl = kgrpnt(ix, iy - 1);
                                if (indxl <= 1) {
                                    neighb = false;
                                }
                            }
                        } else if (link == 3) {
                            if (ix == mxc) {
                                neighb = false;
                            } else {
                                indxl = kgrpnt(ix + 1, iy);
                                if (indxl <= 1) {
                                    neighb = false;
                                }
                            }
                        } else if (link == 4) {
                            if (iy == myc) {
                                neighb = false;
                            } else {
                                indxl = kgrpnt(ix, iy + 1);
                                if (indxl <= 1) {
                                    neighb = false;
                                }
                            }
                        }
                        if (neighb) {
                            if (depsav(indx) + setup2(indxl) > depmin) {
                                setup2(indx) = setup2(indxl);
                                dep2(indx) = depsav(indx) + setup2(indxl);
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace barracuda::swan
