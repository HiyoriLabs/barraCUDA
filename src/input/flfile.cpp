// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swanmain.ftn.

#include "input/flfile.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/svalqi.hpp"
#include "input/inar2d.hpp"
#include "mathlib/math.hpp"
#include "service/swbroadc.hpp"

namespace barracuda::swan {

void flfile(model::Modules& m, fortran::Io& io, int igr1, int igr2, float* arr, float* arr2,
            int jx1, int jx2, int jx3, int jy1, int jy2, int jy3, float cosfc, float sinfc,
            float* compda_, const float* xcgrid_, const float* ycgrid_, const int* kgrpnt_,
            int& ierr) {
    static int ient = 0;
    strace(m, io, ient, "FLFILE");
    const model::Ocpcomm4& c4 = m.ocpcomm4;
    model::Swcomm2& s2 = m.swcomm2;
    const model::Timecomm& tc = m.timecomm;
    const model::SwanGriddata& gd = m.swangriddata;
    const int mxc = m.swcomm3.mxc;
    const int myc = m.swcomm3.myc;
    const int mcgrd = m.swcomm3.mcgrd;
    const fortran::ArrayView<float, 2> compda(compda_, {mcgrd, m.swcomm3.mcmvar});
    const fortran::ArrayView<const float, 2> xcgrid(xcgrid_, {mxc, myc});
    const fortran::ArrayView<const float, 2> ycgrid(ycgrid_, {mxc, myc});
    const fortran::ArrayView<const int, 2> kgrpnt(kgrpnt_, {mxc, myc});

    ierr = 0;
    if (jx1 > 1) {
        for (int indx = 1; indx <= mcgrd; ++indx) {
            compda(indx, jx1) = compda(indx, jx2);
        }
    }
    if (igr2 > 0 && jy1 > 1) {
        for (int indx = 1; indx <= mcgrd; ++indx) {
            compda(indx, jy1) = compda(indx, jy2);
        }
    }

    double timr1 = tc.timco - tc.dt;
    // Label 200: read fields until the one past TIMCO, and on while the
    // times are NaN, as SWAN does.
    while (!(tc.timco <= s2.ifltim(igr1))) {
        timr1 = s2.ifltim(igr1);
        s2.ifltim(igr1) = s2.ifltim(igr1) + s2.iflint(igr1);
        if (s2.ifltim(igr1) > s2.iflend(igr1)) {
            s2.ifltim(igr1) = 1.E10;
            if (igr2 > 0) {
                s2.ifltim(igr2) = s2.ifltim(igr1);
            }
            break;
        }
        if (s2.iflnds(igr1) > 0) {
            if (m.m_parall.inode == model::MParall::master) {
                inar2d(m, io, arr, s2.mxg(igr1), s2.myg(igr1), s2.iflndf(igr1), s2.iflnds(igr1),
                       s2.iflifm(igr1), s2.iflfrm(igr1).view(), s2.iflidl(igr1), s2.iflfac(igr1),
                       s2.iflnhd(igr1), s2.iflnhf(igr1));
                if (stpnow(m, io)) {
                    return;
                }
            }
            swbroadc(m, io, &s2.iflidl(igr1), 1, m.m_parall.swint);
            if (s2.iflidl(igr1) < 0) {
                s2.ifltim(igr1) = 1.E10;
                if (igr2 > 0) {
                    s2.ifltim(igr2) = s2.ifltim(igr1);
                }
                break;
            }
            swbroadc(m, io, arr, s2.mxg(igr1) * s2.myg(igr1), m.m_parall.swreal);
        } else {
            if (c4.itest >= 20) {
                msgerr(m, io, 1, "no read of input field because unit nr=0");
                io.write(c4.printf, "(' field nr.', I2)") << igr1;
            }
        }
        if (igr2 > 0) {
            s2.ifltim(igr2) = s2.ifltim(igr1);
            if (s2.iflnds(igr2) > 0) {
                if (m.m_parall.inode == model::MParall::master) {
                    inar2d(m, io, arr2, s2.mxg(igr2), s2.myg(igr2), s2.iflndf(igr2),
                           s2.iflnds(igr2), s2.iflifm(igr2), s2.iflfrm(igr2).view(),
                           s2.iflidl(igr2), s2.iflfac(igr2), s2.iflnhd(igr2), 0);
                    if (stpnow(m, io)) {
                        return;
                    }
                }
                swbroadc(m, io, arr2, s2.mxg(igr2) * s2.myg(igr2), m.m_parall.swreal);
            }
        }
        for (int ix = 1; ix <= mxc; ++ix) {
            for (int iy = 1; iy <= myc; ++iy) {
                const int indx = kgrpnt(ix, iy);
                if (indx > 1) {
                    const float xp = xcgrid(ix, iy);
                    const float yp = ycgrid(ix, iy);
                    const float uu = svalqi(m, io, xp, yp, igr1, arr, 0, ix, iy);
                    if (igr2 == 0) {
                        compda(indx, jx3) = uu;
                    } else {
                        const float vv = svalqi(m, io, xp, yp, igr2, arr2, 0, ix, iy);
                        compda(indx, jx3) = uu * cosfc + vv * sinfc;
                        compda(indx, jy3) = -(uu * sinfc) + vv * cosfc;
                    }
                }
            }
        }
        for (int indx = 1; indx <= gd.nverts; ++indx) {
            const float xp = gd.xcugrd(indx);
            const float yp = gd.ycugrd(indx);
            int jvert = 0;
            if (!m.m_parall.parll) {
                jvert = indx;
            } else {
                jvert = gd.ivertg(indx);
            }
            float uu = 0.F;
            if (s2.igtype(igr1) == 3) {
                uu = arr[jvert - 1];
            } else {
                uu = svalqi(m, io, xp, yp, igr1, arr, 0, 0, 0);
            }
            if (igr2 == 0) {
                compda(indx, jx3) = uu;
            } else {
                float vv = 0.F;
                if (s2.igtype(igr2) == 3) {
                    vv = arr2[jvert - 1];
                } else {
                    vv = svalqi(m, io, xp, yp, igr2, arr2, 0, 0, 0);
                }
                compda(indx, jx3) = uu * cosfc + vv * sinfc;
                compda(indx, jy3) = -(uu * sinfc) + vv * cosfc;
            }
        }
    }

    // Label 400: interpolate in time.
    const double fac = (tc.timco - timr1) / (s2.ifltim(igr1) - timr1);
    const auto w3 = static_cast<float>(fac);
    const float w1 = 1.F - w3;
    if (c4.itest >= 60) {
        io.write(c4.prtest, "(' input field', I2, ' interp at ', 2F9.0, 2F8.3, 6I3)")
            << igr1 << tc.timco << s2.ifltim(igr1) << w1 << w3 << jx1 << jy1 << jx2 << jy2 << jx3
            << jy3;
    }
    for (int indx = 1; indx <= mcgrd; ++indx) {
        const float uu = w1 * compda(indx, jx2) + w3 * compda(indx, jx3);
        if (igr2 <= 0) {
            compda(indx, jx2) = uu;
        } else {
            const float vv = w1 * compda(indx, jy2) + w3 * compda(indx, jy3);
            const float vtot = math::sqrt(uu * uu + vv * vv);
            if (vtot > 0.F) {
                const float size1 = math::sqrt(compda(indx, jx2) * compda(indx, jx2) +
                                               compda(indx, jy2) * compda(indx, jy2));
                const float size3 = math::sqrt(compda(indx, jx3) * compda(indx, jx3) +
                                               compda(indx, jy3) * compda(indx, jy3));
                const float size2 = w1 * size1 + w3 * size3;
                compda(indx, jx2) = size2 * uu / vtot;
                compda(indx, jy2) = size2 * vv / vtot;
            } else {
                compda(indx, jx2) = uu;
                compda(indx, jy2) = vv;
            }
        }
    }
}

}  // namespace barracuda::swan
