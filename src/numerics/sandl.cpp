// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swancom5.ftn.

#include "numerics/sandl.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

namespace {

// SANDL's SAVE variable NOWARN: whether the warning of a Courant number over
// 10, which goes out once a process, has gone out.
bool nowarn = false;

constexpr const char* kCourantWarning =
    "It is inadvisable to use the higher order "
    "scheme for nonstationary computation with "
    "CFL greater than 10. Consider using PROP BSBT."
    " If you are having this problem because you "
    "are trying to run a high resolution model "
    "with a large (e.g. 1 hour) time step and "
    "COMP NONSTAT: Note that for smaller domains, "
    "you can avoid this problem by using MODE "
    "NONSTAT with multiple COMP STAT lines. (COMP "
    "STAT is often ok when domain is less than "
    "100km or 1 deg on a side, as a rule of thumb)";

}  // namespace

// SANDL stays out of line, so that on a device the registers and local
// memory it needs don't weigh on the sweep for the other schemes.
__attribute__((noinline)) BARRACUDA_HD void sandl(
    model::Sweep& m, fortran::Io& io, int isstop, const int* idcmin_, const int* idcmax_,
    const float* cgo_, const float* cax_, const float* cay_, const float* ac2_, const float* ac1_,
    float* imatra_, float* imatda_, const float* rdx_, const float* rdy_, const float* cax1_,
    const float* cay1_, const float* spcdir_, float* trac0_,
    float* trac1_ BARRACUDA_ON_DEVICE(, const StencilVelocities& cax, const StencilVelocities& cay,
                                      const float* cgo1, const float* ux1, const float* uy1)) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SANDL");
    }
    const auto& c2 = m.swcomm2;
    const auto& c3 = m.swcomm3;
    const auto& c4 = m.swcomm4;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    constexpr int micmax = model::Swcomm3::micmax;
    constexpr int mtrnp = model::Swcomm3::mtrnp;
    const fortran::ArrayView<const int, 1> idcmin(idcmin_, {msc});
    const fortran::ArrayView<const int, 1> idcmax(idcmax_, {msc});
    const fortran::ArrayView<const float, 2> cgo(cgo_, {msc, micmax});
#ifndef BARRACUDA_DEVICE_FAST
    const fortran::ArrayView<const float, 3> cax(cax_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay(cay_, {mdc, msc, micmax});
#endif
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<const float, 3> ac1(ac1_, {mdc, msc, c3.mcgrd});
    const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});
    const fortran::ArrayView<float, 2> imatda(imatda_, {mdc, msc});
    const fortran::ArrayView<const float, 1> rdx(rdx_, {micmax});
    const fortran::ArrayView<const float, 1> rdy(rdy_, {micmax});
#ifndef BARRACUDA_DEVICE_FAST
    const fortran::ArrayView<const float, 3> cax1(cax1_, {mdc, msc, micmax});
    const fortran::ArrayView<const float, 3> cay1(cay1_, {mdc, msc, micmax});
#endif
    const fortran::ArrayView<const float, 2> spcdir(spcdir_, {mdc, 6});
#ifdef BARRACUDA_DEVICE_FAST
    // The old time level's velocities, at the stencil's points 2 to 5, which
    // only SANDL reads: made here, so that no point without S&L makes them.
    const float* difparam = m.m_diffr.difparam.data();
    const StencilVelocities cax1(c3, nullptr, cgo1, &spcdir(1, 2), difparam, ux1);
    const StencilVelocities cay1(c3, nullptr, cgo1, &spcdir(1, 3), difparam, uy1);
#endif
    const fortran::ArrayView<float, 3> trac0(trac0_, {mdc, msc, mtrnp});
    const fortran::ArrayView<float, 3> trac1(trac1_, {mdc, msc, mtrnp});
    const auto& kcgrd = c3.kcgrd;
    const auto& coslat = c3.coslat;
    const bool testfl = c4.testfl;
    const int itest = m.ocpcomm4.itest;
    const int prtest = m.ocpcomm4.prtest;

    const auto write_matrices = [&] {
        io.write(m.ocpcomm4.printf, "*") << "IS ID IDDUM     IMATDA    IMATRA";
        for (int is = 1; is <= isstop; ++is) {
            for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
                const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
                io.write(m.ocpcomm4.printf, "(3I3,2E12.4)")
                    << is << iddum << id << imatda(id, is) << imatra(id, is);
            }
        }
    };
    if (testfl && itest >= 120) {
        io.write(m.ocpcomm4.printf, "*") << " Initial matrix coefficients at SANDL : ";
        write_matrices();
    }

    if (testfl && c4.kspher > 0 && itest >= 60) {
        auto write = io.write(prtest, "(' Cos(Lat) ',10(1X,F7.4))");
        for (int ic = 1; ic <= 10; ++ic) {
            write << coslat(ic);
        }
    }
    if (c4.wavage > 0.F && itest >= 120 && testfl) {
        io.write(prtest, "*") << "  ID  IS  DSS    DNN   "
                              << "  DXX   DXY   DYY    D11AC   D12AC   D22AC";
    }

    // The Courant number of the fastest waves, at the first frequency. It is
    // not exact, as there is no hard stability limit. Even in spherical
    // coordinates, the grid spacings are in metres.
    const auto spacing = [](float rd) { return rd == 0.F ? 0.F : 1.F / rd; };
    const float dx1dum = spacing(rdx(1));
    const float dy1dum = spacing(rdy(1));
    const float dx2dum = spacing(rdx(2));
    const float dy2dum = spacing(rdy(2));
    const float dxmyu = math::sqrt((dy1dum * dy1dum) + (dx1dum * dx1dum));
    const float dymyu = math::sqrt((dy2dum * dy2dum) + (dx2dum * dx2dum));
    // DT is double precision. swancom5.f:2889: minss, DYMYU the source.
    const auto myu =
        static_cast<float>(std::abs((m.timecomm.dt * static_cast<double>(cgo(1, 1))) /
                                    static_cast<double>(fortran::minss(dxmyu, dymyu))));
#ifdef __CUDA_ARCH__
    // A device can't write: the CUDA backend warns after the sweep, or the
    // diagnostic image's serial mode where SWAN does (note_sandl_courant).
    if (myu > 10.F && fortran::lane() == 0) {
        note_sandl_courant();
    }
#else
    if (myu > 10.F && !nowarn) {
        msgerr(m, io, 2, kCourantWarning);
        nowarn = true;
    }
#endif

    // The stencil: the centre 1; upwind, the points 2, 6 and 8 one, two and
    // three cells away in x, and 3, 7 and 9 in y; downwind, 5 in x and 4 in
    // y; and the corners 10 to 13.
    fortran::do_concurrent(1, isstop, [&](int is) {
        for (int iddum = idcmin(is); iddum <= idcmax(is); ++iddum) {
            const int id = fortran::mod(iddum - 1 + mdc, mdc) + 1;
            const auto now = [&](int ic) { return ac2(id, is, kcgrd(ic)); };
            const auto old = [&](int ic) { return ac1(id, is, kcgrd(ic)); };

            float dss = 0.F;
            float dnn = 0.F;
            float dxx = 0.F;
            float dyy = 0.F;
            float dxy = 0.F;
            if (c4.wavage > 0.F) {
                // The diffusion coefficients at the centre (IC 1), from the
                // wave age and the spread DCG of the group velocity.
                constexpr int ic = 1;
                float dcg = 0.F;
                if (is == 1) {
                    dcg = std::abs(cgo(is + 1, ic) - cgo(is, ic));
                } else if (is == isstop) {
                    dcg = std::abs(cgo(is, ic) - cgo(is - 1, ic));
                } else {
                    dcg = 0.5F * std::abs(cgo(is + 1, ic) - cgo(is - 1, ic));
                }
                dss = ((dcg * dcg) * c4.wavage) / 12.F;
                const float cg_ddir = cgo(is, ic) * c3.ddir;
                dnn = ((cg_ddir * cg_ddir) * c4.wavage) / 12.F;
                // Along x and y, with cos^2, sin cos and sin^2 of the
                // direction.
                dxx = (dss * spcdir(id, 4)) + (dnn * spcdir(id, 6));
                dyy = (dss * spcdir(id, 6)) + (dnn * spcdir(id, 4));
                dxy = (dss - dnn) * spcdir(id, 5);
            }

            // The unknown part, on the diagonal.
            const float fxy1 = ((0.83333F * (rdx(1) + rdx(2))) * cax(id, is, 1)) +
                               ((0.83333F * (rdy(1) + rdy(2))) * cay(id, is, 1));

            // The known part, on the right-hand side: the new time level at
            // the upwind point ic, with weight w and spacing ixy, and the old
            // time level at the points on either side, ic_up and ic_down.
            const auto x_new = [&](float w, int ixy, int ic) {
                return ((w * rdx(ixy)) * cax(id, is, ic)) * now(ic);
            };
            const auto y_new = [&](float w, int ixy, int ic) {
                return ((w * rdy(ixy)) * cay(id, is, ic)) * now(ic);
            };
            const auto x_old = [&](int ixy, int ic_up, int ic_down) {
                return (0.25F * rdx(ixy)) * ((cax1(id, is, ic_up) * old(ic_up)) -
                                             (cax1(id, is, ic_down) * old(ic_down)));
            };
            float fxy2 = 0.F;
            if (c4.kspher == 0) {
                const auto y_old = [&](int ixy, int ic_up, int ic_down) {
                    return (0.25F * rdy(ixy)) * ((cay1(id, is, ic_up) * old(ic_up)) -
                                                 (cay1(id, is, ic_down) * old(ic_down)));
                };
                fxy2 = x_new(1.25F, 1, 2) + y_new(1.25F, 1, 2) + x_new(1.25F, 2, 3) +
                       y_new(1.25F, 2, 3) - x_new(0.5F, 1, 6) - y_new(0.5F, 1, 6) -
                       x_new(0.5F, 2, 7) - y_new(0.5F, 2, 7) + x_new(0.08333F, 1, 8) +
                       y_new(0.08333F, 1, 8) + x_new(0.08333F, 2, 9) + y_new(0.08333F, 2, 9);
                fxy2 = fxy2 + (x_old(1, 2, 5) + y_old(1, 2, 5) + x_old(2, 3, 4) + y_old(2, 3, 4));
            } else {
                // Spherical coordinates: y is scaled by the cosines of the
                // latitudes.
                const auto y_new_lat = [&](float w, int ixy, int ic) {
                    return y_new(w, ixy, ic) * coslat(ic);
                };
                const auto y_old_lat = [&](int ixy, int ic_up, int ic_down) {
                    return (0.25F * rdy(ixy)) *
                           (((cay1(id, is, ic_up) * old(ic_up)) * coslat(ic_up)) -
                            ((cay1(id, is, ic_down) * old(ic_down)) * coslat(ic_down)));
                };
                fxy2 = x_new(1.25F, 1, 2) + x_new(1.25F, 2, 3) - x_new(0.5F, 1, 6) -
                       x_new(0.5F, 2, 7) + x_new(0.08333F, 1, 8) + x_new(0.08333F, 2, 9) +
                       x_old(1, 2, 5) + x_old(2, 3, 4);
                fxy2 = fxy2 +
                       ((y_new_lat(1.25F, 1, 2) + y_new_lat(1.25F, 2, 3) - y_new_lat(0.5F, 1, 6) -
                         y_new_lat(0.5F, 2, 7) + y_new_lat(0.08333F, 1, 8) +
                         y_new_lat(0.08333F, 2, 9) + y_old_lat(1, 2, 5) + y_old_lat(2, 3, 4)) /
                        coslat(1));
            }

            if (c4.wavage > 0.F) {
                // The anti-garden-sprinkler diffusion (Booij and Holthuijsen
                // 1987, equations 32-35), from second differences of the old
                // action density.
                const float d11ac = (old(5) - (2.F * old(1))) + old(2);
                const float d12ac = 0.25F * (((old(12) - old(11)) - old(13)) + old(10));
                const float d22ac = (old(4) - (2.F * old(1))) + old(3);
                fxy2 = fxy2 +
                       (dxx * ((((rdx(1) * rdx(1)) * d11ac) + (((2.F * rdx(1)) * rdx(2)) * d12ac)) +
                               ((rdx(2) * rdx(2)) * d22ac))) +
                       ((2.F * dxy) * ((((rdx(1) * rdy(1)) * d11ac) + ((rdx(2) * rdy(2)) * d22ac)) +
                                       (((rdx(1) * rdy(2)) + (rdx(2) * rdy(1))) * d12ac))) +
                       (dyy * ((((rdy(1) * rdy(1)) * d11ac) + (((2.F * rdy(1)) * rdy(2)) * d12ac)) +
                               ((rdy(2) * rdy(2)) * d22ac)));
                if (itest >= 120 && testfl) {
                    io.write(prtest, "(1X, 2I4, 1X, 2E12.4, 1X, 3E12.4, 1X, 4E12.4)")
                        << id << is << dss << dnn << dxx << dxy << dyy << d11ac << d12ac << d22ac;
                }
            }

            // FXY2 is known and goes to IMATRA; FXY1 multiplies the unknown
            // and goes to IMATDA. RDTIM is double precision.
            const float acold = c3.itermx == 1 ? ac2(id, is, kcgrd(1)) : ac1(id, is, kcgrd(1));
            imatra(id, is) = static_cast<float>(static_cast<double>(imatra(id, is) + fxy2) +
                                                (static_cast<double>(acold) * c2.rdtim));
            imatda(id, is) =
                static_cast<float>(static_cast<double>(imatda(id, is) + fxy1) + c2.rdtim);
            // TRAC0 and TRAC1 hold the material derivative of the action
            // density.
            if constexpr (model::kRecordAdddis) {
                trac0(id, is, 1) = static_cast<float>(static_cast<double>(trac0(id, is, 1) - fxy2) -
                                                      (static_cast<double>(acold) * c2.rdtim));
                // Where TRAC1 and FXY1 are both NaN, the port keeps FXY1's and
                // SWAN TRAC1's: GCC makes FXY1 the destination of the sum.
                trac1(id, is, 1) =
                    static_cast<float>(static_cast<double>(trac1(id, is, 1) + fxy1) + c2.rdtim);
            }

            if (itest >= 150 && testfl) {
                io.write(m.ocpcomm4.printf, "(' - ID FXY1 FXY2 ACOLD:', I4, 3(1X,E12.4))")
                    << id << fxy1 << fxy2 << acold;
            }
        }
    });

    if (testfl && itest >= 100) {
        io.write(m.ocpcomm4.printf, "*") << "  matrix coefficients at SANDL : ";
        write_matrices();
    }
}

void sandl_courant_warning(model::Modules& m, fortran::Io& io) {
    if (!nowarn) {
        msgerr(m, io, 2, kCourantWarning);
        nowarn = true;
    }
}

}  // namespace barracuda::swan
