// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanQCM.ftn90.

#include "physics/swangradwig.hpp"

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/character.hpp"
#include "physics/qc_wigner.hpp"

namespace barracuda::swan {

void swangradwig(model::Modules& m, fortran::Io& io, float* w_, float* dwdx_, float* dwdy_,
                 const float* ac2_, const float* dep2_, const float* spcdir_,
                 const float* spcsig_) {
    using model::SwanGridobjects;
    const auto& c3 = m.swcomm3;
    const auto& q = m.swanqcm;
    const int mdc = c3.mdc;
    const int msc = c3.msc;
    const int nverts = m.swangriddata.nverts;
    const int mkxc = q.mkxc;
    const int mkyc = q.mkyc;
    const fortran::ArrayView<const float, 3> ac2(ac2_, {mdc, msc, nverts});
    const fortran::ArrayView<const float, 1> dep2(dep2_, {nverts});
    const fortran::ArrayView<float, 2> dwdx(dwdx_, {mkyc, mkxc});
    const fortran::ArrayView<float, 2> dwdy(dwdy_, {mkyc, mkxc});
    const fortran::ArrayView<float, 3> w(w_, {mkyc, mkxc, 1});

    fortran::Fixed<int, 3> v{};
    fortran::Fixed<float, 3> dloc{};
    fortran::Array<float, 2> w0({mkyc, mkxc});
    fortran::Array<float, 2> w1({mkyc, mkxc});
    fortran::Array<float, 3> wloc({mkyc, mkxc, 3});

    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanGradWig");
    }

    const auto zero = [&]() {
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                w(iky, ikx, 1) = 0.F;
            }
        }
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                dwdx(iky, ikx) = 0.F;
            }
        }
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                dwdy(iky, ikx) = 0.F;
            }
        }
    };

    zero();

    // point to vertex and cell objects
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;

    const int ivert = m.swancompdata.vs(1);

    if (vert(ivert).atti(SwanGridobjects::vmarker) == 1) {
        return;  // boundary vertex
    }

    double area = 0.;
    bool vp = false;

    // The Wigner spectrum at the vertices of a cell: W's at the vertex itself
    // once found, and stored there when found first.
    const auto vertices = [&](bool store) {
        for (int j = 1; j <= 3; ++j) {
            if (v(j) == ivert && vp) {
                for (int ikx = 1; ikx <= mkxc; ++ikx) {
                    for (int iky = 1; iky <= mkyc; ++iky) {
                        wloc(iky, ikx, j) = w(iky, ikx, 1);
                    }
                }
                continue;
            }

            for (int ikx = 1; ikx <= mkxc; ++ikx) {
                for (int iky = 1; iky <= mkyc; ++iky) {
                    wloc(iky, ikx, j) = qc_wigner(m, q.kx(ikx), q.ky(iky), dloc(j),
                                                  &ac2(1, 1, v(j)), spcdir_, spcsig_);
                }
            }

            // store Wigner spectrum in present vertex
            if (store && v(j) == ivert && !vp) {
                for (int ikx = 1; ikx <= mkxc; ++ikx) {
                    for (int iky = 1; iky <= mkyc; ++iky) {
                        w(iky, ikx, 1) = wloc(iky, ikx, j);
                    }
                }
                vp = true;
            }
        }
    };

    // The mean of wloc over the cell's vertices, in its centroid.
    const auto centroid = [&](fortran::Array<float, 2>& wc) {
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                wc(iky, ikx) = (wloc(iky, ikx, 1) + wloc(iky, ikx, 2) + wloc(iky, ikx, 3)) / 3.F;
            }
        }
    };

    // loop over cells around considered vertex
    for (int jc = 1; jc <= vert(ivert).noc; ++jc) {
        // get present cell and its vertices
        const int icell = vert(ivert).cell(jc).atti(SwanGridobjects::cellid);

        v(1) = cell(icell).atti(SwanGridobjects::cellv1);
        v(2) = cell(icell).atti(SwanGridobjects::cellv2);
        v(3) = cell(icell).atti(SwanGridobjects::cellv3);

        dloc(1) = dep2(v(1));
        dloc(2) = dep2(v(2));
        dloc(3) = dep2(v(3));

        if (dloc(1) <= c3.depmin || dloc(2) <= c3.depmin || dloc(3) <= c3.depmin) {
            zero();  // GOTO 10
            return;
        }

        // transform action density to Wigner distribution in wave number
        // space for present cell
        vertices(true);

        // determine centroid of present cell
        const auto x0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcx));
        const auto y0 = static_cast<double>(cell(icell).attr(SwanGridobjects::cellcy));

        // determine Wigner spectrum in centroid in present cell
        centroid(w0);

        // get next cell in counterclockwise direction
        const int jcell = vert(ivert).cell(jc).atti(SwanGridobjects::nextcell);

        v(1) = cell(jcell).atti(SwanGridobjects::cellv1);
        v(2) = cell(jcell).atti(SwanGridobjects::cellv2);
        v(3) = cell(jcell).atti(SwanGridobjects::cellv3);

        dloc(1) = dep2(v(1));
        dloc(2) = dep2(v(2));
        dloc(3) = dep2(v(3));

        if (dloc(1) <= c3.depmin || dloc(2) <= c3.depmin || dloc(3) <= c3.depmin) {
            zero();  // GOTO 10
            return;
        }

        // transform action density to Wigner distribution in wave number
        // space for next cell
        vertices(false);

        // determine centroid of next cell
        const auto x1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcx));
        const auto y1 = static_cast<double>(cell(jcell).attr(SwanGridobjects::cellcy));

        // determine Wigner spectrum in centroid of next cell
        centroid(w1);

        // compute contribution to area of centroid dual
        area = area + x0 * y1 - x1 * y0;

        // compute contribution to x-gradient of Wigner spectrum
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                dwdx(iky, ikx) =
                    dwdx(iky, ikx) + (w0(iky, ikx) + w1(iky, ikx)) * static_cast<float>(y1 - y0);
            }
        }

        // compute contribution to y-gradient of Wigner spectrum
        for (int ikx = 1; ikx <= mkxc; ++ikx) {
            for (int iky = 1; iky <= mkyc; ++iky) {
                dwdy(iky, ikx) =
                    dwdy(iky, ikx) + (w0(iky, ikx) + w1(iky, ikx)) * static_cast<float>(x1 - x0);
            }
        }
    }

    // if area is non-positive, give error and go to next vertex
    if (!(area > 0.)) {
        fortran::Character<80> msgstr;
        fortran::write_internal(msgstr.span(), "(a,i5)")
            << " Area of centroid dual is negative or zero in vertex " << ivert;
        msgerr(m, io, 2, msgstr.trimmed());
        return;
    }

    for (int ikx = 1; ikx <= mkxc; ++ikx) {
        for (int iky = 1; iky <= mkyc; ++iky) {
            dwdx(iky, ikx) = dwdx(iky, ikx) / static_cast<float>(area);
        }
    }
    for (int ikx = 1; ikx <= mkxc; ++ikx) {
        for (int iky = 1; iky <= mkyc; ++iky) {
            dwdy(iky, ikx) = -(dwdy(iky, ikx) / static_cast<float>(area));
        }
    }

    for (int ikx = 1; ikx <= mkxc; ++ikx) {
        for (int iky = 1; iky <= mkyc; ++iky) {
            if (!(w(iky, ikx, 1) != 0.F)) {
                dwdx(iky, ikx) = 0.F;
                dwdy(iky, ikx) = 0.F;
            }
        }
    }
}

}  // namespace barracuda::swan
