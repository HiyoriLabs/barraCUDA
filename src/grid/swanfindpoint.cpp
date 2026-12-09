// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanFindPoint.ftn90 and SwanPointinMesh.ftn90.

#include "grid/swanfindpoint.hpp"

#include <cmath>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "fortran/intrinsics.hpp"
#include "mathlib/math.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

void swanfindpoint(model::Modules& m, fortran::Io& io, float x, float y, int& kvert) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanFindPoint");
    }
    const auto& c3 = m.swcomm3;
    const auto& g = m.swangriddata;
    // point to face object
    const auto& face = m.swangridobjects.gridobject.face_grid;

    // check whether point is outside the grid
    if (x < c3.xcgmin || x > c3.xcgmax || y < c3.ycgmin || y > c3.ycgmax) {
        kvert = -1;
        return;
    }

    if (swanpointinmesh(m, io, x, y)) {
        // if point is inside the mesh then compute closest index
        float dismin = 1.e20F;
        for (int ivert = 1; ivert <= g.nverts; ++ivert) {
            const float xc = g.xcugrd(ivert);
            const float yc = g.ycugrd(ivert);
            const float dist = math::sqrt(((x - xc) * (x - xc)) + ((y - yc) * (y - yc)));
            if (dist < dismin) {
                kvert = ivert;
                dismin = dist;
            }
        }
    } else {
        // scan the boundary to look for the given point, over the faces (both
        // internal and boundary faces)
        for (int iface = 1; iface <= g.nfaces; ++iface) {
            // boundary face
            if (face(iface).atti(SwanGridobjects::fmarker) == 1) {
                const int v1 = face(iface).atti(SwanGridobjects::facev1);
                const int v2 = face(iface).atti(SwanGridobjects::facev2);

                const float x1 = g.xcugrd(v1);
                const float y1 = g.ycugrd(v1);
                const float x2 = g.xcugrd(v2);
                const float y2 = g.ycugrd(v2);

                const float dxb = x2 - x1;
                const float dyb = y2 - y1;

                const float reldis =
                    std::abs((dyb * (x - x1)) - (dxb * (y - y1))) / ((dxb * dxb) + (dyb * dyb));

                if (reldis < 0.01F) {
                    const float r =
                        ((dxb * (x - x1)) + (dyb * (y - y1))) / ((dxb * dxb) + (dyb * dyb));
                    if (r < -0.01F || r > 1.01F) {
                        kvert = -1;
                    } else {
                        if (r < 0.5F) {
                            kvert = v1;
                        } else {
                            kvert = v2;
                        }
                        break;
                    }
                } else {
                    kvert = -1;
                }
            }
        }
    }
}

bool swanpointinmesh(model::Modules& m, fortran::Io& io, float x, float y) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanPointinMesh");
    }
    const auto& g = m.swangriddata;
    // point to face object
    const auto& face = m.swangridobjects.gridobject.face_grid;

    int numcrs = 0;

    // loop over faces (both internal and boundary faces)
    for (int iface = 1; iface <= g.nfaces; ++iface) {
        // boundary face
        if (face(iface).atti(SwanGridobjects::fmarker) == 1) {
            const int v1 = face(iface).atti(SwanGridobjects::facev1);
            const int v2 = face(iface).atti(SwanGridobjects::facev2);

            const float x1 = g.xcugrd(v1);
            const float y1 = g.ycugrd(v1);
            const float x2 = g.xcugrd(v2);
            const float y2 = g.ycugrd(v2);

            if ((x1 > x && x2 <= x) || (x2 > x && x1 <= x)) {
                if (y1 > y || y2 > y) {
                    // x2 - x1 is not zero: x lies between them
                    const float yc = y1 + (((x - x1) * (y2 - y1)) / (x2 - x1));
                    if (yc > y) {
                        numcrs = numcrs + 1;
                    }
                }
            }
        }
    }

    // if number of crossings is odd then point is inside the grid
    return fortran::mod(numcrs, 2) == 1;
}

}  // namespace barracuda::swan
