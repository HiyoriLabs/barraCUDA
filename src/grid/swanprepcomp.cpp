// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from SwanPrepComp.ftn90 and SwanFindObstacles.ftn90.

#include "grid/swanprepcomp.hpp"

#include <cstddef>

#include "command/ocpmix.hpp"
#include "fortran/array.hpp"
#include "grid/swancrossobstacle.hpp"

namespace barracuda::swan {

using model::SwanGridobjects;

void swanprepcomp(model::Modules& m, fortran::Io& io, int* cross_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanPrepComp");
    }
    auto& g = m.swangriddata;
    auto& vert = m.swangridobjects.gridobject.vert_grid;

    // GRIDOBJECT replaces KVERTC and KVERTF
    if (g.kvertc.allocated()) {
        g.kvertc.deallocate();
    }
    if (g.kvertf.allocated()) {
        g.kvertf.deallocate();
    }

    // ghost and exception vertices are vertices with a boundary condition
    for (int ivert = 1; ivert <= g.nverts; ++ivert) {
        if (g.vmark(ivert) >= g.excmark) {
            vert(ivert).atti(SwanGridobjects::vbc) = 1;
        }
    }

    // the faces that obstacles cross, if any
    if (m.swcomm3.numobs > 0 && !m.m_obsta.obstdone) {
        swanfindobstacles(m, io, cross_);
        m.m_obsta.obstdone = true;
    }
}

void swanfindobstacles(model::Modules& m, fortran::Io& io, int* cross_) {
    static int ient = 0;
    if (m.ocpcomm4.ltrace) {
        strace(m, io, ient, "SwanFindObstacles");
    }
    const int nfaces = m.swangriddata.nfaces;
    const fortran::ArrayView<int, 1> cross(cross_, {nfaces});
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& face = m.swangridobjects.gridobject.face_grid;
    const auto& obstacles = m.m_obsta.fobstac;

    for (int iface = 1; iface <= nfaces; ++iface) {
        cross(iface) = 0;
    }

    fortran::Fixed<float, 2> xobs;
    fortran::Fixed<float, 2> yobs;
    fortran::Fixed<float, 2> xv;
    fortran::Fixed<float, 2> yv;
    for (int j = 1; j <= m.swcomm3.numobs; ++j) {
        const model::Obstdat& cobst = obstacles[static_cast<std::size_t>(j - 1)];
        xobs(1) = cobst.xcrp(1);
        yobs(1) = cobst.ycrp(1);
        // each side of the obstacle
        for (int k = 2; k <= cobst.ncrpts; ++k) {
            xobs(2) = cobst.xcrp(k);
            yobs(2) = cobst.ycrp(k);
            // the faces it crosses, but on the boundary
            for (int iface = 1; iface <= nfaces; ++iface) {
                if (face(iface).atti(SwanGridobjects::fmarker) == 1) {
                    continue;
                }
                const int vb = face(iface).atti(SwanGridobjects::facev1);
                const int ve = face(iface).atti(SwanGridobjects::facev2);
                xv(1) = vert(vb).attr(SwanGridobjects::vertx);
                yv(1) = vert(vb).attr(SwanGridobjects::verty);
                xv(2) = vert(ve).attr(SwanGridobjects::vertx);
                yv(2) = vert(ve).attr(SwanGridobjects::verty);
                if (swancrossobstacle(m, io, xv.data(), yv.data(), xobs.data(), yobs.data())) {
                    cross(iface) = j;
                }
            }
            xobs(1) = xobs(2);
            yobs(1) = yobs(2);
        }
        // the next obstacle, if there is one
        if (static_cast<std::size_t>(j) >= obstacles.size()) {
            break;
        }
    }
}

}  // namespace barracuda::swan
