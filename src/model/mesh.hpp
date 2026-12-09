#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The unstructured grid as SwanCompUnstruc's work at a vertex reads it
// (solver/swanvertex.hpp), through one interface on both backends, so that
// the routines of that work are written once (slice F's device design,
// section 2). Each routine takes it from its module state with
// BARRACUDA_MESH. On the host that is a HostMesh, which reads the host's
// module state: GRIDOBJECT, SwanGriddata and SwanCompdata's stencil VS. On a
// device it is a DeviceMesh, which reads a MeshView, flat copies of what the
// work reads that the CUDA backend gives each sweep with the module arrays
// (model/sweep_arrays.hpp), and a stencil of the block's own, as each vertex
// sets VS before it reads it. So host code reads the grid as it did before
// it ran on a device too, and device code never sees HostMesh.
//
// Vertices, cells and the stencil's points are 1-based, as in SWAN. A cell's
// vertices k are 1 to 3: SWAN's meshes are triangles.

#include <cstdint>

#include "fortran/array.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"

namespace barracuda::model {

// What the work at a vertex reads of SwanGridTopology's grid, flat: NVERTS,
// NFACES and the sweeps' first direction ASORT, and per vertex: y, the
// vertex's VERTY; XCUGRD and YCUGRD; NOC, VMARKER, and ACTIVE, which
// SwanCompUnstruc sets at each computation. Per vertex and each of its
// MAXVERTCELL cells, in the vertex's order: CELLID, NEXTCELL, and the tags
// UPDATED, which the work writes. Per cell and each of its three vertices or
// faces: CELLV1 to CELLV3, the geometry at the vertex, and each face's
// FACEID, FACEV1 and FACEV2. Per cell: NOF, CELLAREA, CELLCX and CELLCY. And
// the stencil VS of each block of the sweep's launches, by blockIdx.x.
struct MeshView {
    int nverts = 0;
    int nfaces = 0;
    float asort = 0.F;
    const float* y = nullptr;
    const float* xcugrd = nullptr;
    const float* ycugrd = nullptr;
    const int* noc = nullptr;
    const int* vmarker = nullptr;
    const std::uint8_t* active = nullptr;
    const int* cellid = nullptr;
    const int* nextcell = nullptr;
    int* updated = nullptr;
    const int* cellv = nullptr;
    const Geomtype* geom = nullptr;
    const int* faceid = nullptr;
    const int* facev1 = nullptr;
    const int* facev2 = nullptr;
    const int* nof = nullptr;
    const float* cellarea = nullptr;
    const float* cellcx = nullptr;
    const float* cellcy = nullptr;
    fortran::Fixed<int, Swcomm3::micmax>* vs = nullptr;
};

// The grid of the host's module state, which it reads where SWAN's routines
// read it, as the routines did before they ran on a device too.
class HostMesh {
public:
    explicit HostMesh(Modules& m) : m_(m) {}

    [[nodiscard]] int nverts() const { return m_.swangriddata.nverts; }
    [[nodiscard]] int nfaces() const { return m_.swangriddata.nfaces; }
    [[nodiscard]] float asort() const { return m_.swangriddata.asort; }
    [[nodiscard]] float y(int v) const { return vert(v).attr(SwanGridobjects::verty); }
    [[nodiscard]] float xcugrd(int v) const { return m_.swangriddata.xcugrd(v); }
    [[nodiscard]] float ycugrd(int v) const { return m_.swangriddata.ycugrd(v); }
    [[nodiscard]] int noc(int v) const { return vert(v).noc; }
    [[nodiscard]] int vmarker(int v) const { return vert(v).atti(SwanGridobjects::vmarker); }
    [[nodiscard]] bool active(int v) const { return vert(v).active; }
    [[nodiscard]] int cellid(int v, int jc) const {
        return vert(v).cell(jc).atti(SwanGridobjects::cellid);
    }
    [[nodiscard]] int nextcell(int v, int jc) const {
        return vert(v).cell(jc).atti(SwanGridobjects::nextcell);
    }
    [[nodiscard]] int& updated(int v, int jc) const { return vert(v).updated(jc); }
    [[nodiscard]] int cellv(int c, int k) const {
        return cell(c).atti(SwanGridobjects::cellv1 + k - 1);
    }
    [[nodiscard]] const Geomtype& geom(int c, int k) const { return cell(c).geom(k); }
    [[nodiscard]] int nof(int c) const { return cell(c).nof; }
    [[nodiscard]] int faceid(int c, int j) const {
        return cell(c).face(j).atti(SwanGridobjects::faceid);
    }
    [[nodiscard]] int facev1(int c, int j) const {
        return cell(c).face(j).atti(SwanGridobjects::facev1);
    }
    [[nodiscard]] int facev2(int c, int j) const {
        return cell(c).face(j).atti(SwanGridobjects::facev2);
    }
    [[nodiscard]] float cellarea(int c) const { return cell(c).attr(SwanGridobjects::cellarea); }
    [[nodiscard]] float cellcx(int c) const { return cell(c).attr(SwanGridobjects::cellcx); }
    [[nodiscard]] float cellcy(int c) const { return cell(c).attr(SwanGridobjects::cellcy); }
    [[nodiscard]] int& vs(int ic) const { return m_.swancompdata.vs(ic); }
    [[nodiscard]] fortran::Fixed<int, Swcomm3::micmax>& stencil() const {
        return m_.swancompdata.vs;
    }

private:
    [[nodiscard]] Verttype& vert(int v) const { return m_.swangridobjects.gridobject.vert_grid(v); }
    [[nodiscard]] Celltype& cell(int c) const { return m_.swangridobjects.gridobject.cell_grid(c); }

    Modules& m_;
};

// The grid of a MeshView on a device, and a block's stencil.
class DeviceMesh {
public:
    BARRACUDA_HD DeviceMesh(const MeshView& view, fortran::Fixed<int, Swcomm3::micmax>& block_vs)
        : g_(view), vs_(block_vs) {}

    [[nodiscard]] BARRACUDA_HD int nverts() const { return g_.nverts; }
    [[nodiscard]] BARRACUDA_HD int nfaces() const { return g_.nfaces; }
    [[nodiscard]] BARRACUDA_HD float asort() const { return g_.asort; }
    [[nodiscard]] BARRACUDA_HD float y(int v) const { return g_.y[v - 1]; }
    [[nodiscard]] BARRACUDA_HD float xcugrd(int v) const { return g_.xcugrd[v - 1]; }
    [[nodiscard]] BARRACUDA_HD float ycugrd(int v) const { return g_.ycugrd[v - 1]; }
    [[nodiscard]] BARRACUDA_HD int noc(int v) const { return g_.noc[v - 1]; }
    [[nodiscard]] BARRACUDA_HD int vmarker(int v) const { return g_.vmarker[v - 1]; }
    [[nodiscard]] BARRACUDA_HD bool active(int v) const { return g_.active[v - 1] != 0; }
    [[nodiscard]] BARRACUDA_HD int cellid(int v, int jc) const { return g_.cellid[around(v, jc)]; }
    [[nodiscard]] BARRACUDA_HD int nextcell(int v, int jc) const {
        return g_.nextcell[around(v, jc)];
    }
    [[nodiscard]] BARRACUDA_HD int& updated(int v, int jc) const {
        return g_.updated[around(v, jc)];
    }
    [[nodiscard]] BARRACUDA_HD int cellv(int c, int k) const { return g_.cellv[corner(c, k)]; }
    [[nodiscard]] BARRACUDA_HD const Geomtype& geom(int c, int k) const {
        return g_.geom[corner(c, k)];
    }
    [[nodiscard]] BARRACUDA_HD int nof(int c) const { return g_.nof[c - 1]; }
    [[nodiscard]] BARRACUDA_HD int faceid(int c, int j) const { return g_.faceid[corner(c, j)]; }
    [[nodiscard]] BARRACUDA_HD int facev1(int c, int j) const { return g_.facev1[corner(c, j)]; }
    [[nodiscard]] BARRACUDA_HD int facev2(int c, int j) const { return g_.facev2[corner(c, j)]; }
    [[nodiscard]] BARRACUDA_HD float cellarea(int c) const { return g_.cellarea[c - 1]; }
    [[nodiscard]] BARRACUDA_HD float cellcx(int c) const { return g_.cellcx[c - 1]; }
    [[nodiscard]] BARRACUDA_HD float cellcy(int c) const { return g_.cellcy[c - 1]; }
    [[nodiscard]] BARRACUDA_HD int& vs(int ic) const { return vs_(ic); }
    [[nodiscard]] BARRACUDA_HD fortran::Fixed<int, Swcomm3::micmax>& stencil() const { return vs_; }

    // A cell's place in a vertex's list, and a vertex's or face's in a cell's.
    [[nodiscard]] BARRACUDA_HD static int around(int v, int jc) {
        return (SwanGridobjects::maxvertcell * (v - 1)) + (jc - 1);
    }
    [[nodiscard]] BARRACUDA_HD static int corner(int c, int k) { return (3 * (c - 1)) + (k - 1); }

private:
    const MeshView& g_;
    fortran::Fixed<int, Swcomm3::micmax>& vs_;
};

// The grid of the launch that runs this code, and its block's stencil: the
// MeshView that the CUDA backend gave the sweep (backend/cuda/sweep_arrays.cu).
#ifdef __CUDACC__
__device__ DeviceMesh device_mesh();
#endif

}  // namespace barracuda::model

// The grid as a routine of the work at a vertex reads it, from its module
// state, the sweep's: on the host the host's, on a device the launch's.
#ifdef __CUDA_ARCH__
#define BARRACUDA_MESH(sweep) (::barracuda::model::device_mesh())
#else
#define BARRACUDA_MESH(sweep) (::barracuda::model::HostMesh(*(sweep).host))
#endif
