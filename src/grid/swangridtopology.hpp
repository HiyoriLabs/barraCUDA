#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanGridTopology (SwanGridTopology.ftn90) builds GRIDOBJECT, the vertices,
// cells and faces of an unstructured grid with their attributes, from
// SwanGriddata's coordinates, boundary markers, KVERTC and KVERTF, with
// SwanGridVert, SwanGridCell and SwanGridFace, which only it calls, and
// prints the grid's size with SwanPrintGridInfo.
//
// SWAN allocates GRIDOBJECT's arrays without setting every component: the
// cells of a vertex past its NOC, the geometry and faces of a cell past its
// three vertices, the faces' other attributes in a cell, the vertices'
// UPDATED, FULLUPDATED and attributes VERTF1, VERTF2 and BPOL, and the
// cells' UPDATED. Here they are zero, as the memory a large ALLOCATE takes
// from the system is; SwanCompUnstruc reads a vertex's UPDATED past its NOC.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swangridtopology(model::Modules& m, fortran::Io& io);

void swangridvert(model::Modules& m, fortran::Io& io, int nverts, const float* xcugrd_,
                  const float* ycugrd_, const int* vmark_);

void swangridcell(model::Modules& m, fortran::Io& io, int ncells, int nverts, const float* xcugrd_,
                  const float* ycugrd_, const int* kvertc_);

void swangridface(model::Modules& m, fortran::Io& io, int nfaces, int ncells, int nverts,
                  const float* xcugrd_, const float* ycugrd_, const int* kvertf_);

void swanprintgridinfo(model::Modules& m, fortran::Io& io);

}  // namespace barracuda::swan
