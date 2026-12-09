#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SwanReadGrid (SwanReadGrid.ftn90) reads an unstructured grid with the
// reader of its generator (SwanGriddata's GRID_GENERATOR): SwanReadADCGrid
// (ADCIRC's fort.14, with the bottom), SwanReadTriangleGrid (Triangle's
// <basenm>.node and .ele) or SwanReadEasymeshGrid (Easymesh's <basenm>.n and
// .e). It then shifts the vertices to the first one as origin, as SWDIM does
// a curvilinear grid, and finds the grid's extent. SWAN passes the length of
// basenm, LENFNM, as an argument too; here it is the length of its type.

#include "fortran/character.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

using GridFileName = fortran::Character<model::Ocpcomm2::lenfnm>;

void swanreadgrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm);

void swanreadadcgrid(model::Modules& m, fortran::Io& io);

void swanreadtrianglegrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm);

void swanreadeasymeshgrid(model::Modules& m, fortran::Io& io, const GridFileName& basenm);

}  // namespace barracuda::swan
