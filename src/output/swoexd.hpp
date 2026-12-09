#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SWOEXD (swanout1.ftn): the output quantities that need no spectrum, at the
// mip output locations (xc, yc) in computational grid coordinates, into the
// columns voqr of voq(mip, *) that oqproc selects: the distance along the
// locations, and by SWIPOL from the fields in compda (MCGRD, MCMVAR) the
// depth, current, orbital velocities, dissipations and other source terms,
// wind, setup, ice, friction, water and bottom levels; the time, constant
// fields and exception values where SWAN keeps no field. The user
// coordinates in voq(*, 1:2) get XOFFS and YOFFS back. In a parallel run
// ionod gets INODE for the locations in this node's subdomain, and on an
// unstructured grid, unless the locations are its vertices, FOR opens the
// unformatted file output.set-<INODE>, which gets irq and the node's
// locations. force (nverts, 2) serves only unstructured grids.

#include <string_view>

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

void swoexd(model::Modules& m, fortran::Io& io, std::string_view rtype, const bool* oqproc_,
            int mip, const float* xc_, const float* yc_, const int* voqr_, float* voq_,
            const float* compda_, const int* kgrpnt_, const float* force_, const bool* cross_,
            int* ionod_, int irq);

}  // namespace barracuda::swan
