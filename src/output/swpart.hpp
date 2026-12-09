#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Module SWPARTMD (SwanSpectPart.ftn): spectral partitioning after Hanson and
// Phillips (2001), as WAVEWATCH III's w3partmd does it, with W3ODATMD's
// parameters.

#include "fortran/io.hpp"
#include "model/modules.hpp"

namespace barracuda::swan {

// W3ODATMD: the levels of the watershed, the smallest wave height of a
// partition, the factor of the wind speed that bounds the wind sea, the
// fraction of a partition under it that makes it wind sea, and whether the
// wind sea partitions combine.
inline constexpr int kIhmax = 100;
inline constexpr float kHspmin = 0.05F;
inline constexpr float kWsmult = 1.7F;
inline constexpr float kWscut = 0.333F;
inline constexpr bool kFlcomb = false;

// SWPART: partitions the spectrum spec (MSC, MDC), with the wind speed uabs
// and direction udir in degrees, the depth and the wave numbers wn (MSC), and
// gives np partitions in xp (7, 0:dimxp): the significant wave height, peak
// period, mean wave length, mean direction, directional spread, wind sea
// fraction and steepness, of the whole spectrum in column 0 and of each
// partition after it, the wind sea first, then by wave height.
void swpart(model::Modules& m, fortran::Io& io, const float* spec_, float uabs, float udir,
            float depth, const float* wn_, const float* spcsig_, const float* spcdir_, int& np,
            float* xp_, int dimxp);

// PTSORT: ind (MSC*MDC), the bins in increasing order of their levels imi,
// each from 1 to ihmax, and in their order within a level.
void ptsort(model::Modules& m, const int* imi_, int* ind_, int ihmax);

// PTNGHB: the neighbours of each spectral bin, NEIGH (9, MSC*MDC) of module
// SWPARTMD, its last row their count, made again only when MSC or MDC
// changed since the last call.
void ptnghb(model::Modules& m, fortran::Io& io);

// PT_FLD: the watershed of the levels imi, in the order ind, of the spectrum
// zp: imo (MSC*MDC) labels each bin with its partition, from 1 to npart.
void pt_fld(model::Modules& m, fortran::Io& io, const int* imi_, const int* ind_, int* imo_,
            const float* zp_, int& npart);

// PTMEAN: the parameters of the whole spectrum zp and of its npi partitions
// imo, in xp (7, 0:dimxp) as SWPART gives them, for the npo partitions whose
// wave height reaches kHspmin; pmap (dimxp) maps each to its label.
void ptmean(model::Modules& m, fortran::Io& io, int npi, const int* imo_, const float* zp_,
            float depth, float uabs, float udir, const float* wn_, const float* spcsig_,
            const float* spcdir_, int& npo, float* xp_, int dimxp, int* pmap_);

}  // namespace barracuda::swan
