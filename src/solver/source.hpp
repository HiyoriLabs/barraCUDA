#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SOURCE (swancom1.ftn): the source terms at the point kcgrd(1) for the bins
// of the present sweep, added to the diagonal imatda and the right-hand side
// imatra of the action balance equation: bottom friction, mud, vegetation,
// turbulence, sea ice, surf breaking, wind input, whitecapping, swell
// dissipation, triads, quadruplets, Bragg scattering and the reflection
// source reflso of obstacles. On the host (model::kRecordAdddis), each process
// also adds its coefficients to its slot of dissc0/dissc1, genc0/genc1 or
// redc0/redc1. With testfl, each records its source term in the matching pl*
// array. urmstop is the point's element of SWAN's URMSTOP, which SINTGRL sets.
//
// SWAN first sets every slot to zero; the port sets only the slots of
// source_slots, and only on the host. No process writes the others, in
// SOURCE or in the QC model's FILQCM after it, so they keep the zero that
// SWMATR, which holds them, starts with.

#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

// Slots of dissc0 to redc1, one bit each: bit k - 1 of a mask is slot k.
struct SourceSlots {
    unsigned dissc0 = 0;
    unsigned dissc1 = 0;
    unsigned genc0 = 0;
    unsigned genc1 = 0;
    unsigned redc0 = 0;
    unsigned redc1 = 0;
};

// Whether SWCOMP computes the first iteration with GEN2 wind input and
// neither whitecapping nor quadruplets: a stationary run with GEN3 wind
// input that starts neither from a hot start nor from an earlier
// computation (ICOND 4).
BARRACUDA_HD inline bool gen2_first_guess(const model::Swcomm3& c3, const model::Swcomm2& c2) {
    return c3.iwind >= 3 && c3.nstatc == 0 && c2.icond != 4;
}

// Whether SOURCE may call SWINTFXNL in the computation: with IQUAD 51 to 53
// in an iteration that SWCOMP reaches, which a GEN2 first guess of one
// iteration doesn't, at a point deeper than DEPMIN. depth holds the depths
// that XNL_INIT gets, DEP2(2:MCGRD). The Ursell number and convergence may
// still keep it from calling.
inline bool xnl_possible_caller(const model::Modules& m, const float* depth, int ndepth) {
    const model::Swcomm3& c3 = m.swcomm3;
    if (c3.iquad < 51 || c3.iquad > 53) {
        return false;
    }
    if (c3.itermx < 1 || (c3.itermx == 1 && gen2_first_guess(c3, m.swcomm2))) {
        return false;
    }
    for (int i = 0; i < ndepth; ++i) {
        // SWOMPU skips a point whose depth is at most DEPMIN.
        if (!(depth[i] <= c3.depmin)) {
            return true;
        }
    }
    return false;
}

// The slots that the processes switched on in c3 add to, and those that the
// computation's GEN2 first guess added to: ADDDIS reads every slot, so the
// iterations after the first guess must clear those too.
BARRACUDA_HD SourceSlots source_slots(const model::Swcomm3& c3, const model::Swcomm2& c2);

BARRACUDA_HD void source(
    model::Sweep& m, fortran::Io& io, int iter, int ix, int iy, int swpdir, const float* kwave_,
    const float* spcsig_, const float* ecos_, const float* esin_, const float* ac2_,
    const float* dep2_, float* imatda_, float* imatra_, float abrbot, float kmespc, float smespc,
    const float* ubot_, float& ufric, const float* ux2_, const float* uy2_, const int* idcmin_,
    const int* idcmax_, int iddlow, int iddtop, int idwmin, int idwmax, int isstop, float* plwnds_,
    float* plwndd_, float* plwcap_, float* plbtfr_, float* plswel_, float* plwbrk_, float* plnl4s_,
    float* plnl4d_, float* plvegt_, float* plturb_, float* plmud_, float* plice_, float* plbrag_,
    float* pltri_, float hs, float etot, float qbloc, float thetaw, float hm, float& fpm,
    float wind10, float& etotw, bool* groww_, float* alimw_, float smebrk, float kteta,
    float& snlc1, float& dal1, float& dal2, float& dal3, float* ue_, float* sa1_, float* sa2_,
    float* da1c_, float* da1p_, float* da1m_, float* da2c_, float* da2p_, float* da2m_,
    float* sfnl_, float* dsnl_, float* memnl4_, int* wwint_, float* wwawg_, float* wwswg_,
    const float* cgo_, float* ustar_, float* zelen_, const float* spcdir_, const bool* anywnd_,
    const float* dmw_, float* fbd_, float* membrg_, const float* cas_, const float* qtl1_,
    const float* qtl2_, float* memsina_, float* memsinb_, float* dissc0_, float* dissc1_,
    float* genc0_, float* genc1_, float* redc0_, float* redc1_, float& xis, float* frcoef_, int it,
    const float* npla2_, const float* turbv2_, const float* mudl2_, const float* aice2_,
    const float* hice2_, const float* ursell_, const bool* anybin_, const float* reflso_,
    float* tauwv_, const float* biphas_, float urmstop);
BARRACUDA_SWEEP_HOST(source)

}  // namespace barracuda::swan
