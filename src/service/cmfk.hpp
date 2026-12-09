#pragma once

// The passes of FFTPACK 5.1's complex transforms of LOT sequences
// (fftpack51.ftn90), backward (...KB) and forward (...KF, which also scales
// by 1/N in its last pass), for factors 2, 3, 4 and 5 (CMF2KB to CMF5KF) and
// any other factor ip (CMFGKB and CMFGKF). A pass reads the sequences from cc
// and writes them to ch, with steps im1 and in1 between sequences and between
// their elements in cc, and im2 and in2 in ch, or, in a transform's only
// pass (ido 1 and na 0), works in place in cc. wa is the pass's table from
// R8_TABLES. cc and ch hold each complex element as its real and imaginary
// parts. CMFGKB and CMFGKF take each array twice, as cc and cc1 and as ch
// and ch1, in the shapes of their two kinds of loops. Both backends run them.

#include "mathlib/hd.hpp"

namespace barracuda::swan {

BARRACUDA_HD void cmf2kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf2kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf3kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf3kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf4kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf4kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf5kb(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmf5kf(int lot, int ido, int l1, int na, double* cc_, int im1, int in1,
                         double* ch_, int im2, int in2, const double* wa_);
BARRACUDA_HD void cmfgkb(int lot, int ido, int ip, int l1, int lid, int na, double* cc_,
                         double* cc1_, int im1, int in1, double* ch_, double* ch1_, int im2,
                         int in2, const double* wa_);
BARRACUDA_HD void cmfgkf(int lot, int ido, int ip, int l1, int lid, int na, double* cc_,
                         double* cc1_, int im1, int in1, double* ch_, double* ch1_, int im2,
                         int in2, const double* wa_);

}  // namespace barracuda::swan
