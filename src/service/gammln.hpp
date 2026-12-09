#pragma once

// GAMMLN (swanser.ftn): the natural logarithm of the Gamma function of xx,
// from Numerical Recipes, evaluated in double precision.

#include "mathlib/hd.hpp"

namespace barracuda::swan {

BARRACUDA_HD float gammln(float xx);

}  // namespace barracuda::swan
