#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// SPROXY (swancom5.ftn): the propagation velocities cax and cay in geographic
// space at the icmax points of the computational stencil: the group velocity
// cgo along each direction, reduced by diffraction (DIFPARAM) and with the
// current ux2, uy2 added.

#include <cstddef>

#include "fortran/array.hpp"
#include "fortran/io.hpp"
#include "mathlib/hd.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"

namespace barracuda::swan {

BARRACUDA_HD void sproxy(model::Sweep& m, fortran::Io& io, float* cax_, float* cay_,
                         const float* cgo_, const float* ecos_, const float* esin_,
                         const float* ux2_, const float* uy2_, int swpdir);
BARRACUDA_SWEEP_HOST(sproxy)

// One component of the propagation velocities, CAX or CAY, at the points of
// the stencil, (id, is, ic), as SPROXY gives them: at the centre (IC 1) from
// SPROXY's plane, and at the stencil's other points made where they're read,
// with SPROXY's operations in their order. A device's SPROXY makes only the
// centre's plane, and SWOMPU gives these to the routines that read the
// others.
class StencilVelocities {
public:
    // For the stencil of c3: the centre's velocities centre (MDC x MSC), the
    // group velocities cgo (MSC x ICMAX), the direction cosines or sines dir
    // (MDC), the diffraction parameter DIFPARAM difparam (MCGRD), which only
    // diffraction reads, and the current's component, UX2 or UY2 (MCGRD).
    BARRACUDA_HD StencilVelocities(const model::Swcomm3& c3, const float* centre, const float* cgo,
                                   const float* dir, const float* difparam, const float* current)
        : centre_(centre),
          cgo_(cgo),
          dir_(dir),
          mdc_(c3.mdc),
          msc_(c3.msc),
          diffracted_(c3.idiffr == 1 && c3.pdiffr(3) != 0.F),
          shifted_(c3.icur == 1) {
        for (int ic = 2; ic <= c3.icmax; ++ic) {
            const int indx = c3.kcgrd(ic);
            dummy_(ic) = indx <= 1;
            if (diffracted_ && !dummy_(ic)) {
                scale_(ic) = difparam[indx - 1];
            }
            if (shifted_ && !dummy_(ic)) {
                shift_(ic) = current[indx - 1];
            }
        }
    }

    BARRACUDA_HD float operator()(int id, int is, int ic) const {
        if (ic == 1) {
            return centre_[(id - 1) + static_cast<std::ptrdiff_t>(is - 1) * mdc_];
        }
        if (dummy_(ic)) {
            return 0.F;
        }
        float v = cgo_[(is - 1) + static_cast<std::ptrdiff_t>(ic - 1) * msc_] * dir_[id - 1];
        if (diffracted_) {
            v = v * scale_(ic);
        }
        if (shifted_) {
            v = v + shift_(ic);
        }
        return v;
    }

private:
    const float* centre_;
    const float* cgo_;
    const float* dir_;
    int mdc_;
    int msc_;
    bool diffracted_;
    bool shifted_;
    fortran::Fixed<bool, model::Swcomm3::micmax> dummy_{};
    fortran::Fixed<float, model::Swcomm3::micmax> scale_{};
    fortran::Fixed<float, model::Swcomm3::micmax> shift_{};
};

}  // namespace barracuda::swan
