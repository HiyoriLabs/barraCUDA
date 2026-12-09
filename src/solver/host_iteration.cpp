// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "solver/host_iteration.hpp"

#include "fortran/array.hpp"
#include "solver/iteration.hpp"
#include "solver/saccur.hpp"
#include "solver/swstpc.hpp"

namespace barracuda::swan {

void start_iteration_on_host(const model::Modules& m, const Computation& c) {
    for (int ip = 1; ip <= m.swcomm3.mcgrd; ++ip) {
        start_iteration(m.swcomm3, m.ocpcomm4.itest, c, ip);
    }
}

float stopping_criterion_on_host(model::Modules& m, fortran::Io& io, const Computation& c,
                                 StoppingCriterion criterion) {
    const auto& c3 = m.swcomm3;
    const Convergence& v = c.convergence;
    const fortran::ArrayView<float, 2> compda(c.compda, {c3.mcgrd, c3.mcmvar});
    float accur = 0.F;
    if (criterion == StoppingCriterion::kAccur) {
        saccur(m, io, &compda(1, c3.jdp2), c.kgrpnt, c.xytst, c.ac2, c.spcsig, accur, v.hsacc1,
               v.hsacc2, v.sacc1, v.sacc2, &compda(1, c3.jdhs), &compda(1, c3.jdtm), c.i1myc,
               c.i2myc);
    } else {
        swstpc(m, io, v.hsacc0, v.hsacc1, v.hsacc2, v.sacc0, v.sacc1, v.sacc2, v.hsdifc, v.tmdifc,
               &compda(1, c3.jdhs), &compda(1, c3.jdtm), &compda(1, c3.jdp2), accur, c.i1myc,
               c.i2myc);
    }
    return accur;
}

}  // namespace barracuda::swan
