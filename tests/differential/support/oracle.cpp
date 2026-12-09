// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "support/oracle.hpp"

#include <vector>

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)
extern int __swcomm3_MOD_mdc;
extern int __swcomm3_MOD_msc;
extern int __swcomm3_MOD_mcgrd;
extern int __swcomm3_MOD_mcmvar;
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp)

void bcuda_oracle_point_(const int* iter, const int* swpdir, const int* ix, const int* iy,
                         const int* kc);
void bcuda_oracle_sweep_(const int* iter, const int* swpdir, const float* ac2, const float* compda);
void bcuda_oracle_iteration_(const int* iter, const float* accur, const float* ac2,
                             const float* compda);
}

namespace barracuda::differential::oracle {

namespace {

struct State {
    swan::Snapshots* snapshots = nullptr;
    // The points of the current sweep, in the order SWCOMP visits them.
    std::vector<swan::GridPoint> visited;
};

State& state() {
    static State current;
    return current;
}

swan::Fields fields(const float* ac2, const float* compda) {
    return {.mdc = __swcomm3_MOD_mdc,
            .msc = __swcomm3_MOD_msc,
            .mcgrd = __swcomm3_MOD_mcgrd,
            .mcmvar = __swcomm3_MOD_mcmvar,
            .ac2 = ac2,
            .compda = compda};
}

}  // namespace

void report_to(swan::Snapshots* snapshots) {
    state() = {.snapshots = snapshots, .visited = {}};
}

}  // namespace barracuda::differential::oracle

using barracuda::differential::oracle::state;

void bcuda_oracle_point_(const int* /*iter*/, const int* /*swpdir*/, const int* ix, const int* iy,
                         const int* kc) {
    if (state().snapshots != nullptr) {
        state().visited.push_back({.ix = *ix, .iy = *iy, .kc = *kc});
    }
}

void bcuda_oracle_sweep_(const int* iter, const int* swpdir, const float* ac2,
                         const float* compda) {
    auto& current = state();
    if (current.snapshots != nullptr) {
        current.snapshots->sweep(*iter, *swpdir, current.visited,
                                 barracuda::differential::oracle::fields(ac2, compda));
    }
    current.visited.clear();
}

void bcuda_oracle_iteration_(const int* iter, const float* accur, const float* ac2,
                             const float* compda) {
    if (state().snapshots != nullptr) {
        state().snapshots->iteration(*iter, *accur,
                                     barracuda::differential::oracle::fields(ac2, compda));
    }
}
