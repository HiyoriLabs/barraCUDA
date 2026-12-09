// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// Ported from swmod2.ftn: DELETEOPS and DELETEORQ (OUTP_DATA), DELETEBSPC,
// DELETEBS and DELETEBGP (M_BNDSPEC). Each recursion along NEXT... frees the
// later nodes, which the list model drops with resize(1).

#include "program/delete.hpp"

namespace barracuda::swan {

void delete_list(std::vector<model::Opsdat>& ops, bool lops) {
    if (lops) {
        model::Opsdat& head = ops.front();
        head.xp.deallocate();
        head.yp.deallocate();
        if (head.pstype == "R") {
            head.xq.deallocate();
        }
        if (head.pstype == "R") {
            head.yq.deallocate();
        }
        ops.resize(1);
    }
}

void delete_list(std::vector<model::Orqdat>& orq, bool lorq) {
    if (lorq) {
        model::Orqdat& head = orq.front();
        head.ivtyp.deallocate();
        head.fac.deallocate();
        orq.resize(1);
    }
}

void delete_list(std::vector<model::Bspcdat>& bspc, bool lbfils) {
    if (lbfils) {
        model::Bspcdat& head = bspc.front();
        head.bsploc.deallocate();
        head.bspdir.deallocate();
        head.bspfrq.deallocate();
        bspc.resize(1);
    }
}

void delete_list(std::vector<model::Bsdat>& bs, bool lbs) {
    if (lbs) {
        bs.resize(1);
    }
}

void delete_list(std::vector<model::Bgpdat>& bgp, bool lbgp) {
    if (lbgp) {
        bgp.resize(1);
    }
}

}  // namespace barracuda::swan
