#pragma once
// BarraCUDA: CUDA port of SWAN 41.51
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// Ported from SWAN 41.51, Copyright (C) 1993-2024
// Delft University of Technology. Modified 2026.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DELETE (swmod2.ftn): the generic interface that frees a linked list from
// its head, DELETEOPS and DELETEORQ of OUTP_DATA, and DELETEBSPC, DELETEBS
// and DELETEBGP of M_BNDSPEC. While the list's flag (LOPS, LORQ, LBFILS, LBS
// or LBGP, which SWAN reads from the module) is set, it frees the head's
// pointer array components and every later node. The head stays, with its
// other fields, and so does the flag. C++ reserves delete, hence the name.

#include <vector>

#include "model/modules.hpp"

namespace barracuda::swan {

// XQ and YQ are freed only in a point set of PSTYPE 'R'.
void delete_list(std::vector<model::Opsdat>& ops, bool lops);
void delete_list(std::vector<model::Orqdat>& orq, bool lorq);
void delete_list(std::vector<model::Bspcdat>& bspc, bool lbfils);
void delete_list(std::vector<model::Bsdat>& bs, bool lbs);
void delete_list(std::vector<model::Bgpdat>& bgp, bool lbgp);

}  // namespace barracuda::swan
