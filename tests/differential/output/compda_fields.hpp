#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The COMPDA columns SWOEXD reads: those of the fields SWAN always has, and
// those of the fields it keeps only in some runs, J index 1 otherwise.

#include <array>

#include "model/modules.hpp"

namespace barracuda::swan::testing {

using CompdaField = int model::Swcomm3::*;

inline constexpr std::array<CompdaField, 19> kCompdaFields{
    &model::Swcomm3::jdp2,   &model::Swcomm3::jvx2,   &model::Swcomm3::jvy2,
    &model::Swcomm3::jubot,  &model::Swcomm3::jdiss,  &model::Swcomm3::jaice2,
    &model::Swcomm3::jqb,    &model::Swcomm3::jwx2,   &model::Swcomm3::jwy2,
    &model::Swcomm3::jdhs,   &model::Swcomm3::jdtm,   &model::Swcomm3::jleak,
    &model::Swcomm3::jsetup, &model::Swcomm3::jursel, &model::Swcomm3::jbiph,
    &model::Swcomm3::jastd2, &model::Swcomm3::jfrc2,  &model::Swcomm3::jwlv2,
    &model::Swcomm3::jbotlv};
inline constexpr std::array<CompdaField, 29> kOptionalCompdaFields{
    &model::Swcomm3::jpbot,  &model::Swcomm3::jdsxb,  &model::Swcomm3::jdsxs,
    &model::Swcomm3::jdsxw,  &model::Swcomm3::jdsxv,  &model::Swcomm3::jdsxt,
    &model::Swcomm3::jdsxm,  &model::Swcomm3::jdsxl,  &model::Swcomm3::jdsxi,
    &model::Swcomm3::jhice2, &model::Swcomm3::jgenr,  &model::Swcomm3::jgsxw,
    &model::Swcomm3::jreds,  &model::Swcomm3::jrsxq,  &model::Swcomm3::jrsxt,
    &model::Swcomm3::jrsxb,  &model::Swcomm3::jrsxc,  &model::Swcomm3::jtran,
    &model::Swcomm3::jtsxg,  &model::Swcomm3::jtsxt,  &model::Swcomm3::jtsxs,
    &model::Swcomm3::jrads,  &model::Swcomm3::jnpla2, &model::Swcomm3::jturb2,
    &model::Swcomm3::jgamma, &model::Swcomm3::justar, &model::Swcomm3::jzel,
    &model::Swcomm3::jtauw,  &model::Swcomm3::jcdrag};

}  // namespace barracuda::swan::testing
