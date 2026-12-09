// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// NUMSTR against the reference. Only the blank result, for IVAL = INAN and
// RVAL = RNAN, is tested: the other two branches write to an internal file,
// which needs the I/O runtime.

#include <gtest/gtest.h>

#include <cstddef>
#include <string_view>

#include "fortran/character.hpp"
#include "grid/numstr.hpp"
#include "model/modules.hpp"

extern "C" void numstr_(char* result, std::size_t result_len, const int* ival, const float* rval,
                        const char* form, std::size_t form_len);

namespace barracuda::swan {
namespace {

TEST(Numstr, BlankForNoValue) {
    const int ival = model::Ocpcomm4::inan;
    const float rval = model::Ocpcomm4::rnan;
    for (const char* text : {"(I6)", "(F10.2)", "(1PE12.4)"}) {
        const fortran::Character<20> form = std::string_view(text);
        const fortran::Character<20> port = numstr(ival, rval, form.view());
        fortran::Character<20> ref("ref result is overwritten");
        numstr_(ref.data(), fortran::Character<20>::len(), &ival, &rval, form.data(),
                fortran::Character<20>::len());
        EXPECT_EQ(port.view(), ref.view()) << "form " << text;
    }
}

}  // namespace
}  // namespace barracuda::swan
