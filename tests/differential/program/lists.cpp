// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "lists.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <type_traits>

#include "fortran/array.hpp"

extern "C" int lists_array_get(int component, int n, int* lower, int* upper, void** address);

namespace barracuda::differential::program {
namespace {

// lists_bridge.f90's numbers for XQ and YQ.
constexpr int kOpsXq = 3;
constexpr int kOpsYq = 4;

bool coin(Rng& rng) {
    return std::bernoulli_distribution(0.5)(rng);
}

int integer(Rng& rng, int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
}

float real(Rng& rng) {
    return std::uniform_real_distribution<float>(-1000.F, 1000.F)(rng);
}

// An array of 0 to 5 drawn elements from 1, unallocated unless wanted.
template <typename T>
fortran::Array<T, 1> drawn(Rng& rng, bool wanted) {
    fortran::Array<T, 1> a;
    if (wanted) {
        a.allocate({integer(rng, 0, 5)});
        for (fortran::Index i = 0; i < a.size(); ++i) {
            if constexpr (std::is_same_v<T, int>) {
                a.data()[i] = integer(rng, -100, 100);
            } else {
                a.data()[i] = real(rng);
            }
        }
    }
    return a;
}

}  // namespace

void fill_lists(model::Modules& m, Rng& rng, int nodes, char pstype, bool draw, bool allocate) {
    const auto wanted = [&] { return draw ? coin(rng) : allocate; };
    auto& o = m.outp_data;
    auto& b = m.m_bndspec;
    o.fops.assign(1, {});
    o.forq.assign(1, {});
    b.fbndfil.assign(1, {});
    b.fbs.assign(1, {});
    b.fbgp.assign(1, {});
    for (int n = 1; n <= nodes; ++n) {
        if (n > 1) {
            o.fops.emplace_back();
            o.forq.emplace_back();
            b.fbndfil.emplace_back();
            b.fbs.emplace_back();
            b.fbgp.emplace_back();
        }
        model::Opsdat& ops = o.fops.back();
        const char type =
            n == 1 ? pstype : kPstypes[static_cast<std::size_t>(n) % (kPstypes.size() - 1)];
        ops.pstype = std::string(1, type);
        ops.psname = "SET" + std::to_string(n);
        ops.opi(1) = n;
        ops.opi(2) = -n;
        for (int i = 1; i <= 5; ++i) {
            ops.opr(i) = real(rng);
        }
        ops.mip = integer(rng, 0, 5);
        ops.xp = drawn<float>(rng, wanted());
        ops.yp = drawn<float>(rng, wanted());
        ops.xq = drawn<float>(rng, wanted());
        ops.yq = drawn<float>(rng, wanted());

        model::Orqdat& orq = o.forq.back();
        orq.rqtype = "BLK";
        orq.psname = ops.psname;
        for (int i = 1; i <= 4; ++i) {
            orq.oqi(i) = integer(rng, -10, 10);
        }
        orq.oqr(1) = 1.5 * n;
        orq.oqr(2) = -0.25 * n;
        orq.ivtyp = drawn<int>(rng, wanted());
        orq.fac = drawn<float>(rng, wanted());

        model::Bspcdat& bspc = b.fbndfil.back();
        for (int i = 1; i <= 20; ++i) {
            bspc.bfiled(i) = integer(rng, -50, 50);
        }
        bspc.bsploc = drawn<int>(rng, wanted());
        bspc.bspdir = drawn<float>(rng, wanted());
        bspc.bspfrq = drawn<float>(rng, wanted());

        model::Bsdat& bs = b.fbs.back();
        bs.nbs = n;
        bs.fshape = integer(rng, -3, 3);
        bs.dshape = integer(rng, 1, 2);
        for (int i = 1; i <= 4; ++i) {
            bs.spparm(i) = real(rng);
        }

        model::Bgpdat& bgp = b.fbgp.back();
        for (int i = 1; i <= 6; ++i) {
            bgp.bgp(i) = integer(rng, -9, 99);
        }
    }
}

void set_flags(model::Modules& m, bool value) {
    m.outp_data.lops = value;
    m.outp_data.lorq = value;
    m.m_bndspec.lbfils = value;
    m.m_bndspec.lbs = value;
    m.m_bndspec.lbgp = value;
}

void load_q(model::Modules& m) {
    int n = 0;
    for (model::Opsdat& node : m.outp_data.fops) {
        ++n;
        for (const int component : {kOpsXq, kOpsYq}) {
            fortran::Array<float, 1>& a = component == kOpsXq ? node.xq : node.yq;
            std::array<int, 2> lower{};
            std::array<int, 2> upper{};
            void* address = nullptr;
            a.deallocate();
            if (lists_array_get(component, n, lower.data(), upper.data(), &address) == 0) {
                continue;
            }
            a.allocate({fortran::Bounds{lower[0], upper[0]}});
            if (a.size() > 0) {
                std::memcpy(a.data(), address, sizeof(float) * static_cast<std::size_t>(a.size()));
            }
        }
    }
}

}  // namespace barracuda::differential::program
