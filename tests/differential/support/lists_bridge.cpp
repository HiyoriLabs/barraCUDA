// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The C++ half of lists_bridge.f90, which numbers nodes from 1 at the head.

#include "lists_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "modules_bridge_detail.hpp"

extern "C" {
int lists_ops_count();
int lists_orq_count();
int lists_bspc_count();
int lists_bs_count();
int lists_bgp_count();
int lists_obst_count();
void lists_ops_resize(int count);
void lists_orq_resize(int count);
void lists_bspc_resize(int count);
void lists_bs_resize(int count);
void lists_bgp_resize(int count);
void lists_obst_resize(int count);
void lists_ops_get(int n, char* pstype, char* psname, int* opi, float* opr, int* mip);
void lists_ops_set(int n, const char* pstype, const char* psname, const int* opi, const float* opr,
                   int mip);
void lists_orq_get(int n, char* rqtype, char* psname, int* oqi, double* oqr);
void lists_orq_set(int n, const char* rqtype, const char* psname, const int* oqi,
                   const double* oqr);
void lists_bspc_get(int n, int* bfiled);
void lists_bspc_set(int n, const int* bfiled);
void lists_bs_get(int n, int* nbs, int* fshape, int* dshape, float* spparm);
void lists_bs_set(int n, int nbs, int fshape, int dshape, const float* spparm);
void lists_bgp_get(int n, int* bgp);
void lists_bgp_set(int n, const int* bgp);
void lists_obst_get(int n, int* trtype, float* trcoef, int* rftyp, float* rfcoef, int* fbtyp,
                    float* fbcoef, int* igtyp, float* igcoef, int* ncrpts);
void lists_obst_set(int n, int trtype, const float* trcoef, const int* rftyp, const float* rfcoef,
                    const int* fbtyp, const float* fbcoef, int igtyp, const float* igcoef,
                    int ncrpts);
int lists_array_get(int component, int n, int* lower, int* upper, void** address);
void* lists_array_allocate(int component, int n, const int* lower, const int* upper);
}

namespace barracuda::differential::detail {
namespace {

// lists_bridge.f90's numbers for the pointer array components.
enum Component : std::uint8_t {
    kOpsXp = 1,
    kOpsYp,
    kOpsXq,
    kOpsYq,
    kOrqIvtyp,
    kOrqFac,
    kBspcBsploc,
    kBspcBspdir,
    kBspcBspfrq,
    kObstTrcf1d,
    kObstTrcf2d,
    kObstIgfrqd,
    kObstXcrp,
    kObstYcrp,
};

// Calls f(n, node) for every node, n counting from 1.
template <typename List, typename F>
void each(List& list, F f) {
    int n = 0;
    for (auto& node : list) {
        f(++n, node);
    }
}

template <typename Node>
int count(const std::vector<Node>& list) {
    return static_cast<int>(list.size());
}

std::size_t nodes(int count) {
    return static_cast<std::size_t>(count);
}

// a must be unallocated.
template <typename T, std::size_t Rank>
void load_array(int component, int n, fortran::Array<T, Rank>& a) {
    std::array<int, 2> lower{};
    std::array<int, 2> upper{};
    void* address = nullptr;
    if (lists_array_get(component, n, lower.data(), upper.data(), &address) == 0) {
        return;
    }
    std::array<fortran::Bounds, Rank> bounds;
    for (std::size_t d = 0; d < Rank; ++d) {
        bounds[d] = fortran::Bounds{lower[d], upper[d]};
    }
    a.allocate(bounds);
    if (a.size() > 0) {
        std::memcpy(a.data(), address, sizeof(T) * static_cast<std::size_t>(a.size()));
    }
}

// The component must be nullified, as a resize leaves it.
template <typename T, std::size_t Rank>
void store_array(const fortran::Array<T, Rank>& a, int component, int n) {
    if (!a.allocated()) {
        return;
    }
    std::array<int, 2> lower{1, 1};
    std::array<int, 2> upper{0, 0};
    for (std::size_t d = 0; d < Rank; ++d) {
        lower[d] = static_cast<int>(a.lbound(d));
        upper[d] = static_cast<int>(a.ubound(d));
    }
    void* address = lists_array_allocate(component, n, lower.data(), upper.data());
    if (a.size() > 0) {
        std::memcpy(address, a.data(), sizeof(T) * static_cast<std::size_t>(a.size()));
    }
}

// Labels a node's fields LABEL[i]%FIELD, i counting from 0 as the vector does.
template <typename Node, typename Compare>
void compare_list(const char* label, const std::vector<Node>& a, const std::vector<Node>& b,
                  std::vector<std::string>& out, Compare compare_nodes) {
    if (a.size() != b.size()) {
        out.push_back(std::string(label) + ": " + std::to_string(a.size()) + " vs " +
                      std::to_string(b.size()) + " nodes");
    }
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        compare_nodes(std::string(label) + "[" + std::to_string(i) + "]%", a[i], b[i]);
    }
}

}  // namespace

void load_lists(model::Modules& m) {
    m.outp_data.fops.assign(nodes(lists_ops_count()), {});
    each(m.outp_data.fops, [](int n, model::Opsdat& node) {
        lists_ops_get(n, node.pstype.data(), node.psname.data(), node.opi.data(), node.opr.data(),
                      &node.mip);
        load_array(kOpsXp, n, node.xp);
        load_array(kOpsYp, n, node.yp);
        if (node.pstype == "R") {
            load_array(kOpsXq, n, node.xq);
            load_array(kOpsYq, n, node.yq);
        }
    });
    m.outp_data.forq.assign(nodes(lists_orq_count()), {});
    each(m.outp_data.forq, [](int n, model::Orqdat& node) {
        lists_orq_get(n, node.rqtype.data(), node.psname.data(), node.oqi.data(), node.oqr.data());
        load_array(kOrqIvtyp, n, node.ivtyp);
        load_array(kOrqFac, n, node.fac);
    });
    m.m_bndspec.fbndfil.assign(nodes(lists_bspc_count()), {});
    each(m.m_bndspec.fbndfil, [](int n, model::Bspcdat& node) {
        lists_bspc_get(n, node.bfiled.data());
        load_array(kBspcBsploc, n, node.bsploc);
        load_array(kBspcBspdir, n, node.bspdir);
        load_array(kBspcBspfrq, n, node.bspfrq);
    });
    m.m_bndspec.fbs.assign(nodes(lists_bs_count()), {});
    each(m.m_bndspec.fbs, [](int n, model::Bsdat& node) {
        lists_bs_get(n, &node.nbs, &node.fshape, &node.dshape, node.spparm.data());
    });
    m.m_bndspec.fbgp.assign(nodes(lists_bgp_count()), {});
    each(m.m_bndspec.fbgp, [](int n, model::Bgpdat& node) { lists_bgp_get(n, node.bgp.data()); });
    m.m_obsta.fobstac.assign(nodes(lists_obst_count()), {});
    each(m.m_obsta.fobstac, [](int n, model::Obstdat& node) {
        std::array<int, 3> rftyp{};
        std::array<int, 2> fbtyp{};
        lists_obst_get(n, &node.trtype, node.trcoef.data(), rftyp.data(), node.rfcoef.data(),
                       fbtyp.data(), node.fbcoef.data(), &node.igtyp, node.igcoef.data(),
                       &node.ncrpts);
        node.rftyp1 = rftyp[0];
        node.rftyp2 = rftyp[1];
        node.rftyp3 = rftyp[2];
        node.fbtyp1 = fbtyp[0];
        node.fbtyp2 = fbtyp[1];
        load_array(kObstTrcf1d, n, node.trcf1d);
        load_array(kObstTrcf2d, n, node.trcf2d);
        load_array(kObstIgfrqd, n, node.igfrqd);
        load_array(kObstXcrp, n, node.xcrp);
        load_array(kObstYcrp, n, node.ycrp);
    });
}

void store_lists(const model::Modules& m) {
    lists_ops_resize(count(m.outp_data.fops));
    each(m.outp_data.fops, [](int n, const model::Opsdat& node) {
        lists_ops_set(n, node.pstype.data(), node.psname.data(), node.opi.data(), node.opr.data(),
                      node.mip);
        store_array(node.xp, kOpsXp, n);
        store_array(node.yp, kOpsYp, n);
        store_array(node.xq, kOpsXq, n);
        store_array(node.yq, kOpsYq, n);
    });
    lists_orq_resize(count(m.outp_data.forq));
    each(m.outp_data.forq, [](int n, const model::Orqdat& node) {
        lists_orq_set(n, node.rqtype.data(), node.psname.data(), node.oqi.data(), node.oqr.data());
        store_array(node.ivtyp, kOrqIvtyp, n);
        store_array(node.fac, kOrqFac, n);
    });
    lists_bspc_resize(count(m.m_bndspec.fbndfil));
    each(m.m_bndspec.fbndfil, [](int n, const model::Bspcdat& node) {
        lists_bspc_set(n, node.bfiled.data());
        store_array(node.bsploc, kBspcBsploc, n);
        store_array(node.bspdir, kBspcBspdir, n);
        store_array(node.bspfrq, kBspcBspfrq, n);
    });
    lists_bs_resize(count(m.m_bndspec.fbs));
    each(m.m_bndspec.fbs, [](int n, const model::Bsdat& node) {
        lists_bs_set(n, node.nbs, node.fshape, node.dshape, node.spparm.data());
    });
    lists_bgp_resize(count(m.m_bndspec.fbgp));
    each(m.m_bndspec.fbgp,
         [](int n, const model::Bgpdat& node) { lists_bgp_set(n, node.bgp.data()); });
    lists_obst_resize(count(m.m_obsta.fobstac));
    each(m.m_obsta.fobstac, [](int n, const model::Obstdat& node) {
        const std::array<int, 3> rftyp{node.rftyp1, node.rftyp2, node.rftyp3};
        const std::array<int, 2> fbtyp{node.fbtyp1, node.fbtyp2};
        lists_obst_set(n, node.trtype, node.trcoef.data(), rftyp.data(), node.rfcoef.data(),
                       fbtyp.data(), node.fbcoef.data(), node.igtyp, node.igcoef.data(),
                       node.ncrpts);
        store_array(node.trcf1d, kObstTrcf1d, n);
        store_array(node.trcf2d, kObstTrcf2d, n);
        store_array(node.igfrqd, kObstIgfrqd, n);
        store_array(node.xcrp, kObstXcrp, n);
        store_array(node.ycrp, kObstYcrp, n);
    });
}

void list_differences(const model::Modules& a, const model::Modules& b,
                      std::vector<std::string>& out) {
    compare_list("OUTP_DATA::FOPS", a.outp_data.fops, b.outp_data.fops, out,
                 [&out](const std::string& at, const model::Opsdat& x, const model::Opsdat& y) {
                     compare_bytes((at + "PSTYPE").c_str(), x.pstype, y.pstype, out);
                     compare_bytes((at + "PSNAME").c_str(), x.psname, y.psname, out);
                     // SWAN leaves OPI and OPR undefined in a curve, a set of
                     // points or rays and the unstructured grid, and MIP in
                     // a frame or subgrid, and never sets them later.
                     const bool sets_points =
                         x.pstype == "C" || x.pstype == "P" || x.pstype == "R" || x.pstype == "U";
                     if (!sets_points) {
                         compare_elements((at + "OPI").c_str(), x.opi, y.opi, out);
                         compare_elements((at + "OPR").c_str(), x.opr, y.opr, out);
                     }
                     if (x.pstype != "F" && x.pstype != "H") {
                         compare_scalar((at + "MIP").c_str(), x.mip, y.mip, out);
                     }
                     compare_allocatable((at + "XP").c_str(), x.xp, y.xp, out);
                     compare_allocatable((at + "YP").c_str(), x.yp, y.yp, out);
                     compare_allocatable((at + "XQ").c_str(), x.xq, y.xq, out);
                     compare_allocatable((at + "YQ").c_str(), x.yq, y.yq, out);
                 });
    compare_list("OUTP_DATA::FORQ", a.outp_data.forq, b.outp_data.forq, out,
                 [&out](const std::string& at, const model::Orqdat& x, const model::Orqdat& y) {
                     compare_bytes((at + "RQTYPE").c_str(), x.rqtype, y.rqtype, out);
                     compare_bytes((at + "PSNAME").c_str(), x.psname, y.psname, out);
                     // SWAN sets OQI(4), the layout, only in block output.
                     if (x.rqtype.substr(1, 3) == "BLK") {
                         compare_elements((at + "OQI").c_str(), x.oqi, y.oqi, out);
                     } else {
                         for (int i = 1; i <= 3; ++i) {
                             compare_scalar((at + "OQI(" + std::to_string(i) + ")").c_str(),
                                            x.oqi(i), y.oqi(i), out);
                         }
                     }
                     compare_elements((at + "OQR").c_str(), x.oqr, y.oqr, out);
                     compare_allocatable((at + "IVTYP").c_str(), x.ivtyp, y.ivtyp, out);
                     compare_allocatable((at + "FAC").c_str(), x.fac, y.fac, out);
                 });
    compare_list("M_BNDSPEC::FBNDFIL", a.m_bndspec.fbndfil, b.m_bndspec.fbndfil, out,
                 [&out](const std::string& at, const model::Bspcdat& x, const model::Bspcdat& y) {
                     compare_elements((at + "BFILED").c_str(), x.bfiled, y.bfiled, out);
                     compare_allocatable((at + "BSPLOC").c_str(), x.bsploc, y.bsploc, out);
                     compare_allocatable((at + "BSPDIR").c_str(), x.bspdir, y.bspdir, out);
                     compare_allocatable((at + "BSPFRQ").c_str(), x.bspfrq, y.bspfrq, out);
                 });
    compare_list("M_BNDSPEC::FBS", a.m_bndspec.fbs, b.m_bndspec.fbs, out,
                 [&out](const std::string& at, const model::Bsdat& x, const model::Bsdat& y) {
                     compare_scalar((at + "NBS").c_str(), x.nbs, y.nbs, out);
                     compare_scalar((at + "FSHAPE").c_str(), x.fshape, y.fshape, out);
                     compare_scalar((at + "DSHAPE").c_str(), x.dshape, y.dshape, out);
                     compare_elements((at + "SPPARM").c_str(), x.spparm, y.spparm, out);
                 });
    compare_list("M_BNDSPEC::FBGP", a.m_bndspec.fbgp, b.m_bndspec.fbgp, out,
                 [&out](const std::string& at, const model::Bgpdat& x, const model::Bgpdat& y) {
                     compare_elements((at + "BGP").c_str(), x.bgp, y.bgp, out);
                 });
    compare_list("M_OBSTA::FOBSTAC", a.m_obsta.fobstac, b.m_obsta.fobstac, out,
                 [&out](const std::string& at, const model::Obstdat& x, const model::Obstdat& y) {
                     compare_scalar((at + "TRTYPE").c_str(), x.trtype, y.trtype, out);
                     compare_elements((at + "TRCOEF").c_str(), x.trcoef, y.trcoef, out);
                     compare_allocatable((at + "TRCF1D").c_str(), x.trcf1d, y.trcf1d, out);
                     compare_allocatable((at + "TRCF2D").c_str(), x.trcf2d, y.trcf2d, out);
                     compare_scalar((at + "RFTYP1").c_str(), x.rftyp1, y.rftyp1, out);
                     compare_scalar((at + "RFTYP2").c_str(), x.rftyp2, y.rftyp2, out);
                     compare_scalar((at + "RFTYP3").c_str(), x.rftyp3, y.rftyp3, out);
                     compare_elements((at + "RFCOEF").c_str(), x.rfcoef, y.rfcoef, out);
                     compare_scalar((at + "FBTYP1").c_str(), x.fbtyp1, y.fbtyp1, out);
                     compare_scalar((at + "FBTYP2").c_str(), x.fbtyp2, y.fbtyp2, out);
                     compare_elements((at + "FBCOEF").c_str(), x.fbcoef, y.fbcoef, out);
                     compare_scalar((at + "IGTYP").c_str(), x.igtyp, y.igtyp, out);
                     compare_elements((at + "IGCOEF").c_str(), x.igcoef, y.igcoef, out);
                     compare_allocatable((at + "IGFRQD").c_str(), x.igfrqd, y.igfrqd, out);
                     compare_scalar((at + "NCRPTS").c_str(), x.ncrpts, y.ncrpts, out);
                     compare_allocatable((at + "XCRP").c_str(), x.xcrp, y.xcrp, out);
                     compare_allocatable((at + "YCRP").c_str(), x.ycrp, y.ycrp, out);
                 });
}

}  // namespace barracuda::differential::detail
