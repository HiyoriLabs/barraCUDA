// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The C++ half of grid_bridge.f90, which numbers elements from 1.

#include "grid_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "modules_bridge_detail.hpp"

extern "C" {
int grid_size(int which);
void grid_resize(int which, int n);
void grid_vert_get(int n, int* noc, int* active, int* fullupdated, int* atti, float* attr,
                   int* updated);
void grid_vert_set(int n, int noc, int active, int fullupdated, const int* atti, const float* attr,
                   const int* updated);
void grid_cell_get(int n, int jc, int* nov, int* nof, int* active, float* geom, int* face_atti,
                   float* face_attr, int* atti, float* attr, int* updated);
void grid_cell_set(int n, int jc, int nov, int nof, int active, const float* geom,
                   const int* face_atti, const float* face_attr, const int* atti, const float* attr,
                   const int* updated);
void grid_face_get(int n, int* atti, float* attr);
void grid_face_set(int n, const int* atti, const float* attr);
}

namespace barracuda::differential::detail {
namespace {

using model::SwanGridobjects;

// grid_bridge.f90's numbers for GRIDOBJECT's arrays.
enum Which : std::uint8_t { kVert = 1, kCell, kFace };

// GEOMTYPE's components, in order.
constexpr std::array<std::pair<const char*, float model::Geomtype::*>, 11> kGeom{{
    {"DET", &model::Geomtype::det},
    {"DX1", &model::Geomtype::dx1},
    {"DX2", &model::Geomtype::dx2},
    {"DY1", &model::Geomtype::dy1},
    {"DY2", &model::Geomtype::dy2},
    {"RDX1", &model::Geomtype::rdx1},
    {"RDX2", &model::Geomtype::rdx2},
    {"RDY1", &model::Geomtype::rdy1},
    {"RDY2", &model::Geomtype::rdy2},
    {"TH1", &model::Geomtype::th1},
    {"TH2", &model::Geomtype::th2},
}};

constexpr auto kCellVerts = static_cast<std::size_t>(SwanGridobjects::maxcellvert);
constexpr auto kCellFaces = static_cast<std::size_t>(SwanGridobjects::maxcellface);
constexpr auto kFaceAtti = static_cast<std::size_t>(SwanGridobjects::maxfaceatti);
constexpr auto kFaceAttr = static_cast<std::size_t>(SwanGridobjects::maxfaceattr);

// A cell's GEOM and FACE as grid_bridge.f90 passes them: GEOM(11, 5),
// FACE_ATTI(9, 5) and FACE_ATTR(8, 5), in column-major order.
struct FlatCell {
    std::array<float, kGeom.size() * kCellVerts> geom{};
    std::array<int, kFaceAtti * kCellFaces> face_atti{};
    std::array<float, kFaceAttr * kCellFaces> face_attr{};
};

// Element n of CELL_GRID if jc is 0, else cell jc of vertex n.
void get_cell(int n, int jc, model::Celltype& c) {
    FlatCell flat;
    int active = 0;
    grid_cell_get(n, jc, &c.nov, &c.nof, &active, flat.geom.data(), flat.face_atti.data(),
                  flat.face_attr.data(), c.atti.data(), c.attr.data(), c.updated.data());
    c.active = active != 0;
    for (std::size_t k = 0; k < kCellVerts; ++k) {
        for (std::size_t g = 0; g < kGeom.size(); ++g) {
            c.geom.data()[k].*kGeom[g].second = flat.geom[(k * kGeom.size()) + g];
        }
    }
    for (std::size_t k = 0; k < kCellFaces; ++k) {
        std::copy_n(&flat.face_atti[k * kFaceAtti], kFaceAtti, c.face.data()[k].atti.data());
        std::copy_n(&flat.face_attr[k * kFaceAttr], kFaceAttr, c.face.data()[k].attr.data());
    }
}

void set_cell(int n, int jc, const model::Celltype& c) {
    FlatCell flat;
    for (std::size_t k = 0; k < kCellVerts; ++k) {
        for (std::size_t g = 0; g < kGeom.size(); ++g) {
            flat.geom[(k * kGeom.size()) + g] = c.geom.data()[k].*kGeom[g].second;
        }
    }
    for (std::size_t k = 0; k < kCellFaces; ++k) {
        std::copy_n(c.face.data()[k].atti.data(), kFaceAtti, &flat.face_atti[k * kFaceAtti]);
        std::copy_n(c.face.data()[k].attr.data(), kFaceAttr, &flat.face_attr[k * kFaceAttr]);
    }
    grid_cell_set(n, jc, c.nov, c.nof, c.active ? 1 : 0, flat.geom.data(), flat.face_atti.data(),
                  flat.face_attr.data(), c.atti.data(), c.attr.data(), c.updated.data());
}

// Allocates a from 1 to the size of the reference's array, and reads each
// element with get; or deallocates a where that is not associated.
template <typename T, typename Get>
void load_array(Which which, fortran::Array<T, 1>& a, Get get) {
    const int n = grid_size(which);
    if (n < 0) {
        a.deallocate();
        return;
    }
    a.allocate({fortran::Bounds{n}});
    for (int i = 1; i <= n; ++i) {
        get(i, a(i));
    }
}

// Gives the reference's array a's size, numbered from 1, and writes each
// element with set; or nullifies it where a is not allocated.
template <typename T, typename Set>
void store_array(Which which, const fortran::Array<T, 1>& a, Set set) {
    if (!a.allocated()) {
        grid_resize(which, -1);
        return;
    }
    const auto n = static_cast<int>(a.size());
    grid_resize(which, n);
    for (int i = 1; i <= n; ++i) {
        set(i, a.data()[i - 1]);
    }
}

// compare_scalar, naming the component only when the two differ.
template <typename T>
void compare_component(const std::string& at, const char* name, const T& a, const T& b,
                       std::vector<std::string>& out) {
    if (!same_bits(a, b)) {
        compare_scalar((at + name).c_str(), a, b, out);
    }
}

void compare_cell(const std::string& at, const model::Celltype& x, const model::Celltype& y,
                  std::vector<std::string>& out) {
    compare_component(at, "NOV", x.nov, y.nov, out);
    compare_component(at, "NOF", x.nof, y.nof, out);
    compare_component(at, "ACTIVE", x.active, y.active, out);
    for (int k = 1; k <= SwanGridobjects::maxcellvert; ++k) {
        if (same_bits(x.geom(k), y.geom(k))) {
            continue;
        }
        const std::string geom = at + "GEOM(" + std::to_string(k) + ")%";
        for (const auto& [name, member] : kGeom) {
            compare_component(geom, name, x.geom(k).*member, y.geom(k).*member, out);
        }
    }
    for (int k = 1; k <= SwanGridobjects::maxcellface; ++k) {
        const std::string face = at + "FACE(" + std::to_string(k) + ")%";
        compare_elements((face + "ATTI").c_str(), x.face(k).atti, y.face(k).atti, out);
        compare_elements((face + "ATTR").c_str(), x.face(k).attr, y.face(k).attr, out);
    }
    compare_elements((at + "ATTI").c_str(), x.atti, y.atti, out);
    compare_elements((at + "ATTR").c_str(), x.attr, y.attr, out);
    compare_elements((at + "UPDATED").c_str(), x.updated, y.updated, out);
}

template <typename T, typename Compare>
void compare_array(const char* label, const fortran::Array<T, 1>& a, const fortran::Array<T, 1>& b,
                   std::vector<std::string>& out, Compare compare) {
    const auto extent = [](const fortran::Array<T, 1>& x) {
        return x.allocated()
                   ? "(" + std::to_string(x.lbound()) + ":" + std::to_string(x.ubound()) + ")"
                   : std::string("not associated");
    };
    if (extent(a) != extent(b)) {
        out.push_back(std::string(label) + ": " + extent(a) + " vs " + extent(b));
        return;
    }
    for (fortran::Index i = 0; i < a.size(); ++i) {
        compare(std::string(label) + "(" + std::to_string(a.lbound() + i) + ")%", a.data()[i],
                b.data()[i]);
    }
}

}  // namespace

void load_grid(model::Modules& m) {
    auto& grid = m.swangridobjects.gridobject;
    load_array(kVert, grid.vert_grid, [](int n, model::Verttype& v) {
        int active = 0;
        int fullupdated = 0;
        grid_vert_get(n, &v.noc, &active, &fullupdated, v.atti.data(), v.attr.data(),
                      v.updated.data());
        v.active = active != 0;
        v.fullupdated = fullupdated != 0;
        for (int jc = 1; jc <= SwanGridobjects::maxvertcell; ++jc) {
            get_cell(n, jc, v.cell(jc));
        }
    });
    load_array(kCell, grid.cell_grid, [](int n, model::Celltype& c) { get_cell(n, 0, c); });
    load_array(kFace, grid.face_grid,
               [](int n, model::Facetype& f) { grid_face_get(n, f.atti.data(), f.attr.data()); });
}

void store_grid(const model::Modules& m) {
    const auto& grid = m.swangridobjects.gridobject;
    store_array(kVert, grid.vert_grid, [](int n, const model::Verttype& v) {
        grid_vert_set(n, v.noc, v.active ? 1 : 0, v.fullupdated ? 1 : 0, v.atti.data(),
                      v.attr.data(), v.updated.data());
        for (int jc = 1; jc <= SwanGridobjects::maxvertcell; ++jc) {
            set_cell(n, jc, v.cell(jc));
        }
    });
    store_array(kCell, grid.cell_grid, [](int n, const model::Celltype& c) { set_cell(n, 0, c); });
    store_array(kFace, grid.face_grid, [](int n, const model::Facetype& f) {
        grid_face_set(n, f.atti.data(), f.attr.data());
    });
}

void grid_differences(const model::Modules& a, const model::Modules& b,
                      std::vector<std::string>& out) {
    const auto& x = a.swangridobjects.gridobject;
    const auto& y = b.swangridobjects.gridobject;
    compare_array(
        "SWANGRIDOBJECTS::GRIDOBJECT%VERT_GRID", x.vert_grid, y.vert_grid, out,
        [&out](const std::string& at, const model::Verttype& v, const model::Verttype& w) {
            compare_component(at, "NOC", v.noc, w.noc, out);
            compare_component(at, "ACTIVE", v.active, w.active, out);
            compare_component(at, "FULLUPDATED", v.fullupdated, w.fullupdated, out);
            for (int jc = 1; jc <= SwanGridobjects::maxvertcell; ++jc) {
                compare_cell(at + "CELL(" + std::to_string(jc) + ")%", v.cell(jc), w.cell(jc), out);
            }
            compare_elements((at + "ATTI").c_str(), v.atti, w.atti, out);
            compare_elements((at + "ATTR").c_str(), v.attr, w.attr, out);
            compare_elements((at + "UPDATED").c_str(), v.updated, w.updated, out);
        });
    compare_array("SWANGRIDOBJECTS::GRIDOBJECT%CELL_GRID", x.cell_grid, y.cell_grid, out,
                  [&out](const std::string& at, const model::Celltype& c,
                         const model::Celltype& d) { compare_cell(at, c, d, out); });
    compare_array(
        "SWANGRIDOBJECTS::GRIDOBJECT%FACE_GRID", x.face_grid, y.face_grid, out,
        [&out](const std::string& at, const model::Facetype& f, const model::Facetype& g) {
            compare_elements((at + "ATTI").c_str(), f.atti, g.atti, out);
            compare_elements((at + "ATTR").c_str(), f.attr, g.attr, out);
        });
}

}  // namespace barracuda::differential::detail
