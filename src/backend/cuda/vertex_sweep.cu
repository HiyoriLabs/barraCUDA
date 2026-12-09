// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CUDA backend's sweeps of an unstructured grid (vertex_sweep.hpp).

#include "backend/cuda/vertex_sweep.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backend/cuda/buffer.hpp"
#include "backend/cuda/ring.hpp"
#include "backend/cuda/scratch.hpp"
#include "backend/cuda/vertex_kernels.hpp"
#include "fortran/array.hpp"
#include "model/mesh.hpp"
#include "model/sweep_arrays.hpp"
#include "solver/swanvertex.hpp"
#include "solver/vertex_levels.hpp"

// The mesh image's fatbinary, which mesh_image.S embeds in the programs that
// run meshes on the device (CMakeLists.txt), and null in the others; and the
// mesh diagnostic image's, in those that carry the diagnostic image.
extern "C" __attribute__((weak)) const unsigned char barracuda_mesh_image[];
extern "C" __attribute__((weak)) const unsigned char barracuda_mesh_diagnostic_image[];

namespace barracuda::backend::cuda {

namespace {

namespace vk = vertex_kernels;

constexpr const char* kSweepStopped =
    "a sweep stopped on the device: it reached code only the CPU runs, or ran out of scratch";

using vk::kLanes;
using vk::kPoison;
using vk::kWwg;
using vk::kWwint;
using vk::LevelLaunch;
using vk::SlotLayout;
using vk::Tracked;

// The threads of a block of the kernels that run a step at every vertex, or
// at every word of the module state.
constexpr int kThreads = 128;

// Each array of a slot starts at a multiple of this.
constexpr std::size_t kAlignment = 16;

unsigned int blocks_for(std::size_t n) {
    return static_cast<unsigned int>((n + kThreads - 1) / kThreads);
}

template <typename T, std::size_t Rank>
std::array<fortran::Bounds, Rank> bounds_of(const fortran::Array<T, Rank>& a) {
    std::array<fortran::Bounds, Rank> bounds{};
    for (std::size_t d = 0; d < Rank; ++d) {
        bounds[d] = fortran::Bounds(a.lbound(d), a.ubound(d));
    }
    return bounds;
}

// The slots of a computation of m: VertexWork's arrays, sized as it sizes
// them, but the arrays of the option the device refuses (the QC model's), and
// the terms that only ADDDIS reads unless the mesh diagnostic image, which
// records them, runs the computation (diagnostic).
SlotLayout layout_of(const model::Modules& m, bool diagnostic) {
    const swan::VertexWork w(m);
    const std::size_t spectrum = count(m.swcomm3.mdc) * count(m.swcomm3.msc);
    SlotLayout l;
    std::size_t at = 0;
    const auto take = [&at](std::size_t bytes) {
        const std::size_t start = at;
        at += (bytes + kAlignment - 1) / kAlignment * kAlignment;
        return start;
    };
    const auto place = [&take](const auto& a) {
        return take(static_cast<std::size_t>(a.size()) * sizeof(*a.data()));
    };
    l.scalars = take(sizeof(swan::VertexScalars));
    l.cad = place(w.cad);
    l.cas = place(w.cas);
    l.cax = place(w.cax);
    l.cay = place(w.cay);
    l.cgo = place(w.cgo);
    l.kwave = place(w.kwave);
    l.dmw = place(w.dmw);
    l.idcmax = place(w.idcmax);
    l.idcmin = place(w.idcmin);
    l.iscmax = place(w.iscmax);
    l.iscmin = place(w.iscmin);
    l.anybin = take(spectrum * sizeof(bool));
    l.amat = place(w.amat);
    l.rhs = place(w.rhs);
    l.ac2old = place(w.ac2old);
    l.dkdx = place(w.dkdx);
    l.dkdy = place(w.dkdy);
    l.anywnd = take(count(m.swcomm3.mdc) * sizeof(bool));
    l.obredf = place(w.obredf);
    l.reflso = place(w.reflso);
    l.alimw = place(w.alimw);
    l.groww = take(spectrum * sizeof(bool));
    l.anyblk = take(spectrum * sizeof(bool));
    l.fbd = place(w.fbd);
    if (diagnostic) {
        l.disc0 = place(w.disc0);
        l.disc1 = place(w.disc1);
        l.genc0 = place(w.genc0);
        l.genc1 = place(w.genc1);
        l.redc0 = place(w.redc0);
        l.redc1 = place(w.redc1);
        l.trac0 = place(w.trac0);
        l.trac1 = place(w.trac1);
        l.leakcf = place(w.leakcf);
    }
    l.ue = place(w.ue);
    l.sa1 = place(w.sa1);
    l.sa2 = place(w.sa2);
    l.sfnl = place(w.sfnl);
    l.da1c = place(w.da1c);
    l.da1p = place(w.da1p);
    l.da1m = place(w.da1m);
    l.da2c = place(w.da2c);
    l.da2p = place(w.da2p);
    l.da2m = place(w.da2m);
    l.dsnl = place(w.dsnl);
    l.qtl1 = place(w.qtl1);
    l.qtl2 = place(w.qtl2);
    l.bytes = at;
    l.idc_bounds = bounds_of(w.idcmin);
    l.amat_bounds = bounds_of(w.amat);
    l.rhs_bounds = bounds_of(w.rhs);
    l.obredf_bounds = bounds_of(w.obredf);
    l.reflso_bounds = bounds_of(w.reflso);
    l.qtl1_bounds = bounds_of(w.qtl1);
    l.qtl2_bounds = bounds_of(w.qtl2);
    return l;
}

// The words of M_WCAP's values, KCGRD, IPTST and, on spherical coordinates,
// COSLAT in a Sweep, and the byte of TESTFL.
std::vector<int> tracked_words(bool spherical, int& testfl) {
    const model::Sweep s{};
    const auto* base = reinterpret_cast<const unsigned char*>(&s);
    std::vector<int> words;
    const auto add = [&](const auto& field) {
        const auto first = reinterpret_cast<const unsigned char*>(&field) - base;
        static_assert(sizeof(field) % sizeof(std::uint32_t) == 0);
        if (first % static_cast<std::ptrdiff_t>(sizeof(std::uint32_t)) != 0) {
            throw std::logic_error("a tracked field of the module state is not word-aligned");
        }
        for (std::size_t i = 0; i < sizeof(field) / sizeof(std::uint32_t); ++i) {
            words.push_back(static_cast<int>(static_cast<std::size_t>(first) / 4 + i));
        }
    };
    add(static_cast<const model::MWcapValues&>(s.m_wcap));
    add(s.swcomm3.kcgrd);
    add(s.swcomm4.iptst);
    if (spherical) {
        add(s.swcomm3.coslat);
    }
    testfl = static_cast<int>(reinterpret_cast<const unsigned char*>(&s.swcomm4.testfl) - base);
    return words;
}

// A device image loaded as a library of the CUDA runtime, with device state
// of its own, which it unloads when the work it was given has ended.
class Library {
public:
    explicit Library(const unsigned char* image) {
        check(cudaLibraryLoadData(&library_, image, nullptr, nullptr, 0, nullptr, nullptr, 0),
              "loading a mesh image");
    }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    Library(Library&&) = delete;
    Library& operator=(Library&&) = delete;
    ~Library() {
        (void)cudaDeviceSynchronize();
        (void)cudaLibraryUnload(library_);
    }

    // The kernel of that name, as cudaLaunchKernel takes it.
    [[nodiscard]] const void* kernel(const char* name) const {
        cudaKernel_t found = nullptr;
        check(cudaLibraryGetKernel(&found, library_, name), name);
        return reinterpret_cast<const void*>(found);
    }

private:
    cudaLibrary_t library_ = nullptr;
};

// This program's mesh image, or its mesh diagnostic image.
const unsigned char* mesh_image(bool diagnostic) {
    if (diagnostic) {
        if (barracuda_mesh_diagnostic_image == nullptr) {
            throw std::runtime_error(
                "the CUDA backend: this program has no mesh diagnostic image, which runs the "
                "computations of the diagnostic image on unstructured grids "
                "(barracuda_cuda_mesh_diagnostic_image)");
        }
        return barracuda_mesh_diagnostic_image;
    }
    if (barracuda_mesh_image == nullptr) {
        throw std::runtime_error(
            "the CUDA backend: this program has no mesh image, which runs unstructured grids "
            "(barracuda_cuda_mesh_image)");
    }
    return barracuda_mesh_image;
}

// A mesh image (CMakeLists.txt): the kernels of the sweeps, and the setters
// of the image's own scratch and module arrays.
struct MeshImage {
    explicit MeshImage(bool diagnostic)
        : library(mesh_image(diagnostic)),
          level(library.kernel(vk::kLevel)),
          exit(library.kernel(vk::kExit)),
          replicate(library.kernel(vk::kReplicate)),
          replicate_ww(library.kernel(vk::kReplicateWw)),
          set_dia(library.kernel(vk::kSetDia)),
          start_iteration(library.kernel(vk::kStartIteration)),
          tag(library.kernel(vk::kTag)),
          set_scratch(library.kernel("barracuda_set_scratch")),
          set_sweep_arrays(library.kernel("barracuda_set_sweep_arrays")),
          set_ring(diagnostic ? library.kernel("barracuda_set_ring") : nullptr) {}

    Library library;
    const void* level;
    const void* exit;
    const void* replicate;
    const void* replicate_ww;
    const void* set_dia;
    const void* start_iteration;
    const void* tag;
    const void* set_scratch;
    const void* set_sweep_arrays;
    // The setter of the ring, which only the mesh diagnostic image has.
    const void* set_ring;
};

// Launches kernel, of the mesh image, on blocks of threads with args, as the
// kernel's Signature (vertex_kernels.hpp) takes them.
template <typename Signature>
struct Launcher;
template <typename... Params>
struct Launcher<void(Params...)> {
    static void run(const void* kernel, unsigned int blocks, unsigned int threads, Params... args) {
        std::array<void*, sizeof...(Params)> pointers{static_cast<void*>(&args)...};
        check(cudaLaunchKernel(kernel, dim3(blocks), dim3(threads), pointers.data(), 0, nullptr),
              "launch");
    }
};
template <typename Signature, typename... Args>
void launch(const void* kernel, unsigned int blocks, unsigned int threads, Args&&... args) {
    Launcher<Signature>::run(kernel, blocks, threads, std::forward<Args>(args)...);
}

// The mesh as the vertices read it (model/mesh.hpp), flat, on the host.
struct FlatMesh {
    int nverts = 0;
    int nfaces = 0;
    float asort = 0.F;
    std::vector<float> y, xcugrd, ycugrd, cellarea, cellcx, cellcy;
    std::vector<int> noc, vmarker, cellid, nextcell, updated, cellv, faceid, facev1, facev2, nof;
    std::vector<model::Geomtype> geom;
};

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool same(const FlatMesh& a, const FlatMesh& b) {
    return a.nverts == b.nverts && a.nfaces == b.nfaces &&
           std::memcmp(&a.asort, &b.asort, sizeof a.asort) == 0 && same_bytes(a.y, b.y) &&
           same_bytes(a.xcugrd, b.xcugrd) && same_bytes(a.ycugrd, b.ycugrd) &&
           same_bytes(a.cellarea, b.cellarea) && same_bytes(a.cellcx, b.cellcx) &&
           same_bytes(a.cellcy, b.cellcy) && same_bytes(a.noc, b.noc) &&
           same_bytes(a.vmarker, b.vmarker) && same_bytes(a.cellid, b.cellid) &&
           same_bytes(a.nextcell, b.nextcell) && same_bytes(a.updated, b.updated) &&
           same_bytes(a.cellv, b.cellv) && same_bytes(a.faceid, b.faceid) &&
           same_bytes(a.facev1, b.facev1) && same_bytes(a.facev2, b.facev2) &&
           same_bytes(a.nof, b.nof) && same_bytes(a.geom, b.geom);
}

FlatMesh flatten(const model::Modules& m) {
    using model::SwanGridobjects;
    const auto& grid = m.swangriddata;
    const auto& vert = m.swangridobjects.gridobject.vert_grid;
    const auto& cell = m.swangridobjects.gridobject.cell_grid;
    const int nverts = grid.nverts;
    const int ncells = grid.ncells;
    constexpr int kCells = SwanGridobjects::maxvertcell;
    FlatMesh f;
    f.nverts = nverts;
    f.nfaces = grid.nfaces;
    f.asort = grid.asort;
    for (int v = 1; v <= nverts; ++v) {
        const model::Verttype& x = vert(v);
        f.y.push_back(x.attr(SwanGridobjects::verty));
        f.xcugrd.push_back(grid.xcugrd(v));
        f.ycugrd.push_back(grid.ycugrd(v));
        f.noc.push_back(x.noc);
        f.vmarker.push_back(x.atti(SwanGridobjects::vmarker));
        for (int jc = 1; jc <= kCells; ++jc) {
            f.cellid.push_back(x.cell(jc).atti(SwanGridobjects::cellid));
            f.nextcell.push_back(x.cell(jc).atti(SwanGridobjects::nextcell));
            f.updated.push_back(x.updated(jc));
        }
    }
    for (int c = 1; c <= ncells; ++c) {
        const model::Celltype& x = cell(c);
        for (int k = 1; k <= 3; ++k) {
            f.cellv.push_back(x.atti(SwanGridobjects::cellv1 + k - 1));
            f.geom.push_back(x.geom(k));
            f.faceid.push_back(x.face(k).atti(SwanGridobjects::faceid));
            f.facev1.push_back(x.face(k).atti(SwanGridobjects::facev1));
            f.facev2.push_back(x.face(k).atti(SwanGridobjects::facev2));
        }
        f.nof.push_back(x.nof);
        f.cellarea.push_back(x.attr(SwanGridobjects::cellarea));
        f.cellcx.push_back(x.attr(SwanGridobjects::cellcx));
        f.cellcy.push_back(x.attr(SwanGridobjects::cellcy));
    }
    return f;
}

}  // namespace

struct VertexSweeps::State {
    // The mesh image and the mesh diagnostic image, each loaded when a
    // computation first needs it, and the one that runs this computation.
    std::unique_ptr<MeshImage> normal_image;
    std::unique_ptr<MeshImage> diagnostic_image;
    MeshImage* image = nullptr;

    // The mesh on the device, and the host's copy it came from.
    FlatMesh flat;
    bool uploaded = false;
    Buffer<float> y{"the vertices' VERTY"}, xcugrd{"XCUGRD"}, ycugrd{"YCUGRD"};
    Buffer<float> cellarea{"the cells' CELLAREA"}, cellcx{"the cells' CELLCX"};
    Buffer<float> cellcy{"the cells' CELLCY"};
    Buffer<int> noc{"the vertices' NOC"}, vmarker{"the vertices' VMARKER"};
    Buffer<int> cellid{"the vertices' CELLID"}, nextcell{"the vertices' NEXTCELL"};
    Buffer<int> updated{"the vertices' UPDATED"}, cellv{"the cells' vertices"};
    Buffer<int> faceid{"the faces' FACEID"}, facev1{"the faces' FACEV1"};
    Buffer<int> facev2{"the faces' FACEV2"}, nof{"the cells' NOF"};
    Buffer<model::Geomtype> geom{"the cells' GEOM"};
    Buffer<std::uint8_t> active{"the vertices' ACTIVE"};
    // The blocks' stencils VS, one each.
    Buffer<fortran::Fixed<int, model::Swcomm3::micmax>> stencils{"the blocks' VS"};
    model::MeshView view;

    // Each sweep's levels: the vertices level after level and their positions
    // in FLIST, and where each level starts.
    struct Levels {
        Buffer<int> vertices{"a sweep's vertices by level"};
        Buffer<int> positions{"a sweep's vertices' positions in FLIST"};
        std::vector<int> starts;
    };
    std::vector<std::unique_ptr<Levels>> levels;

    // The blocks' slots, module states, WW arrays and scratch, with its
    // counts, enough for the widest level.
    int slots = 0;
    SlotLayout layout;
    Buffer<std::byte> slot_arena{"the blocks' slots"};
    Buffer<model::Sweep> sweeps{"the blocks' module state"};
    Buffer<int> wwint{"the blocks' WWINT"};
    Buffer<float> wwawg{"the blocks' WWAWG"};
    Buffer<float> wwswg{"the blocks' WWSWG"};
    Buffer<std::byte> scratch{"the blocks' scratch"};
    Buffer<std::size_t> scratch_tops{"the counts of the blocks' scratch"};
    std::size_t scratch_bytes = 0;

    // The tracked variables and the blocks' records of them.
    Buffer<int> words{"the tracked words of the module state"};
    Tracked tracked;
    Buffer<int> last{"the blocks' last writers of the tracked words"};
    Buffer<std::uint32_t> value{"the blocks' values of the tracked words"};
    Buffer<int> vs{"VS"};

    Buffer<model::Swcomm3> swcomm3{"SWCOMM3"};
    Buffer<int> inocnt{"the count of vertices where SIP did not converge"};
    swan::Computation c;
    long long launches = 0;

    // The serial mode's vertices, in FLIST's order, and their places in it.
    Buffer<int> serial_vertices{"the serial mode's vertices"};
    Buffer<int> serial_positions{"the serial mode's vertices' positions in FLIST"};

    LevelLaunch begin(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                      model::Sweep* master, model::SweepArrays arrays, DiaTables dia);
    void end(model::Modules& m, int& inocnt_sum, model::Sweep* master);

    void upload(const FlatMesh& f) {
        y.upload(f.y.data(), f.y.size());
        xcugrd.upload(f.xcugrd.data(), f.xcugrd.size());
        ycugrd.upload(f.ycugrd.data(), f.ycugrd.size());
        cellarea.upload(f.cellarea.data(), f.cellarea.size());
        cellcx.upload(f.cellcx.data(), f.cellcx.size());
        cellcy.upload(f.cellcy.data(), f.cellcy.size());
        noc.upload(f.noc.data(), f.noc.size());
        vmarker.upload(f.vmarker.data(), f.vmarker.size());
        cellid.upload(f.cellid.data(), f.cellid.size());
        nextcell.upload(f.nextcell.data(), f.nextcell.size());
        updated.upload(f.updated.data(), f.updated.size());
        cellv.upload(f.cellv.data(), f.cellv.size());
        faceid.upload(f.faceid.data(), f.faceid.size());
        facev1.upload(f.facev1.data(), f.facev1.size());
        facev2.upload(f.facev2.data(), f.facev2.size());
        nof.upload(f.nof.data(), f.nof.size());
        geom.upload(f.geom.data(), f.geom.size());
    }
};

VertexSweeps::VertexSweeps() : s_(std::make_unique<State>()) {}

VertexSweeps::~VertexSweeps() = default;

void VertexSweeps::start(const model::Modules& m, const swan::Computation& c, std::size_t scratch,
                         bool diagnostic) {
    State& s = *s_;
    std::unique_ptr<MeshImage>& image = diagnostic ? s.diagnostic_image : s.normal_image;
    if (!image) {
        image = std::make_unique<MeshImage>(diagnostic);
    }
    s.image = image.get();
    s.c = c;
    const int nverts = m.swangriddata.nverts;

    // The mesh, when it is not the one on the device.
    FlatMesh flat = flatten(m);
    if (!s.uploaded || !same(flat, s.flat)) {
        s.upload(flat);
        s.flat = std::move(flat);
        s.uploaded = true;
    }
    std::vector<std::uint8_t> active(count(nverts));
    for (int v = 1; v <= nverts; ++v) {
        active[static_cast<std::size_t>(v - 1)] =
            m.swangridobjects.gridobject.vert_grid(v).active ? 1 : 0;
    }
    s.active.upload(active.data(), active.size());
    s.view = {.nverts = nverts,
              .nfaces = s.flat.nfaces,
              .asort = s.flat.asort,
              .y = s.y.get(),
              .xcugrd = s.xcugrd.get(),
              .ycugrd = s.ycugrd.get(),
              .noc = s.noc.get(),
              .vmarker = s.vmarker.get(),
              .active = s.active.get(),
              .cellid = s.cellid.get(),
              .nextcell = s.nextcell.get(),
              .updated = s.updated.get(),
              .cellv = s.cellv.get(),
              .geom = s.geom.get(),
              .faceid = s.faceid.get(),
              .facev1 = s.facev1.get(),
              .facev2 = s.facev2.get(),
              .nof = s.nof.get(),
              .cellarea = s.cellarea.get(),
              .cellcx = s.cellcx.get(),
              .cellcy = s.cellcy.get()};

    // Each sweep's levels, from this computation's FLIST.
    const auto& flist = m.swancompdata.flist;
    std::vector<int> position(count(nverts));
    s.levels.clear();
    int widest = 0;
    for (int swpdir = 1; swpdir <= m.swangriddata.nsweep; ++swpdir) {
        for (int j = 1; j <= nverts; ++j) {
            position[static_cast<std::size_t>(flist(j, swpdir) - 1)] = j;
        }
        swan::VertexLevels levels = swan::refined_levels(m, swpdir);
        std::vector<int> positions;
        positions.reserve(levels.vertices.size());
        for (const int v : levels.vertices) {
            positions.push_back(position[static_cast<std::size_t>(v - 1)]);
        }
        auto& l = s.levels.emplace_back(std::make_unique<State::Levels>());
        l->vertices.upload(levels.vertices.data(), levels.vertices.size());
        l->positions.upload(positions.data(), positions.size());
        for (int k = 1; k <= levels.count(); ++k) {
            widest = std::max(widest, levels.starts[static_cast<std::size_t>(k)] -
                                          levels.starts[static_cast<std::size_t>(k - 1)]);
        }
        l->starts = std::move(levels.starts);
    }

    // The slots, which start zero as VertexWork's arrays and scalars do, each
    // block's WWINT as SwanCompUnstruc's, and the scratch.
    s.layout = layout_of(m, diagnostic);
    s.slots = widest;
    const auto slots = count(widest);
    // Each block's stencil starts as SwanCompUnstruc's VS: its vertices set
    // VS(1:3), and KCGRD = VS copies the rest, which nothing sets.
    const std::vector<fortran::Fixed<int, model::Swcomm3::micmax>> stencils(slots,
                                                                            m.swancompdata.vs);
    s.stencils.upload(stencils.data(), stencils.size());
    s.view.vs = s.stencils.get();
    s.slot_arena.resize(slots * s.layout.bytes);
    s.slot_arena.zero();
    s.sweeps.resize(slots);
    s.wwint.resize(slots * kWwint);
    s.wwawg.resize(slots * kWwg);
    s.wwswg.resize(slots * kWwg);
    if (slots > 0) {
        launch<vk::ReplicateWw>(s.image->replicate_ww, static_cast<unsigned int>(slots), kLanes,
                                s.wwint.get(), s.wwawg.get(), s.wwswg.get(), c.wwint, c.wwawg,
                                c.wwswg);
    }
    s.scratch_bytes = scratch;
    s.scratch.resize(slots * scratch);
    s.scratch_tops.resize(slots * kScratchTopsPerWarp);

    // The tracked variables, and room for the blocks' records.
    int testfl = 0;
    const std::vector<int> words = tracked_words(m.swcomm4.kspher > 0, testfl);
    s.words.upload(words.data(), words.size());
    s.tracked = {.words = s.words.get(), .count = static_cast<int>(words.size()), .testfl = testfl};
    const auto records = slots * static_cast<std::size_t>(s.tracked.stride());
    s.last.resize(records);
    s.value.resize(records);
    s.tracked.last = s.last.get();
    s.tracked.value = s.value.get();
    s.vs.resize(3);
    s.inocnt.resize(1);
    s.swcomm3.resize(1);
}

void VertexSweeps::start_iteration(const model::Modules& m) {
    State& s = *s_;
    s.swcomm3.upload(&m.swcomm3, 1);
    const int nverts = m.swangriddata.nverts;
    launch<vk::StartIteration>(s.image->start_iteration, blocks_for(count(nverts)), kThreads,
                               s.swcomm3.get(), s.c, nverts);
}

void VertexSweeps::tag(const model::Modules& m) {
    State& s = *s_;
    launch<vk::Tag>(s.image->tag, blocks_for(count(m.swangriddata.nverts)), kThreads, s.view,
                    s.c.ac2, m.swcomm3.mdc * m.swcomm3.msc);
}

// The start of a sweep: each block's module state starts as the sweep's, and
// no block has recorded a variable yet. VS starts as it comes. Returns the
// launch of a level, without its vertices.
LevelLaunch VertexSweeps::State::begin(model::Modules& m, fortran::Io& io,
                                       const swan::VertexSweepCall& call, model::Sweep* master,
                                       model::SweepArrays arrays, DiaTables dia) {
    launch<vk::Replicate>(image->replicate, static_cast<unsigned int>(slots), kThreads,
                          sweeps.get(), master);
    check(cudaMemset(last.get(), 0xFF, last.size() * sizeof(int)), "cudaMemset");
    const auto& stencil = m.swancompdata.vs;
    const std::array<int, 3> incoming = {stencil(1), stencil(2), stencil(3)};
    vs.upload(incoming.data(), incoming.size());
    inocnt.zero();
    // The image's own scratch and module arrays, with the mesh: at every sweep,
    // as another backend's sweeps may have set them meanwhile.
    launch<void(ScratchArenas)>(
        image->set_scratch, 1, 1,
        scratch_arenas(scratch.get(), scratch_bytes, slots, scratch_tops.get()));
    arrays.mesh = view;
    launch<void(model::SweepArrays)>(image->set_sweep_arrays, 1, 1, arrays);
    launch<vk::SetDia>(image->set_dia, 1, 1, dia);

    return {.sweeps = sweeps.get(),
            .slots = slot_arena.get(),
            .layout = layout,
            .wwint = wwint.get(),
            .wwawg = wwawg.get(),
            .wwswg = wwswg.get(),
            .mesh = view,
            .c = c,
            // The vertices go to the device by level, or one at a time.
            .call = {.iter = call.iter,
                     .swpdir = call.swpdir,
                     .n = call.n,
                     .sdir = call.sdir,
                     .vertices = {}},
            .vertices = nullptr,
            .positions = nullptr,
            .count = 0,
            .tracked = tracked,
            .inocnt = inocnt.get(),
            .io = &io};
}

// The end of a sweep: each tracked variable as its last writer left it, in
// the master copy and VS, which go to m, and the vertices where SIP did not
// converge, which go to inocnt_sum.
void VertexSweeps::State::end(model::Modules& m, int& inocnt_sum, model::Sweep* master) {
    launch<vk::Exit>(image->exit, blocks_for(static_cast<std::size_t>(tracked.stride())), kThreads,
                     tracked, slots, master, vs.get());
    check(cudaDeviceSynchronize(), kSweepStopped);

    int failed = 0;
    inocnt.download(&failed);
    inocnt_sum += failed;

    model::Sweep exit;
    check(cudaMemcpy(&exit, master, sizeof exit, cudaMemcpyDeviceToHost), "copy from the device");
    model::store(m, exit);
    std::array<int, 3> outgoing{};
    vs.download(outgoing.data());
    auto& stencil = m.swancompdata.vs;
    for (int ic = 1; ic <= 3; ++ic) {
        stencil(ic) = outgoing[static_cast<std::size_t>(ic - 1)];
    }
}

void VertexSweeps::sweep(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                         int& inocnt, model::Sweep* master, model::SweepArrays arrays,
                         DiaTables dia) {
    State& s = *s_;
    const State::Levels& levels = *s.levels.at(static_cast<std::size_t>(call.swpdir - 1));
    if (s.slots == 0) {
        return;
    }
    LevelLaunch on_level = s.begin(m, io, call, master, arrays, dia);
    const std::vector<int>& starts = levels.starts;
    for (std::size_t l = 0; l + 1 < starts.size(); ++l) {
        on_level.vertices = levels.vertices.get() + starts[l];
        on_level.positions = levels.positions.get() + starts[l];
        on_level.count = starts[l + 1] - starts[l];
        launch<vk::Level>(s.image->level, static_cast<unsigned int>(on_level.count), kLanes,
                          on_level);
        ++s.launches;
    }
    s.end(m, inocnt, master);
}

void VertexSweeps::sweep_serially(model::Modules& m, fortran::Io& io,
                                  const swan::VertexSweepCall& call, int& inocnt,
                                  model::Sweep* master, model::SweepArrays arrays, DiaTables dia,
                                  Ring& ring) {
    State& s = *s_;
    if (s.slots == 0) {
        return;
    }
    LevelLaunch one = s.begin(m, io, call, master, arrays, dia);
    const std::span<const int> order = call.vertices;
    std::vector<int> places(order.size());
    std::iota(places.begin(), places.end(), 1);
    s.serial_vertices.upload(order.data(), order.size());
    s.serial_positions.upload(places.data(), places.size());
    launch<void(RingView)>(s.image->set_ring, 1, 1, ring.view());
    // A launch for each vertex, on block 0's one thread, so that each write is
    // recorded once. The launches go in batches, between which the host
    // polls, draining the ring while the device fills it, so that the host
    // never waits to launch while the device waits for room in the ring.
    std::vector<unsigned char> records;
    constexpr std::size_t kBatch = 64;
    const std::size_t n = order.size();
    one.count = 1;
    for (std::size_t first = 0; first < n; first += kBatch) {
        for (std::size_t i = first; i < std::min(n, first + kBatch); ++i) {
            one.vertices = s.serial_vertices.get() + i;
            one.positions = s.serial_positions.get() + i;
            launch<vk::Level>(s.image->level, 1, 1, one);
            ++s.launches;
        }
        // A vertex that stops the device, as a guard where SWAN is undefined
        // stops it, leaves its message in the ring: PRINT gets what the
        // sweep wrote before the run stops.
        if (!ring.drain_until_done(records)) {
            replay(records, m, io);
            check(cudaDeviceSynchronize(), kSweepStopped);
        }
    }
    launch<void(RingView)>(s.image->set_ring, 1, 1, RingView{});
    s.end(m, inocnt, master);
    ring.drain(records);
    replay(records, m, io);
}

long long VertexSweeps::launches() const {
    return s_->launches;
}

}  // namespace barracuda::backend::cuda
