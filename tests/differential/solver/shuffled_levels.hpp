#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// A test double of the CUDA backend's schedule for unstructured grids (slice
// F's device design, test 2), on the host: SwanCompUnstruc's work at the
// vertices (swanvertex) in each sweep's refined levels in turn, each level's
// vertices in a random order, each vertex in a slot drawn at random from a
// small pool. A slot has its own Sweep, which starts each sweep from the
// module state, as a device's block's copy does, and its own VertexWork, which
// carries over between the vertices that reuse the slot, as a block's scratch
// would. The fields that a vertex sets for its own use, and SWAN's serial
// sweep leaves to the next (M_WCAP's sums, KCGRD, IPTST, COSLAT and VS(1:3)),
// hold a NaN before each vertex, so that a vertex that read one before
// setting it would go wrong, and after a sweep each holds what its last
// writer in FLIST's order set: the exit state of slice F's device design.
// TESTFL, which every active vertex sets, holds the last active vertex's.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/cpu/cpu_backend.hpp"
#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "solver/compute_backend.hpp"
#include "solver/swanvertex.hpp"
#include "solver/vertex_iteration.hpp"
#include "solver/vertex_levels.hpp"

namespace barracuda::differential {

class ShuffledLevelsBackend final : public swan::ComputeBackend {
public:
    ShuffledLevelsBackend(unsigned seed, int slots) : rng_(seed), slots_(slots) {}

    void start(const model::Modules& m, const swan::Computation& computation) override {
        cpu_.start(m, computation);
        computation_ = computation;
        work_.clear();
        for (int k = 0; k < slots_; ++k) {
            work_.push_back(std::make_unique<swan::VertexWork>(m));
        }
        levels_.clear();
        for (int swpdir = 1; swpdir <= m.swangriddata.nsweep; ++swpdir) {
            levels_.push_back(swan::refined_levels(m, swpdir));
        }
    }

    // SWMAIN's and SWCOMP's: SwanCompUnstruc never calls it.
    void admit_quasi_coherent(const model::Modules& /*m*/, bool /*after*/) override {}

    // SWCOMP's alone: SwanCompUnstruc never calls these.
    void admit_exact_quadruplets(const model::Modules& /*m*/, fortran::Io& /*io*/,
                                 const float* /*depth*/, int /*ndepth*/) override {}
    void prepare_exact_quadruplets(model::Modules& /*m*/, fortran::Io& /*io*/,
                                   int /*ierror*/) override {}
    void setup(model::Modules& /*m*/, fortran::Io& /*io*/, int /*mstpda*/,
               float* /*setpda*/) override {}

    // SwanCompUnstruc's work between the sweeps, on the computation's arrays.
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override {
        cpu_.smooth_biphase(m, io, hsibc);
    }
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override {
        cpu_.diffraction_parameters(m, io);
    }

    void start_iteration(const model::Modules& /*m*/) override {}

    void start_vertex_iteration(const model::Modules& m) override {
        const int nverts = m.swangriddata.nverts;
        for (int ivert = 1; ivert <= nverts; ++ivert) {
            swan::start_vertex_iteration(m.swcomm3, computation_, nverts, ivert);
        }
    }

    void tag_vertices(model::Modules& m) override {
        const auto& c3 = m.swcomm3;
        const int spectrum = c3.mdc * c3.msc;
        auto& vert = m.swangridobjects.gridobject.vert_grid;
        for (int ivert = 1; ivert <= m.swangriddata.nverts; ++ivert) {
            swan::tag_vertex(swan::HostVertex(vert(ivert)),
                             computation_.ac2 + (static_cast<std::ptrdiff_t>(ivert - 1) * spectrum),
                             spectrum);
        }
    }

    void fetch_action_density() override {}

    void sweep(model::Modules& /*m*/, fortran::Io& /*io*/, const swan::SweepCall& /*call*/,
               int& /*inocnt*/) override {
        throw std::logic_error("ShuffledLevelsBackend has no sweeps of a regular grid");
    }

    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override {
        std::vector<model::Sweep> sweeps(static_cast<std::size_t>(slots_));
        for (model::Sweep& s : sweeps) {
            model::load(s, m);
        }
        model::Sweep exit;
        model::load(exit, m);
        auto& vs = m.swancompdata.vs;
        auto exit_vs = vs;
        const bool spherical = m.swcomm4.kspher > 0;

        std::unordered_map<int, int> position;
        for (std::size_t i = 0; i < call.vertices.size(); ++i) {
            position[call.vertices[i]] = static_cast<int>(i);
        }
        // The fields a vertex sets before it reads them, which it leaves for
        // the next: each group's words in a sweep. ICMAX, which
        // SwanCompUnstruc sets once, is not one of them.
        const auto groups = [spherical](model::Sweep& s) {
            std::vector<std::span<std::uint32_t>> g = {
                words(static_cast<model::MWcapValues&>(s.m_wcap)), words(s.swcomm3.kcgrd),
                words(s.swcomm4.iptst)};
            if (spherical) {
                g.push_back(words(s.swcomm3.coslat));
            }
            return g;
        };
        // The bytes of a Sweep outside the groups and TESTFL.
        std::vector<bool> outside(sizeof(model::Sweep), true);
        const auto* base = reinterpret_cast<const unsigned char*>(&exit);
        for (const auto group : groups(exit)) {
            const auto first = static_cast<std::size_t>(
                reinterpret_cast<const unsigned char*>(group.data()) - base);
            std::fill_n(outside.begin() + static_cast<std::ptrdiff_t>(first), group.size_bytes(),
                        false);
        }
        outside[static_cast<std::size_t>(
            reinterpret_cast<const unsigned char*>(&exit.swcomm4.testfl) - base)] = false;
        // VS(1:3), which SwanCompUnstruc sets at each cell. SWAN leaves the
        // rest of VS as it is, zero, which KCGRD = VS copies.
        const auto stencil = words(vs).first(3);
        const auto exit_stencil = words(exit_vs).first(3);
        // TESTFL, which every active vertex sets, as the last active vertex
        // in FLIST's order left it.
        int last_active = -1;
        bool exit_testfl = exit.swcomm4.testfl;

        // What each vertex wrote: the words of the groups it set, by its
        // position in FLIST.
        struct Writes {
            int position = 0;
            std::vector<std::pair<std::size_t, std::uint32_t>> sweep{};
            std::vector<std::pair<std::size_t, std::uint32_t>> vs{};
        };
        std::vector<Writes> writes;

        const swan::VertexLevels& levels = levels_.at(static_cast<std::size_t>(call.swpdir - 1));
        std::uniform_int_distribution<std::size_t> slot(0, sweeps.size() - 1);
        for (int l = 1; l <= levels.count(); ++l) {
            std::vector<int> order(
                levels.vertices.begin() + levels.starts[static_cast<std::size_t>(l - 1)],
                levels.vertices.begin() + levels.starts[static_cast<std::size_t>(l)]);
            std::shuffle(order.begin(), order.end(), rng_);
            for (const int ivert : order) {
                const std::size_t k = slot(rng_);
                model::Sweep& s = sweeps[k];
                for (const auto group : groups(s)) {
                    std::fill(group.begin(), group.end(), kPoison);
                }
                std::fill(stencil.begin(), stencil.end(), kPoison);
                const model::Sweep before = s;

                int failed = 0;
                swan::swanvertex(s, io, call, ivert, computation_, *work_[k], failed);
                inocnt += failed;

                Writes w{.position = position.at(ivert)};
                std::size_t index = 0;
                for (const auto group : groups(s)) {
                    for (const std::uint32_t word : group) {
                        if (word != kPoison) {
                            w.sweep.emplace_back(index, word);
                        }
                        ++index;
                    }
                }
                for (std::size_t i = 0; i < stencil.size(); ++i) {
                    if (stencil[i] != kPoison) {
                        w.vs.emplace_back(i, stencil[i]);
                    }
                }
                if (m.swangridobjects.gridobject.vert_grid(ivert).active &&
                    w.position > last_active) {
                    last_active = w.position;
                    exit_testfl = s.swcomm4.testfl;
                }
                writes.push_back(std::move(w));
                untracked(before, s, outside);
            }
        }

        // Each word as its last writer in FLIST's order left it, or as it came.
        std::sort(writes.begin(), writes.end(),
                  [](const Writes& a, const Writes& b) { return a.position < b.position; });
        std::vector<std::uint32_t*> to;
        for (const auto group : groups(exit)) {
            for (std::uint32_t& word : group) {
                to.push_back(&word);
            }
        }
        for (const Writes& w : writes) {
            for (const auto& [i, word] : w.sweep) {
                *to[i] = word;
            }
            for (const auto& [i, word] : w.vs) {
                exit_stencil[i] = word;
            }
        }
        exit.swcomm4.testfl = exit_testfl;
        model::store(m, exit);
        vs = exit_vs;
    }

    // The bytes of the sweeps that vertices changed outside the groups, which
    // the device would leave as no vertex in SWAN's order does: empty unless
    // the port sets another field that it reads.
    [[nodiscard]] const std::vector<std::size_t>& untracked() const { return untracked_; }

    float stopping_criterion(model::Modules& /*m*/, fortran::Io& /*io*/,
                             swan::StoppingCriterion /*criterion*/) override {
        throw std::logic_error("ShuffledLevelsBackend has no stopping criterion of a regular grid");
    }

    void fetch() override {}

private:
    // A quiet NaN as a float, and as an int no index.
    static constexpr std::uint32_t kPoison = 0x7FA5A5A5U;

    template <typename T>
    static std::span<std::uint32_t> words(T& field) {
        static_assert(sizeof(T) % sizeof(std::uint32_t) == 0);
        return {reinterpret_cast<std::uint32_t*>(&field), sizeof(T) / sizeof(std::uint32_t)};
    }

    // Records the bytes outside the groups that a vertex changed.
    void untracked(const model::Sweep& before, const model::Sweep& after,
                   const std::vector<bool>& outside) {
        const auto* b = reinterpret_cast<const unsigned char*>(&before);
        const auto* a = reinterpret_cast<const unsigned char*>(&after);
        for (std::size_t i = 0; i < sizeof(model::Sweep); ++i) {
            if (outside[i] && b[i] != a[i] &&
                std::find(untracked_.begin(), untracked_.end(), i) == untracked_.end()) {
                untracked_.push_back(i);
            }
        }
    }

    std::vector<std::size_t> untracked_;
    std::mt19937 rng_;
    int slots_;
    swan::Computation computation_;
    backend::cpu::CpuBackend cpu_;
    std::vector<std::unique_ptr<swan::VertexWork>> work_;
    std::vector<swan::VertexLevels> levels_;
};

}  // namespace barracuda::differential
