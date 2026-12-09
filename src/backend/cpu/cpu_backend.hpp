#pragma once
// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The CPU backend: SWCOMP's work at the grid points in SWAN's order, on one
// core, with one set of work arrays for the whole computation, as SWAN's
// serial build runs. SWCOMP's arrays stay where SWCOMP keeps them.

#include <memory>

#include "fortran/io.hpp"
#include "model/modules.hpp"
#include "solver/compute_backend.hpp"

namespace barracuda::swan {
struct VertexWork;
}  // namespace barracuda::swan

namespace barracuda::backend::cpu {

class CpuBackend final : public swan::ComputeBackend {
public:
    CpuBackend();
    CpuBackend(const CpuBackend&) = delete;
    CpuBackend& operator=(const CpuBackend&) = delete;
    CpuBackend(CpuBackend&&) = delete;
    CpuBackend& operator=(CpuBackend&&) = delete;
    ~CpuBackend() override;

    // The CPU backend runs SWAN's own QCSOURCE in the sweeps, so it does
    // nothing here.
    void admit_quasi_coherent(const model::Modules& m, bool after) override;
    void start(const model::Modules& m, const swan::Computation& computation) override;
    // The CPU backend runs SWAN's own XNL in the sweeps, so it does nothing
    // here.
    void admit_exact_quadruplets(const model::Modules& m, fortran::Io& io, const float* depth,
                                 int ndepth) override;
    void prepare_exact_quadruplets(model::Modules& m, fortran::Io& io, int ierror) override;
    void start_iteration(const model::Modules& m) override;
    void smooth_biphase(model::Modules& m, fortran::Io& io, const int* hsibc) override;
    void diffraction_parameters(model::Modules& m, fortran::Io& io) override;
    void setup(model::Modules& m, fortran::Io& io, int mstpda, float* setpda) override;
    void sweep(model::Modules& m, fortran::Io& io, const swan::SweepCall& call,
               int& inocnt) override;
    void sweep_vertices(model::Modules& m, fortran::Io& io, const swan::VertexSweepCall& call,
                        int& inocnt) override;
    void start_vertex_iteration(const model::Modules& m) override;
    void tag_vertices(model::Modules& m) override;
    void fetch_action_density() override;
    float stopping_criterion(model::Modules& m, fortran::Io& io,
                             swan::StoppingCriterion criterion) override;
    void fetch() override;

private:
    struct WorkArrays;
    std::unique_ptr<WorkArrays> work_;
    std::unique_ptr<swan::VertexWork> vertex_work_;
    swan::Computation computation_;
};

}  // namespace barracuda::backend::cpu
