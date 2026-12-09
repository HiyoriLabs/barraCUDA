// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The exact quadruplets on a device (physics/xnl_device.hpp) against the same
// functions on the host, on the tables of XNL_INIT's interaction grids that
// the CUDA backend makes (physics/xnl_tables.hpp). Their results must have
// the same bits:
// - XNL_T13 at every configuration that Q_XNL4V4 integrates, on the corpus's
//   grid of 24 directions and 18 frequencies, in deep water and at three
//   depths of QUAD 53, and on the study's of 36 and 35 in deep water;
// - at the points of a grid, a warp each and all at once, as the backend's
//   sweeps run them, the action density NSPEC and the transfer rate of
//   SWINTFXNL's overload for the device, for QUAD 51, for 52 in deep water and
//   in shallow water, where WAM's depth scaling acts, and for 53, two of whose
//   points share an interaction grid but not their spectral grid.
// Each side's arrays start from values of its own that no arithmetic makes,
// the host counts the configurations and points it computes on loops of its
// own, and each point has a finite transfer other than 0.
// And the backend's hooks around XNL_INIT refuse a settings file before it
// touches a file, and an error of XNL_INIT after it, naming the files it left.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/cuda/cuda_backend.hpp"
#include "backend/cuda/scratch.hpp"
#include "backend/cuda/sweep_arrays.hpp"
#include "fortran/array.hpp"
#include "fortran/concurrent.hpp"
#include "fortran/io.hpp"
#include "mathlib/math.hpp"
#include "model/modules.hpp"
#include "model/sweep.hpp"
#include "model/sweep_arrays.hpp"
#include "model/xnl_view.hpp"
#include "physics/m_xnldata.hpp"
#include "physics/swintfxnl.hpp"
#include "physics/xnl_device.hpp"
#include "physics/xnl_tables.hpp"
#include "solver/init_constants.hpp"

namespace barracuda {
namespace {

namespace fs = std::filesystem;

// The lanes of the warp that runs a point, as the CUDA backend launches it.
constexpr int kLanes = 32;

// What each side's arrays hold before the routines write them: NaNs of
// payloads of their own, which no arithmetic makes. An element that neither
// side writes then differs, and one that the host leaves isn't finite.
const float kHostUnwritten = std::bit_cast<float>(0x7fc0d00dU);
const float kDeviceUnwritten = std::bit_cast<float>(0x7fc0beefU);

auto extent(int n) {
    return static_cast<std::size_t>(n);
}

// n elements on the device, zero or a copy of host's.
template <typename T>
class Device {
public:
    explicit Device(std::size_t n) : n_(n) {
        if (n_ > 0) {
            EXPECT_EQ(cudaMalloc(&data_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(data_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        if (n_ > 0) {
            EXPECT_EQ(cudaMemcpy(data_, host.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&&) = delete;
    Device& operator=(Device&&) = delete;
    ~Device() {
        if (data_ != nullptr) {
            (void)cudaFree(data_);
        }
    }

    [[nodiscard]] T* get() const { return data_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(n_);
        if (n_ > 0) {
            EXPECT_EQ(cudaMemcpy(host.data(), data_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t n_;
};

// Where two arrays first differ in their bits, or nothing.
template <typename T>
std::string difference(const char* name, const std::vector<T>& device, const std::vector<T>& host) {
    if (device.size() != host.size()) {
        return std::string(name) + ": sizes differ";
    }
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (std::bit_cast<std::array<unsigned char, sizeof(T)>>(device[i]) !=
            std::bit_cast<std::array<unsigned char, sizeof(T)>>(host[i])) {
            return std::string(name) + "[" + std::to_string(i) + "]: device " +
                   std::to_string(device[i]) + ", host " + std::to_string(host[i]);
        }
    }
    return "";
}

// The test's own directory, which it works in while it lasts: XNL_INIT
// writes files.
class InDirectory {
public:
    InDirectory() {
        const ::testing::TestInfo* test = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = home_ / "xnl_gpu_test" / (std::string(test->test_suite_name()) + "." + test->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
        fs::current_path(dir_);
    }
    InDirectory(const InDirectory&) = delete;
    InDirectory& operator=(const InDirectory&) = delete;
    InDirectory(InDirectory&&) = delete;
    InDirectory& operator=(InDirectory&&) = delete;
    ~InDirectory() {
        fs::current_path(home_);
        fs::remove_all(dir_);
    }

private:
    fs::path home_ = fs::current_path();
    fs::path dir_;
};

// A spectral grid as SWCOMP gives XNL_INIT and SWINTFXNL: nsig radian
// frequencies from flow to fhigh (Hz) on a logarithmic grid, and ndir
// directions over the full circle from half a step, in degrees and as
// SPCDIR(MDC, 6), whose first column holds them in radians.
struct Grid {
    int nsig = 0;
    int ndir = 0;
    std::vector<float> sigma;
    std::vector<float> dird;
    std::vector<float> spcdir;
};

// The module state of a computation of QUAD 50 + iquad on nsig frequencies
// from flow to fhigh and ndir directions, as SWCOMP has it before XNL_INIT;
// and its grid.
std::unique_ptr<model::Modules> computation(int iquad, int nsig, int ndir, float flow, float fhigh,
                                            Grid& g) {
    auto m = std::make_unique<model::Modules>();
    auto& c3 = m->swcomm3;
    c3.grav = 9.81F;
    c3.pi = 4.F * math::atan(1.F);
    c3.pi2 = 2.F * c3.pi;
    c3.pwind(16) = 1.28F;
    c3.pwind(17) = 1025.F;
    c3.depmin = 0.05F;
    swan::init_constants(*m);

    g.nsig = nsig;
    g.ndir = ndir;
    const float slow = c3.pi2 * flow;
    const float sfac = math::exp(math::log((c3.pi2 * fhigh) / slow) / static_cast<float>(nsig - 1));
    g.sigma.assign(extent(nsig), slow);
    for (std::size_t is = 1; is < g.sigma.size(); ++is) {
        g.sigma[is] = g.sigma[is - 1] * sfac;
    }
    const float ddir = c3.pi2 / static_cast<float>(ndir);
    g.spcdir.assign(extent(ndir) * 6, -9.F);
    g.dird.resize(extent(ndir));
    for (std::size_t id = 0; id < extent(ndir); ++id) {
        g.spcdir[id] = (0.5F * ddir) + (static_cast<float>(id) * ddir);
        g.dird[id] = (g.spcdir[id] * 180.F) / c3.pi;
    }

    c3.iquad = 50 + iquad;
    c3.msc = nsig;
    c3.mdc = ndir;
    c3.pwtail(1) = 4.F;
    c3.itermx = 2;
    return m;
}

// The port's XNL_INIT of m's computation on grid g with depths,
// DEP2(2:MCGRD), as SWCOMP calls it.
void run_xnl_init(model::Modules& m, const Grid& g, const std::vector<float>& depths) {
    const auto& c3 = m.swcomm3;
    fortran::Io io;
    int ierror = 0;
    swan::xnl_init(m, io, g.sigma.data(), g.dird.data(), g.nsig, g.ndir, -c3.pwtail(1), c3.grav,
                   depths.data(), static_cast<int>(depths.size()), c3.iquad - 50, 3, 1, ierror);
    EXPECT_EQ(ierror, 0);
}

// The same after XNL_INIT.
std::unique_ptr<model::Modules> initialised(int iquad, int nsig, int ndir, float flow, float fhigh,
                                            const std::vector<float>& depths, Grid& g) {
    auto m = computation(iquad, nsig, ndir, flow, fhigh, g);
    run_xnl_init(*m, g, depths);
    return m;
}

// A JONSWAP-like action density spectrum A(sigma, theta), (NDIR, NSIG) as
// SWAN holds it, peaking at fp (Hz) towards theta0, with a cos^2s
// spreading and noise of up to noise.
std::vector<float> spectrum(const Grid& g, float fp, float theta0, float s, float noise,
                            std::mt19937& rng) {
    std::uniform_real_distribution<float> unit(0.F, 1.F);
    std::vector<float> a(extent(g.ndir) * extent(g.nsig));
    const float sigp = 2.F * 3.14159265F * fp;
    for (int is = 0; is < g.nsig; ++is) {
        const float r = g.sigma[extent(is)] / sigp;
        const float width = r < 1.F ? 0.07F : 0.09F;
        const float e =
            (0.01F / math::pow(r, 5.F)) * math::exp(-1.25F / math::pow(r, 4.F)) *
            math::pow(3.3F, math::exp(-((r - 1.F) * (r - 1.F)) / (2.F * width * width)));
        for (int id = 0; id < g.ndir; ++id) {
            const float spread =
                math::pow(std::abs(math::cos(0.5F * (g.spcdir[extent(id)] - theta0))), 2.F * s);
            a[extent(is) * extent(g.ndir) + extent(id)] =
                ((e * spread) / g.sigma[extent(is)]) * (1.F + (noise * (unit(rng) - 0.5F)));
        }
    }
    return a;
}

// A view on the device, at data, with the bounds of host.
template <typename T, std::size_t Rank>
fortran::ArrayView<const T, Rank> on_device(const fortran::ArrayView<const T, Rank>& host,
                                            const T* data) {
    std::array<fortran::Bounds, Rank> bounds{};
    for (std::size_t d = 0; d < Rank; ++d) {
        bounds[d] = fortran::Bounds(host.lbound(d), host.ubound(d));
    }
    return {data, bounds};
}

// The tables on the device, and their view there.
class DeviceTables {
public:
    explicit DeviceTables(const swan::XnlTables& t)
        : q_sig_(t.q_sig),
          q_ad_(t.q_ad),
          grid_(t.grid),
          records_(t.records),
          offsets_(t.offsets),
          class_of_point_(t.class_of_point),
          grid_of_point_(t.grid_of_point),
          view_(t.view()) {
        view_.q_sig = on_device(view_.q_sig, q_sig_.get());
        view_.q_ad = on_device(view_.q_ad, q_ad_.get());
        view_.grid = on_device(view_.grid, grid_.get());
        view_.records = on_device(view_.records, records_.get());
        view_.offsets = on_device(view_.offsets, offsets_.get());
        view_.class_of_point = on_device(view_.class_of_point, class_of_point_.get());
        view_.grid_of_point = on_device(view_.grid_of_point, grid_of_point_.get());
    }

    [[nodiscard]] const model::XnlView& view() const { return view_; }

private:
    Device<float> q_sig_;
    Device<float> q_ad_;
    Device<float> grid_;
    Device<model::XnlLocusRecord> records_;
    Device<std::uint32_t> offsets_;
    Device<int> class_of_point_;
    Device<int> grid_of_point_;
    model::XnlView view_;
};

// The tables of the module state m, which XNL_INIT left for depths.
swan::XnlTables tables_of(model::Modules& m, const std::vector<float>& depths) {
    fortran::Io io;
    swan::XnlTables tables;
    EXPECT_EQ(
        swan::xnl_tables(m, io, 0, depths.data(), static_cast<int>(depths.size()), true, tables),
        "");
    return tables;
}

// The configuration (IK1, IA1, IK3, IA3) of index i, in the order of the
// indices: IA3 first.
struct Configuration {
    int ik1;
    int ia1;
    int ik3;
    int ia3;
};

__device__ Configuration configuration(int i, int nkq, int naq) {
    return {.ik1 = (i / (naq * nkq * naq)) + 1,
            .ia1 = ((i / (naq * nkq)) % naq) + 1,
            .ik3 = ((i / naq) % nkq) + 1,
            .ia3 = (i % naq) + 1};
}

// XNL_T13 of class klass at every configuration that Q_XNL4V4 integrates with
// its symmetry, IK3 from IK1 up, a thread each, and 0 at the others.
__global__ void t13_on_device(model::XnlView v, int klass, const float* nspec, float* t13) {
    const int nkq = v.s.nkq;
    const int naq = v.s.naq;
    const int n = nkq * naq * nkq * naq;
    for (int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < n;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const Configuration c = configuration(i, nkq, naq);
        t13[i] = c.ik3 < c.ik1 ? 0.F : swan::xnl_t13(v, klass, nspec, c.ik1, c.ia1, c.ik3, c.ia3);
    }
}

// XNL_T13 of each class on the device against the host's, which loops over
// the configurations itself and must integrate configurations of them.
void expect_t13(const std::string& name, int iquad, int nsig, int ndir, float flow, float fhigh,
                const std::vector<float>& depths, int configurations) {
    const InDirectory dir;
    Grid g;
    const auto m = initialised(iquad, nsig, ndir, flow, fhigh, depths, g);
    const swan::XnlTables tables = tables_of(*m, depths);
    EXPECT_EQ(tables.classes, iquad == 3 ? static_cast<int>(depths.size()) : 1) << name;
    const DeviceTables device(tables);
    const model::XnlView host = tables.view();
    // An action density N(kx, ky), (NKQ, NAQ).
    std::mt19937 rng(5501);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    const std::vector<float> a = spectrum(g, 0.12F, 1.F, 2.F, 0.3F, rng);
    std::vector<float> nspec(a.size());
    for (std::size_t ik = 0; ik < extent(nsig); ++ik) {
        for (std::size_t ia = 0; ia < extent(ndir); ++ia) {
            nspec[ia * extent(nsig) + ik] = a[ik * extent(ndir) + ia];
        }
    }
    const Device<float> d_nspec(nspec);
    const int n = nsig * ndir * nsig * ndir;
    for (int klass = 1; klass <= tables.classes; ++klass) {
        const Device<float> d_t13(std::vector<float>(extent(n), kDeviceUnwritten));
        t13_on_device<<<(n + 255) / 256, 256>>>(device.view(), klass, d_nspec.get(), d_t13.get());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << name;
        std::vector<float> t13;
        int integrated = 0;
        int transfers = 0;
        for (int ik1 = 1; ik1 <= nsig; ++ik1) {
            for (int ia1 = 1; ia1 <= ndir; ++ia1) {
                for (int ik3 = 1; ik3 <= nsig; ++ik3) {
                    for (int ia3 = 1; ia3 <= ndir; ++ia3) {
                        float value = 0.F;
                        if (ik3 >= ik1) {
                            value = swan::xnl_t13(host, klass, nspec.data(), ik1, ia1, ik3, ia3);
                            ++integrated;
                            transfers += std::isfinite(value) && value != 0.F ? 1 : 0;
                        }
                        t13.push_back(value);
                    }
                }
            }
        }
        EXPECT_EQ(integrated, configurations) << name;
        EXPECT_GT(transfers, 0) << name << ", class " << klass;
        EXPECT_EQ(difference("T13", d_t13.download(), t13), "")
            << name << ", class " << klass << " of " << tables.classes;
    }
}

// 98,496 configurations at 24 directions and 18 frequencies, those of the
// corpus, in deep water and in three classes of depth; 816,480 at 36 and 35.
TEST(DeviceXnl, T13MatchesTheHostAtEveryConfiguration) {
    expect_t13("corpus, deep", 1, 18, 24, 0.05F, 0.6F, {50.F}, 98'496);
    expect_t13("corpus, finite depth", 3, 18, 24, 0.05F, 0.6F, {3.F, 6.F, 10.F}, 98'496);
    expect_t13("study, deep", 1, 35, 36, 0.04F, 1.F, {50.F}, 816'480);
}

// SWINTFXNL's arguments at points, a warp each.
struct Points {
    const float* ac2;
    const float* spcsig;
    const float* spcdir;
    int mdc;
    int msc;
    int mcgrd;
    const float* dep2;
    int iqtype;
    float* memnl4;
    // KCGRD(5) of each point.
    const int* kcgrd;
    int* ierror;
};

// SWINTFXNL's device overload, which reads no module state, at a point a
// warp. Every lane runs it, each with an error of its own, as SOURCE's lanes
// have, and lane 0 gives it.
__global__ void swintfxnl_on_device(model::Sweep* m, fortran::Io* io, Points p) {
    const auto b = static_cast<int>(blockIdx.x);
    int ierror = 0;
    swan::swintfxnl(*m, *io, p.ac2, p.spcsig, p.spcdir, p.mdc, p.msc, p.mcgrd, p.dep2, p.iqtype,
                    p.memnl4, p.kcgrd + (5 * b), 5, ierror);
    fortran::on_one_lane([&] { p.ierror[b] = ierror; });
}

// XNL_DENSITY's arguments at points, a warp each: each one's spectrum
// A(sigma, theta) as (NKQ, NAQ), spectral grid and its depth.
struct Densities {
    const float* aquad;
    const float* sigma;
    const int* grid;
    const float* depth;
    float* cg;
    float* nspec;
};

__global__ void density_on_device(model::XnlView v, Densities d) {
    const auto b = static_cast<int>(blockIdx.x);
    const int bins = v.s.nkq * v.s.naq;
    swan::xnl_density(v, d.grid[b], d.aquad + (b * bins), d.sigma, d.depth[b], d.cg + (b * v.s.nkq),
                      d.nspec + (b * bins));
}

// The scratch of the warps' Automatic arrays.
class Scratch {
public:
    explicit Scratch(int warps)
        : arena_(kBytes * extent(warps)),
          tops_(backend::cuda::kScratchTopsPerWarp * extent(warps)) {
        backend::cuda::set_scratch(
            backend::cuda::scratch_arenas(arena_.get(), kBytes, warps, tops_.get()));
    }

private:
    static constexpr std::size_t kBytes = std::size_t{1} << 20;
    Device<std::byte> arena_;
    Device<std::size_t> tops_;
};

// m's sweep state on the device, as the CUDA backend gives a warp its own.
class DeviceSweep {
public:
    explicit DeviceSweep(model::Modules& m) {
        model::Sweep s;
        model::load(s, m);
        s.host = nullptr;
        EXPECT_EQ(cudaMalloc(&data_, sizeof s), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(data_, &s, sizeof s, cudaMemcpyHostToDevice), cudaSuccess);
    }
    DeviceSweep(const DeviceSweep&) = delete;
    DeviceSweep& operator=(const DeviceSweep&) = delete;
    DeviceSweep(DeviceSweep&&) = delete;
    DeviceSweep& operator=(DeviceSweep&&) = delete;
    ~DeviceSweep() { (void)cudaFree(data_); }

    [[nodiscard]] model::Sweep* get() const { return data_; }

private:
    model::Sweep* data_ = nullptr;
};

// The corpus's spectral grid, CIRCLE 24 0.05 0.6 17, at the depths DEP2(MCGRD),
// the dummy point's first, wet_points of them wet: SWINTFXNL at every wet
// point, on the device and on the host, each side's arrays starting from
// values of its own.
void expect_points(const std::string& name, int iquad, const std::vector<float>& dep2,
                   int wet_points) {
    const InDirectory dir;
    const int mcgrd = static_cast<int>(dep2.size());
    const std::vector<float> depths(dep2.begin() + 1, dep2.end());
    Grid g;
    const auto m = initialised(iquad, 18, 24, 0.05F, 0.6F, depths, g);
    const swan::XnlTables tables = tables_of(*m, depths);
    const DeviceTables device(tables);
    const model::XnlView host = tables.view();
    const int ndir = g.ndir;
    const int nsig = g.nsig;
    const std::size_t bins = extent(ndir) * extent(nsig);

    // AC2(MDC, MSC, MCGRD): wind seas from turning directions, and at every
    // third point a swell too.
    std::mt19937 rng(5602);  // NOLINT(cert-msc32-c,cert-msc51-cpp): the same samples every run
    std::vector<float> ac2;
    for (int kc = 1; kc <= mcgrd; ++kc) {
        std::vector<float> a = spectrum(g, 0.1F + (0.01F * static_cast<float>(kc % 5)),
                                        0.3F * static_cast<float>(kc), 3.F, 0.2F, rng);
        if (kc % 3 == 0) {
            const std::vector<float> swell = spectrum(g, 0.07F, 2.F, 8.F, 0.1F, rng);
            for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] += swell[i];
            }
        }
        ac2.insert(ac2.end(), a.begin(), a.end());
    }
    std::vector<int> wet;
    for (int kc = 2; kc <= mcgrd; ++kc) {
        if (dep2[extent(kc - 1)] > m->swcomm3.depmin) {
            wet.push_back(kc);
        }
    }
    const auto points = static_cast<int>(wet.size());
    ASSERT_EQ(points, wet_points) << name;
    std::vector<int> kcgrd;
    for (const int kc : wet) {
        kcgrd.insert(kcgrd.end(), {kc, 1, 1, 1, 1});
    }

    // On the host: the point routine at each point, one after another.
    fortran::Io io;
    const int iqtype = 50 + iquad;
    std::vector<float> memnl4(bins * extent(mcgrd), kHostUnwritten);
    std::vector<int> ierror(extent(points), -9);
    for (int p = 0; p < points; ++p) {
        swan::xnl_point(*m, io, host, ac2.data(), g.sigma.data(), g.spcdir.data(), ndir, nsig,
                        mcgrd, dep2.data(), iqtype, memnl4.data(), &kcgrd[extent(5 * p)], 5,
                        ierror[extent(p)]);
    }
    // The action density at each point, on its spectral grid and at its depth.
    std::vector<float> aquad;
    std::vector<int> grid;
    std::vector<float> depth;
    for (const int kc : wet) {
        for (int ia = 0; ia < ndir; ++ia) {
            for (int ik = 0; ik < nsig; ++ik) {
                aquad.push_back(
                    ac2[(extent(kc - 1) * bins) + (extent(ik) * extent(ndir)) + extent(ia)]);
            }
        }
        grid.push_back(host.grid_of_point(kc));
        depth.push_back(iquad == 3 ? dep2[extent(kc - 1)] : host.s.q_maxdepth);
    }
    std::vector<float> cg(extent(points) * extent(nsig), kHostUnwritten);
    std::vector<float> nspec(extent(points) * bins, kHostUnwritten);
    for (int p = 0; p < points; ++p) {
        swan::xnl_density(host, grid[extent(p)], &aquad[extent(p) * bins], g.sigma.data(),
                          depth[extent(p)], &cg[extent(p) * extent(nsig)],
                          &nspec[extent(p) * bins]);
    }

    // On the device: every point at once, a warp each.
    const Device<float> d_ac2(ac2), d_sigma(g.sigma), d_spcdir(g.spcdir), d_dep2(dep2);
    const Device<float> d_memnl4(std::vector<float>(bins * extent(mcgrd), kDeviceUnwritten));
    const Device<int> d_kcgrd(kcgrd), d_ierror(std::vector<int>(extent(points), -8));
    const DeviceSweep sweep(*m);
    const Scratch scratch(points);
    model::SweepArrays arrays;
    arrays.xnl = device.view();
    backend::cuda::set_sweep_arrays(arrays);
    const Points p{.ac2 = d_ac2.get(),
                   .spcsig = d_sigma.get(),
                   .spcdir = d_spcdir.get(),
                   .mdc = ndir,
                   .msc = nsig,
                   .mcgrd = mcgrd,
                   .dep2 = d_dep2.get(),
                   .iqtype = iqtype,
                   .memnl4 = d_memnl4.get(),
                   .kcgrd = d_kcgrd.get(),
                   .ierror = d_ierror.get()};
    swintfxnl_on_device<<<static_cast<unsigned int>(points), kLanes>>>(sweep.get(), &io, p);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << name;
    const Device<float> d_aquad(aquad);
    const Device<float> d_cg(std::vector<float>(cg.size(), kDeviceUnwritten));
    const Device<float> d_nspec(std::vector<float>(nspec.size(), kDeviceUnwritten));
    const Device<int> d_grid(grid);
    const Device<float> d_depth(depth);
    density_on_device<<<static_cast<unsigned int>(points), kLanes>>>(
        device.view(), Densities{.aquad = d_aquad.get(),
                                 .sigma = d_sigma.get(),
                                 .grid = d_grid.get(),
                                 .depth = d_depth.get(),
                                 .cg = d_cg.get(),
                                 .nspec = d_nspec.get()});
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << name;

    EXPECT_EQ(difference("CG", d_cg.download(), cg), "") << name;
    EXPECT_EQ(difference("NSPEC", d_nspec.download(), nspec), "") << name;
    // The host's transfer at the wet points, and elsewhere the device's own
    // initial values, which nothing may change.
    std::vector<float> expected(memnl4.size(), kDeviceUnwritten);
    int transfers = 0;
    for (const int kc : wet) {
        const auto plane = memnl4.begin() + static_cast<std::ptrdiff_t>(extent(kc - 1) * bins);
        std::copy_n(plane, bins, expected.begin() + (plane - memnl4.begin()));
        transfers += std::any_of(plane, plane + static_cast<std::ptrdiff_t>(bins),
                                 [](float s) { return std::isfinite(s) && s != 0.F; })
                         ? 1
                         : 0;
    }
    EXPECT_EQ(difference("MEMNL4", d_memnl4.download(), expected), "") << name;
    EXPECT_EQ(transfers, points) << name;
    EXPECT_EQ(d_ierror.download(), ierror) << name;
}

// The depths of the corpus's xnl-deep (QUAD 51 and 52) and xnl-finite-depth
// (53), the latter with 6.02 m, in the class of 6 m; and shallow water for
// the depth scaling of 52, with a dry point.
TEST(DeviceXnl, PointsMatchTheHost) {
    const std::vector<float> deep = {-1.F, 40.F, 45.F, 50.F, 55.F, 60.F, 42.F, 47.F,
                                     52.F, 57.F, 62.F, 44.F, 49.F, 54.F, 59.F, 64.F};
    expect_points("QUAD 51", 1, deep, 15);
    expect_points("QUAD 52", 2, deep, 15);
    expect_points("QUAD 52, shallow", 2, {-1.F, 2.F, 3.5F, 5.F, 8.F, 0.02F}, 4);
    expect_points("QUAD 53", 3, {-1.F, 10.F, 8.F, 6.02F, 6.F, 5.F, 4.F, 3.F, -1.F}, 7);
}

// The CUDA backend's hooks around XNL_INIT: before it, they refuse a settings
// file; after it, its error, naming the files it left; and otherwise they put
// the tables on the device.
TEST(DeviceXnl, HooksRefuseBeforeAndAfterXnlInit) {
    const InDirectory dir;
    const std::vector<float> depths = {40.F, 45.F};
    Grid g;
    const auto m = computation(1, 18, 24, 0.05F, 0.6F, g);
    fortran::Io io;
    backend::cuda::CudaBackend cuda;
    const auto refusal = [&](auto&& hook) {
        try {
            hook();
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string("none");
    };

    std::ofstream("xnl4v5.cfg").close();
    EXPECT_EQ(refusal([&] { cuda.admit_exact_quadruplets(*m, io, depths.data(), 2); }),
              "the CUDA backend cannot run this computation: the exact quadruplets with the "
              "settings of xnl4v5.cfg. Run with --backend cpu.");
    fs::remove("xnl4v5.cfg");
    EXPECT_EQ(refusal([&] { cuda.admit_exact_quadruplets(*m, io, depths.data(), 2); }), "none");
    run_xnl_init(*m, g, depths);
    EXPECT_EQ(refusal([&] { cuda.prepare_exact_quadruplets(*m, io, 7); }),
              "the CUDA backend cannot run this computation: the exact quadruplets: XNL_INIT "
              "returned the error 7. XNL_INIT has run already: it deleted any earlier "
              "xnl4v5.err and left xnl4v5.log, xnl4v5.prt and quad99999.bqf in the working "
              "directory. Run with --backend cpu.");
    EXPECT_EQ(refusal([&] { cuda.prepare_exact_quadruplets(*m, io, 0); }), "none");
}

}  // namespace
}  // namespace barracuda
