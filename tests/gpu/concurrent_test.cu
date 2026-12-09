// BarraCUDA
// Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
//
// SPDX-License-Identifier: GPL-3.0-or-later

// DO CONCURRENT on a device (fortran/concurrent.hpp): a warp's lanes share
// out the iterations, each exactly once, and after the loop every lane sees
// what every iteration wrote. Then broadcast and on_one_lane, for the work
// whose result one lane holds or that one lane must do, and do_concurrent_if,
// for a loop that is concurrent in some runs only.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "fortran/concurrent.hpp"

namespace barracuda::fortran {
namespace {

// Each iteration of an ni by nj nest counts its visit, atomically so that a
// second visit shows; then each lane adds up all the visits it sees.
__global__ void visit_and_count(int ni, int nj, int* visits, int* seen) {
    do_concurrent(1, ni, 1, nj,
                  [&](int i, int j) { atomicAdd(&visits[(j - 1) * ni + (i - 1)], 1); });
    int total = 0;
    for (int k = 0; k < ni * nj; ++k) {
        total += visits[k];
    }
    seen[lane()] = total;
}

__global__ void visit_and_count_1d(int n, int* visits, int* seen) {
    do_concurrent(1, n, [&](int i) { atomicAdd(&visits[i - 1], 1); });
    int total = 0;
    for (int k = 0; k < n; ++k) {
        total += visits[k];
    }
    seen[lane()] = total;
}

struct Visits {
    std::vector<int> visits;
    std::vector<int> seen;
};

template <typename Launch>
Visits run(int elements, Launch launch) {
    int* visits = nullptr;
    int* seen = nullptr;
    EXPECT_EQ(cudaMalloc(&visits, sizeof(int) * static_cast<std::size_t>(elements + 1)),
              cudaSuccess);
    EXPECT_EQ(cudaMalloc(&seen, sizeof(int) * 32), cudaSuccess);
    EXPECT_EQ(cudaMemset(visits, 0, sizeof(int) * static_cast<std::size_t>(elements + 1)),
              cudaSuccess);
    launch(visits, seen);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Visits out{std::vector<int>(static_cast<std::size_t>(elements)), std::vector<int>(32)};
    EXPECT_EQ(cudaMemcpy(out.visits.data(), visits, sizeof(int) * out.visits.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(out.seen.data(), seen, sizeof(int) * 32, cudaMemcpyDeviceToHost),
              cudaSuccess);
    (void)cudaFree(visits);
    (void)cudaFree(seen);
    return out;
}

class DoConcurrentNest : public ::testing::TestWithParam<std::pair<int, int>> {};

TEST_P(DoConcurrentNest, VisitsEachIterationOnceAndShowsAllToEveryLane) {
    const auto [ni, nj] = GetParam();
    const Visits v = run(
        ni * nj, [&](int* visits, int* seen) { visit_and_count<<<1, 32>>>(ni, nj, visits, seen); });
    EXPECT_EQ(v.visits, std::vector<int>(static_cast<std::size_t>(ni * nj), 1));
    EXPECT_EQ(v.seen, std::vector<int>(32, ni * nj));
}

// A spectrum of 36 directions by 34 frequencies; nests narrower than a warp,
// as wide as one, and empty.
INSTANTIATE_TEST_SUITE_P(Shapes, DoConcurrentNest,
                         ::testing::Values(std::pair{36, 34}, std::pair{5, 3}, std::pair{32, 2},
                                           std::pair{1, 40}, std::pair{33, 1}, std::pair{0, 5},
                                           std::pair{4, 0}));

TEST(DoConcurrent, VisitsEachIterationOfALoopOnce) {
    for (const int n : {0, 1, 31, 32, 33, 1224}) {
        const Visits v =
            run(n, [&](int* visits, int* seen) { visit_and_count_1d<<<1, 32>>>(n, visits, seen); });
        EXPECT_EQ(v.visits, std::vector<int>(static_cast<std::size_t>(n), 1)) << n;
        EXPECT_EQ(v.seen, std::vector<int>(32, n)) << n;
    }
}

// A value each lane holds, broadcast, and a value a DO CONCURRENT of one
// iteration sets on the first lane only, as KSCIP1 does for PEREXC.
__global__ void broadcast_values(float* own, float* one) {
    own[lane()] = broadcast(static_cast<float>(7 + (3 * lane())));
    float k = 0.F;
    do_concurrent(1, 1, [&](int) { k = 42.5F; });
    one[lane()] = broadcast(k);
}

TEST(Broadcast, GivesEveryLaneTheFirstLanesValue) {
    float* own = nullptr;
    float* one = nullptr;
    ASSERT_EQ(cudaMalloc(&own, sizeof(float) * 32), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&one, sizeof(float) * 32), cudaSuccess);
    broadcast_values<<<1, 32>>>(own, one);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> got_own(32);
    std::vector<float> got_one(32);
    EXPECT_EQ(cudaMemcpy(got_own.data(), own, sizeof(float) * 32, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(got_one.data(), one, sizeof(float) * 32, cudaMemcpyDeviceToHost),
              cudaSuccess);
    (void)cudaFree(own);
    (void)cudaFree(one);
    EXPECT_EQ(got_own, std::vector<float>(32, 7.F));
    EXPECT_EQ(got_one, std::vector<float>(32, 42.5F));
}

// A body that adds to one element many times, as HJLIM's limited bins add to
// NFLIM, on one lane; then every lane reads the element.
__global__ void count_on_one_lane(int* runs, int* total, int* seen) {
    on_one_lane([&] {
        atomicAdd(runs, 1);
        for (int i = 0; i < 100; ++i) {
            *total = *total + 1;
        }
    });
    seen[lane()] = *total;
}

TEST(OnOneLane, RunsItsBodyOnceAndShowsItsWritesToEveryLane) {
    int* counts = nullptr;
    ASSERT_EQ(cudaMalloc(&counts, sizeof(int) * 34), cudaSuccess);
    ASSERT_EQ(cudaMemset(counts, 0, sizeof(int) * 34), cudaSuccess);
    count_on_one_lane<<<1, 32>>>(counts, counts + 1, counts + 2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<int> got(34);
    EXPECT_EQ(cudaMemcpy(got.data(), counts, sizeof(int) * 34, cudaMemcpyDeviceToHost),
              cudaSuccess);
    (void)cudaFree(counts);
    EXPECT_EQ(got[0], 1);
    EXPECT_EQ(got[1], 100);
    EXPECT_EQ(std::vector<int>(got.begin() + 2, got.end()), std::vector<int>(32, 100));
}

// Each iteration of do_concurrent_if counts its run, and records the lane
// that ran it and its place among the runs; then each lane adds up the runs it
// sees.
__global__ void run_do_concurrent_if(bool concurrent, int n, int* runs, int* lanes_of, int* places,
                                     int* next, int* seen) {
    do_concurrent_if(concurrent, 1, n, [&](int i) {
        atomicAdd(&runs[i - 1], 1);
        lanes_of[i - 1] = lane();
        places[i - 1] = atomicAdd(next, 1);
    });
    int total = 0;
    for (int k = 0; k < n; ++k) {
        total += runs[k];
    }
    seen[lane()] = total;
}

// Its concurrent loop shares the iterations out as do_concurrent does, and its
// ordinary loop runs them on lane 0 in order; after either, every lane sees
// what every iteration wrote.
TEST(DoConcurrentIf, SharesOutTheConcurrentLoopAndRunsTheOrdinaryOneInOrderOnLaneZero) {
    for (const bool concurrent : {true, false}) {
        for (const int n : {0, 1, 33, 70}) {
            const auto count = static_cast<std::size_t>(n);
            std::vector<int> out((3 * count) + 1 + 32, 0);
            int* d = nullptr;
            ASSERT_EQ(cudaMalloc(&d, sizeof(int) * out.size()), cudaSuccess);
            ASSERT_EQ(cudaMemset(d, 0, sizeof(int) * out.size()), cudaSuccess);
            run_do_concurrent_if<<<1, 32>>>(concurrent, n, d, d + count, d + (2 * count),
                                            d + (3 * count), d + (3 * count) + 1);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(out.data(), d, sizeof(int) * out.size(), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            (void)cudaFree(d);
            const std::string name =
                std::string(concurrent ? "concurrent" : "ordinary") + ", " + std::to_string(n);
            std::vector<int> lanes_of(count);
            std::vector<int> places(count);
            for (std::size_t k = 0; k < count; ++k) {
                lanes_of[k] = concurrent ? static_cast<int>(k % 32) : 0;
                places[k] = static_cast<int>(k);
            }
            const auto part = [&](std::size_t first, std::size_t size) {
                return std::vector<int>(out.begin() + static_cast<std::ptrdiff_t>(first),
                                        out.begin() + static_cast<std::ptrdiff_t>(first + size));
            };
            EXPECT_EQ(part(0, count), std::vector<int>(count, 1)) << name;
            EXPECT_EQ(part(count, count), lanes_of) << name;
            if (!concurrent) {
                EXPECT_EQ(part(2 * count, count), places) << name;
            }
            EXPECT_EQ(part((3 * count) + 1, 32), std::vector<int>(32, n)) << name;
        }
    }
}

}  // namespace
}  // namespace barracuda::fortran
