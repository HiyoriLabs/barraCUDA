# The CPU/GPU benchmark

Where BarraCUDA has a practical advantage over well-used CPU
hardware, SWAN's OpenMP and MPI builds included, not only over serial SWAN.

- Protocol and results. [`tools/bench.py`](../tools/bench.py) runs the
  protocol from the plans in [`tools/bench/`](../tools/bench/).
- Measures; changes nothing. Parity contract per [`README.md`](../README.md#parity):
  outputs and iteration counts byte-identical to the same-machine serial
  reference; reference, comparison and corpus unchanged.
- SWAN's OpenMP and MPI builds: baselines to compare with, not to match.
- Labels:
  - **measured**: timed or read on this host by this protocol;
  - **derived**: computed from measured numbers by a stated formula;
  - **projected**: estimated from other numbers (earlier measurements,
    allocation sizes, prices); never reported as measured.

[Summary](#summary) · [Results](#results-5-and-6-december-2026) ·
[Decisions](#decisions) · [Profile](#profile) · the method:
[Protocol](#protocol), [How to run](#how-to-run)

## Summary

One laptop ([the host](#the-host)), 5 and 6 December 2026. BarraCUDA and SWAN's
OpenMP build wrote serial SWAN's files byte for byte, iterations included
(measured); SWAN's own MPI builds differ, as expected.
Ensemble ratios: over the study's way, 19 serial SWAN
processes (147.3 jobs/h, measured), in the same window
([× swan](#what-is-measured)). Large-run ratios: serial SWAN's time over the
program's, end to end and per iteration.

| Result | Value | Label | Section |
|---|---|---|---|
| Ensemble: BarraCUDA GPU, 10 runs under MPS | 11.88× | derived | [Ensemble](#the-study-ensemble) |
| Ensemble: GPU and CPU backend, 10 + 10 runs | 2.81×; 2,040.2 jobs/h without the batch's tail, 7% above the GPU alone | derived | [Ensemble](#the-study-ensemble) |
| Ensemble: BarraCUDA CPU backend, 19 processes | 1.10× | derived | [Ensemble](#the-study-ensemble) |
| Ensemble: OpenMP SWAN, 10 × 2 threads | 1.04× | derived | [Ensemble](#the-study-ensemble) |
| Ensemble: serial SWAN placed best, 19 unpinned (the study's way again) | 1.03× | derived | [Ensemble](#the-study-ensemble) |
| Ensemble: MPI SWAN, 10 × 2 processes | 0.66× | derived | [Ensemble](#the-study-ensemble) |
| Large run, s04 (381,365 nodes): BarraCUDA GPU | 19.6× end to end; 50.7× per iteration | derived | [Large run](#the-single-large-simulation) |
| s04: MPI SWAN, 12 processes | 7.6×; 7.9× | derived | [Large run](#the-single-large-simulation) |
| s04: OpenMP SWAN, 6 threads | 4.5×; 4.9× | derived | [Large run](#the-single-large-simulation) |
| s04: BarraCUDA CPU backend | 1.86×; 1.92× | derived | [Large run](#the-single-large-simulation) |
| s08 (1,522,857 nodes) | MPI SWAN 15.4×, OpenMP 1.7× per iteration; the GPU cannot allocate it | derived; measured | [Large run](#the-single-large-simulation) |
| s10 (2,378,651 nodes) | Runs in no window: its startup is killed at the window's 20 GB cap, on the GPU and in serial SWAN | measured | [GPU memory](#gpu-memory) |
| MPI SWAN's output | Ensemble: iterations and every table quantity equal serial SWAN's; spectra differ, by at most 2.2e-5 absolute and 5.9% relative. Large runs: numbers and iterations equal | measured | [MPI](#mpis-numerical-differences) |
| Where each is preferable | Independent runs: the GPU, a study costing $2.50 to $2.65 against $23 to $31 the study's way. One run: the GPU up to its memory (about 1.4 million nodes); past it, MPI SWAN (not parity-equivalent) or OpenMP | projected | [Decisions](#where-each-is-preferable-on-this-host) |
| Potential optimisations, ranked | Fit more independent runs on the GPU; shorten the sweep's per-point latency; the run's start and end on the host; a 95 W power limit | projected; not measured | [Ranked](#potential-parity-preserving-optimisations-ranked) |

## Results (5 and 6 December 2026)

- Labels: measured, derived, projected, as
  [defined above](#the-cpugpu-benchmark).
- Raw records, each window's machine record and GPU samples, the summaries,
  the profile's tables: not committed.
- Host state, programs and windows: [Conditions](#conditions), at the end.

### The study ensemble

**Stage 2**: each family's best, once in each of two rounds:

| Configuration | Jobs/h, measured (CV) | × swan in its window, derived | Tail-free jobs/h, derived | Peak host memory GiB | Peak GPU memory MiB | Agreement | Study h, projected: tail-free / repeated | Study $, projected |
|---|---|---|---|---|---|---|---|---|
| `swan`, the study's way (19 serial processes) | 147.3 (4.1%, 4 measurements) | 1.00 | 196.3 | 11.4 | – | 144 of 144 jobs strict | 89.9 / 119.9 | 22.96 / 30.64 |
| `serial-best`: 19 unpinned | 147.0 (6.3%) | 1.03 | 199.6 | 11.2 | – | 96 of 96 strict | 88.4 / 120.3 | 22.58 / 30.73 |
| `omp-best`: 10 × 2 threads, a P core's two threads or two E cores | 157.1 (1.1%) | 1.04 | 182.2 | 7.9 | – | 96 of 96 strict | 96.8 / 112.3 | 24.74 / 28.69 |
| `mpi-best`: 10 × 2 processes, one per hardware thread | 99.2 (5.0%) | 0.66 | 163.9 | 7.2 | – | numbers 40 of 96, iterations 96 of 96 | 107.6 / 178.0 | 27.50 / 45.48 |
| `bcuda-cpu-best`: 19 unpinned | 157.7 (3.9%) | 1.10 | 210.1 | 11.2 | – | 96 of 96 strict | 83.9 / 111.9 | 21.45 / 28.59 |
| `gpu-best`: 10 under MPS | 1,795.1 (0.2%) | 11.88 | 1,901.8 | 8.4 | 13,014 | 96 of 96 strict | 9.3 / 9.8 | 2.50 / 2.65 |
| `hybrid-best`: 10 GPU and 10 CPU-backend runs | 403.1 (0.9%) | 2.81 | 2,040.2 | 11.1 | 12,828 | 96 of 96 strict | 8.6 / 43.8 | 2.33 / 11.82 |

- **The GPU**: 11.9× as fast as the study's way on this host, in both
  rounds (11.90 and 11.86); its runs agree byte for byte with serial SWAN,
  iterations included.
- **The CPU configurations are within each other's noise.** `serial-best`
  resolved to `swan`'s own configuration, so their pairs measure the noise
  directly: 5.3% and 10.1% within a window. OpenMP (1.04), the CPU backend
  (1.10) and serial (1.03) do not stand apart from the study's way; SWAN's
  OpenMP build agrees strictly on these inputs. MPI's long tails make it the
  slowest (0.66).
- **The mixed pool**: its 48-job batch ends with CPU-backend runs of its
  largest jobs: 403 jobs/h over the makespan. Without that tail, as in a
  study that keeps both pools busy for hours: 2,040 jobs/h (derived), 7%
  above the GPU alone's 1,902; the CPU cores, idle beside the GPU, add a
  little.
- **Cost** (projected, from the measured rates and `prices.json`): a study of
  17,640 runs costs $2.50 to $2.65 on the GPU, $23 to $31 the study's way
  here. To match the GPU's $0.150 per thousand runs, a 192-core AWS
  hpc7a.96xlarge ($9.08 per hour) would have to complete 60,349 runs per
  hour; one H100 (p5.4xlarge, $6.88), 45,732. Requirements, not measurements
  of those instances.

#### Detail: stages 1 and 1b

**Stage 1** (on `tune`, two iterations per run): jobs per hour over the 48
jobs' makespan (measured), and × `swan` in the same window (derived). Every
candidate but MPI agreed with the serial reference strictly, 48 of 48 jobs.

| Family | Window | Candidate: jobs/h (× swan) |
|---|---|---|
| (baseline) | A | `swan` 1,065.1 (1.00); `swan-end` 1,007.5 (0.95) |
| serial | A | `swan-20` 1,053.9 (0.99); `swan-19` 1,024.4 (0.96); `swan-16` 919.3 (0.86); `swan-12-p` 916.0 (0.86); `swan-20-thread` 800.5 (0.75); `swan-14-core` 766.5 (0.72); `swan-6-p` 715.1 (0.67) |
| omp | A | `omp-10x2` 971.5 (0.91); `omp-10x2-smt` 933.0 (0.88); `omp-6x2-p` 902.8 (0.85); `omp-5x4` 841.4 (0.79); `omp-3x4-p` 822.3 (0.77); `omp-7x2` 777.5 (0.73); `omp-2x10` 504.0 (0.47); `omp-1x20` 428.1 (0.40) |
| (baseline) | B | `swan` 1,000.7 (1.00); `swan-end` 973.3 (0.97) |
| mpi | B | `mpi-10x2-thread` 881.2 (0.88); `mpi-7x2` 742.8 (0.74); `mpi-5x4-thread` 704.5 (0.70); `mpi-3x4` 524.5 (0.52) |
| bcuda-cpu | B | `bcuda-cpu-19` 1,124.8 (1.12); `bcuda-cpu-20-thread` 866.2 (0.87); `bcuda-cpu-14-core` 852.1 (0.85) |
| gpu | B | `gpu-10-mps` 4,964.1 (4.96); `gpu-8-mps` 4,756.3 (4.75); `gpu-4-mps` 2,976.0 (2.97); `gpu-8-shared` 1,744.9 (1.74); `gpu-1` 815.2 (0.81) |
| hybrid | B | `hybrid-10+10` 2,894.2 (2.89); `hybrid-10+8e` 1,282.7 (1.28); `hybrid-8+12` 1,260.3 (1.26); `hybrid-10+8e-swan` 1,208.4 (1.21) |

**Noise** (derived): the baseline's configuration spread 5.6% within window A
(slowing as the window went on), 2.8% within window B: the noise was 5.6%.

| Family | Second's shortfall from its best | To stage 1b |
|---|---|---|
| Serial | 2.8% | yes |
| OpenMP | 4.0% | yes |
| GPU | 4.2% | yes |
| MPI | 15.7% | no |
| CPU backend | 23.0% | no |
| Mixed pools | 55.7% | no |

**Stage 1b** (on `ensemble`, runs to convergence, one window; all strict):
`swan` 158.0 jobs/h.

| Family | First: jobs/h (× swan) | Second: jobs/h (× swan) |
|---|---|---|
| Serial | `swan-19` 168.6 (1.07) | `swan-20` 163.4 (1.03) |
| OpenMP | `omp-10x2-smt` 156.2 (0.99) | `omp-10x2` 104.8 (0.66) |
| GPU | `gpu-10-mps` 1,800.8 (11.40) | `gpu-8-mps` 1,737.0 (10.99) |

### The single large simulation

**Stage 2**: three repetitions each (one for serial at s08), in seconds: end
to end, the run with the job's iterations (measured); in brackets, its cost
per iteration over the run with none (derived):

| Job (nodes, iterations) | Serial | OpenMP 6, one per P core | MPI 12, the P cores' threads | CPU backend | GPU |
|---|---|---|---|---|---|
| s01 (24,080; 3) | 10.60 (3.36) | 2.54 (0.67) | 3.47 (0.83) | 9.06 (2.83) | 2.11 (0.36) |
| s02 (95,667; 3) | 50.66 (16.20) | 11.63 (3.18) | 10.87 (3.27) | 40.57 (12.76) | 5.31 (0.80) |
| s02-conv (95,667; 9, converged) | 165.75 | 34.51 | 31.01 | 129.34 | 10.96 |
| s04 (381,365; 3) | 323.09 (104.78) | 72.42 (21.26) | 42.48 (13.34) | 173.66 (54.70) | 16.51 (2.07) |
| s08 (1,522,857; 2) | 1,971.72 (967.57) | 1,193.71 (578.37) | 133.26 (62.81) | – | cannot allocate |

- Every repetition's CV is 2.4% or less. Serial SWAN, OpenMP, the CPU backend
  and the GPU agree byte for byte, iterations included, at every size; MPI in
  numbers and iterations ([below](#mpis-numerical-differences)).
- **The GPU is the fastest up to s04** (derived). At s04: 19.6× serial
  end to end, 50.7× per iteration; 2.6× and 6.5× MPI, the fastest CPU
  configuration there, not parity-equivalent; 4.4× and 10.3× OpenMP, the
  fastest parity-equivalent one. Its lead grows with the grid, from 1.2×
  OpenMP end to end at s01 to 4.4× at s04: its time per iteration grows with
  the diagonals, not the points ([profile](#the-limiting-resources)).
- **Its start costs**: of s04's 16.5 s, 6.2 s are its three iterations; the
  rest, about 10 s, is the run's start and end on the host (its `k0`). A run
  of many iterations approaches the ratio per iteration.
- **Past the GPU's memory**, at s08, MPI is the fastest by far: 15.4×
  serial per iteration; OpenMP, 1.7×. Serial SWAN's cost per node doubles from
  s04 to s08 (967.6 s per iteration for four times the nodes of s04's
  104.8), and OpenMP's with it; MPI's subdomains avoid it.
- **The CPU backend**: 1.2× to 1.9× as fast as serial SWAN (derived),
  with identical output.

#### Detail: stage 1

**Stage 1** (s04, three iterations, one run each; end to end, measured):

| Family | Candidate: seconds |
|---|---|
| Serial | 332.9 |
| OpenMP | 6 threads, one per P core: 72.9; 12 on the P cores' threads: 75.7; 12 close: 76.4; 8 close: 93.0; 20 close or spread: 129.4 |
| MPI | 12 on the P cores' threads: 43.0; 6, one per core: 53.8; 4: 76.1; 20, one per hardware thread: 90.5; 14, one per core: 103.6 |
| Block Jacobi | 20, one per hardware thread: 73.2; 14, one per core: 79.0 |

OpenMP's spread placements ran 1.1× to 2.0× slower than close at 4 to 14
threads.

### GPU memory

- **Concurrent runs** (measured): the 16 GB holds about ten of the study's
  largest runs at once.
  - Window B's first candidate, `hybrid-16+16`, ran out: an inner s2 run
    asked for 502 MB for QTRI2; 474 MB were free.
  - A probe in a window's container (not a timing) then ran the largest jobs
    at once: 12 peaked at 15,556 MiB of the GPU's 16,376; 8 at 11,442.
  - An s2 run needs about 1.4 GB, an s8 run 1.0 GB: about 14 kB per node
    (derived), 2.5× the 5.5 kB
    [projected](#the-single-large-simulation-1), which counted AC2, not QTRI2
    and the other arrays the study's physics keeps per node.
  - Whether 12 or more runs fail depends on how their inner runs overlap: the
    candidates with 12, 16 or 20 GPU runs stay in `tune.json`, reported as
    not fitting, not measured. Window B measured 1, 4, 8 and 10 under MPS,
    and mixed pools of 8 or 10 GPU runs, instead.
- **One run** (measured; startup is `k0`, which allocates everything):
  - s04: 4.0 GB of GPU memory and 3.65 GiB of host memory on the GPU at
    startup; 4.2 GiB of GPU memory while it iterates;
  - s08 cannot start on the GPU: QTRI2's allocation of 7.25 GB finds 7.33 GB
    free;
  - the largest grid measured on the GPU: s04, 381,365 nodes. At s04's
    11.3 kB per node, the limit lies near 1.4 million nodes (projected),
    below s08's 1,522,857.
- **Host memory** (measured): s08 needs 14.3 GiB on the GPU at startup, 14.2
  GiB in serial SWAN; s10's startup, on the GPU and in serial SWAN, is killed
  at the window's 20 GB cap. So s08 runs on the CPU only; s10 in no window.

### MPI's numerical differences

From each run's verdicts (`mpi-differences.txt` beside the records):

| Runs | Iterations | Numbers |
|---|---|---|
| Ensemble, stage 2 (10 × 2 processes, runs to convergence) | Equal to serial SWAN's in all 192 steps | Every table quantity (HSIGN, RTP, TM01, DIR, DSPR, DEPTH) equal at its printed precision; the spectra differ in 51,776 densities across 56 of the 96 runs, by at most 2.2e-5 absolute and 5.9% relative |
| Stage 1 (2 and 4 processes per run) | – | Spectra differ by at most 1.1e-4 absolute and 0.3% relative; numbers equal in 22 of 48 jobs with 2 processes, 14 with 4 |
| Large runs (12 processes) | Equal in every run, `s02-conv`'s 9 included | Equal in every run: the spectral files differ in their bytes, but not one density does |
| Block Jacobi (stage 1 only, three fixed iterations) | – | Differ, as its changed update order means; its runs to convergence are an extension |

### Conditions

- **Every window**: AC power (the battery at 100%, not charging); the
  `performance` power profile (energy preference `performance` on all 20
  CPUs); driver 595.112.07 (CUDA 13.2); the GPU at its default 80 W limit;
  Dynamic Boost off. Each summary's windows table records it; no measurement
  saw it change; none started hot.
- **Image** `barracuda-mpi` (`493cee2b79bd`): gfortran and g++ 13.3.0, Open
  MPI 4.1.6; its libraries match the toolchain image's.
- **Inputs** (manifest SHA-256, first 16 digits): ensemble
  `c32819d15eb31072`, tune `bd9b038f8fdbd288`, large `8bed475c77806042`.
- **Harness and plans**: 7e7152c for window 1, then 7b4fc3f.
- **Programs**, built on 5 December from cffbeea's sources (aec41de); the
  serial reference's and its OpenMP build's sources (upstream SWAN, the math
  shim) unchanged since 3 December:

| Program | SHA-256, first 16 digits |
|---|---|
| `bcuda` (release-native, sm_89) | `aa291fb2e653f494` |
| The serial reference | `12249d4dcef93878` |
| Its OpenMP build | `ae9a55bd32547806` |
| SWAN's MPI build | `ecae8c0945de9974` |
| Block Jacobi | `b8db2187518b9717` |

| Window | Part | Time | Minutes |
|---|---|---|---|
| 1 | Stage 1, window A: serial and OpenMP, after 5 idle minutes | 5 Dec 18:15–19:29 | 74 |
| 2 | Stage 1, window B: stopped at its first candidate ([GPU memory](#gpu-memory)) | 19:29–19:34 | 5 |
| 2b | Stage 1, window B, again: MPI, CPU backend, GPU, mixed | 19:44–20:41 | 57 |
| 3 | Large run, stage 1 (s04) | 20:41–21:46 | 64 |
| 4 | Stage 1b: serial, OpenMP, GPU | 21:46–23:32 | 106 |
| 5a, 5b | Stage 2, round 1 | 23:32–01:47 | 69, 67 |
| 6a, 6b | Stage 2, round 2 | 01:47–04:04 | 70, 66 |
| 7 | GPU profile | 04:04–04:10 | 7 |
| 8 | Large run, stage 2: s08, on the CPU only | 04:10–05:55 | 105 |
| 9 | Large run, stage 2: s04 | 05:55–06:35 | 40 |
| 10 | Large run, stage 2: s02, s02-conv, s01 | 06:35–07:19 | 44 |

A CPU configuration's batch on the full ensemble ran about 18 minutes, not the
13 projected, as its largest jobs end it alone; so each stage-2 round took two
windows, each with `swan`.

## Decisions

### Where each is preferable, on this host

| Use | Preferable | Evidence |
|---|---|---|
| The study (independent runs) | The GPU | 11.9× the study's way and every tuned CPU configuration (all within about 10% of it), at about a tenth of the cost per study (projected). No CPU process, OpenMP or MPI configuration here closes the gap; a large CPU server is not measured |
| One run up to the GPU's memory (s04 ran; about 1.4 million nodes, projected) | The GPU | Ahead of MPI (2.6× end to end at s04) and OpenMP (4.4×), and further ahead as runs grow longer or larger |
| One run past the GPU's memory | SWAN's MPI build, not parity-equivalent; among parity-equivalent configurations, OpenMP | OpenMP: 1.7× serial at s08 |
| Distributed execution across nodes | Not measured here | On one node MPI suits one large run, not the study |

### Potential parity-preserving optimisations, ranked

By expected benefit, evidence and effort; gains are not measured.

| Rank | Work | Benefit | Evidence | Effort |
|---|---|---|---|---|
| 1 | Fit more independent runs on the GPU: allocate the work arrays only where the run's physics needs them; schedule runs by their memory rather than by count | The study's throughput, which rose with every run added until memory stopped it at ten; also the largest single run, which s08 exceeds | 14 kB per node, against 5 kB for AC2 itself; QTRI2's 5 kB per node is the largest single array; ten runs at once filled the 16 GB; MPS overlaps the clients' kernels for 83% of the time | Moderate. The power cap (rank 4) bounds the gain |
| 2 | Shorten the sweep's per-point latency: fewer index computations; working arrays in registers or shared memory where they fit (a point's 36 × 35 float array is 4.9 KB; an SM's 100 KB of shared memory holds about 12 KB per warp at 8 warps), keeping SWAN's order of floating-point operations | Every run's critical path, a diagonal's 0.43 to 0.58 ms; more warps per SM for concurrent runs | 255 registers and 8 warps per SM; 60% of the instructions are integer and address arithmetic; the working arrays go through global memory, 449 MB per launch at s04; spills are minor | High |
| 3 | The run's start and end on the host | About 10 s at s04, 60% of its three-iteration run; 12 to 26% of an ensemble run's CUDA span | Nsight Systems | Moderate; profile on the host first |
| 4 | The GPU's power limit, 95 W instead of 80 W | To be measured, not assumed | With ten runs the GPU was power-capped 81 to 84% of the time | – |
| 5 | Route the largest jobs to the GPU and the rest to CPU-backend workers beside it | 7% over the GPU alone (tail-free, derived) | – | Low, in the study's runner, not in `bcuda` |
| 6 | Several GPUs for independent runs | The simplest scaling for the study | Not measured | – |

In-process batching would share one context per process but not the
runs' memory; MPS already overlaps their kernels, so it belongs to rank 1, not
before it.

Not supported by this evidence:

| Candidate | Evidence |
|---|---|
| Launch fusion or CUDA graphs | The GPU idles 1 to 2% between kernels |
| Transfer work | The state is copied once per run |
| A spatial-first spectral layout | No access evidence for it: L2 hits 96%, DRAM is at 9% of its peak |
| Block Jacobi or extra local sweeps | They change SWAN's update order, so they do not satisfy the parity contract |

### Evidence for optimisation choices

| Candidate | What decides it here |
|---|---|
| Block Jacobi, extra local sweeps | SWAN's own block Jacobi (`swan-mpi-jac`): its differences and iteration counts against serial, and its speed against the block wavefront at s04 in stage 1 |
| Spatial-first spectral layout | Nsight Compute's memory access and hit rates for `barracuda_sweep_diagonal`; no layout change without measured access evidence |
| Shared-memory tiles | The measured per-warp workspace and occupancy, against the 100 KB of shared memory per SM |
| Transfers, launches, fusion | Nsight Systems' copies, synchronisations and launch gaps |
| Independent-run scheduling, several GPUs | The ensemble's GPU and mixed configurations against the tuned CPU ones; several GPUs are not measured |

### What this host cannot show

- **A laptop.** Mobile CPU and GPU in one power and thermal envelope; the GPU
  at its 80 W default (95 W at most). These results stand for this laptop
  only: not for a desktop or data-centre GPU, nor for a server CPU.
- **Power-limited.** With ten runs under MPS, the GPU was power-capped for 81
  to 84% of the ensemble's time (nvidia-smi's throttle reasons).
- **Memory.** The 16 GB holds about ten of the study's largest runs at once,
  and one run of s04's size, not s08's. The window's 20 GB of host memory, of
  the host's 31 GB, cannot start s10 in serial SWAN or on the GPU. A larger
  CPU host or GPU is a gap of this host.
- **Unavailable**, so no claims about them
  ([`tools/bench/prices.json`](../tools/bench/prices.json) lists
  documented prices for some, only to compute break-even rates):
  - a large CPU server, for example two sockets and 64 to 192 cores;
  - an MPI cluster across nodes and its interconnect (MPI runs here share
    one host's memory);
  - a desktop GPU, or a data-centre GPU (L4, L40S, A100, H100), whose double
    precision, power, cooling, memory and clocks differ from this laptop
    GPU's;
  - more than one GPU: neither the distribution of independent runs nor of
    one run over several GPUs is measured.
- **Not measured**: energy ([what is measured](#what-is-measured)); the
  extensions (the wind workload, a third stage-2 round, block Jacobi to
  convergence); in-process batching, which `bcuda` does not have.
- **Upstream SWAN's own limits**, not the comparison's
  ([not available](#not-available)): its MPI build aborts on 1-D runs; its
  MPI × OpenMP hybrid does not compile; its OpenMP build aborts with MDIA,
  which the ensemble does not use (`OFF QUAD`).

## Profile

As run ([method](#method)): release-native under Nsight Systems; prof-native
(`-lineinfo`) under Nsight Compute; the device link's resource report
(`-Xnvlink=-v -Xptxas=-v`) the same for every kernel in both builds. Times
include the profilers' overhead: not benchmark results.

### The limiting resources

Measured, each with its evidence:

1. **One run cannot fill the GPU.**
   - A sweep runs its diagonals in order, one launch each (1,299 at s04, 324
     on an s2 outer grid); a launch costs about one point's latency however
     many points its diagonal has: 429 µs for 2 points, 580 µs for 444.
   - One warp per point; the 255 registers allow 8 warps per SM, 608 on the
     GPU. s04's longest diagonal: 11.5% achieved occupancy, 9.7% of the SMs'
     throughput; a short one: 2.1%.
   - A run's time per iteration grows mostly with its diagonals (mx + my),
     not its points.
2. **Within a point, the warp waits on memory latency, not bandwidth.**
   - Each point executes about 58,000 warp instructions per launch, one every
     17 cycles or so at 1.68 GHz.
   - Integer and address arithmetic and branches: 60% (IMAD 20%, IADD3 13%,
     ISETP 9%, LEA 8%, BRA 7%); floating point: 9%.
   - The point's working arrays (IMATDA, IMATRA, IMATLA, IMATUA, CAS, CAD,
     CAX, AC2): in global memory, served from L1 and L2. A launch of 444
     points stores 125 MB and loads 324 MB, at 9% of DRAM's peak. The
     automatic arrays' whole-array assignments (`fill`) alone: about 10% of
     the stores.
   - Local memory: the 880-byte frame's per-thread arrays, 41.5 MB of loads
     per launch at a 65% L1 hit rate. Register spills: 3.5% of its local
     instructions.
3. **Independent runs fill the GPU, until memory or power runs out.** Under
   MPS the clients' kernels overlap (83%); the ensemble's rate rose with every
   run added: 815, 2,976, 4,756 and 4,964 jobs/h at 1, 4, 8 and 10 runs
   (stage 1). Ten of the study's largest runs fill the 16 GB; with ten, the
   GPU was power-capped at 80 W for 81 to 84% of the ensemble's time.
4. **Not limiting**: launches (the GPU idles between kernels for 1 to 2% of
   its span, a median gap of 1.2 µs: launches queue ahead of it); host
   synchronisation (once per sweep, waiting for its work); state copies (once
   per run, as the spectra stay on the GPU: 0.9 s at s04); the other kernels
   (under 1% of the GPU's time).
5. **A run's start and end on the host.** In s04's three-iteration run the
   GPU was busy for 41% of the host's CUDA span, 6.8 of 16.6 s; the rest,
   about 10 s, is input, setup and output on the host. In the ensemble's runs:
   12 to 26% of the CUDA span.

### Nsight Systems

One run at a time, and four s2 ensemble jobs under one MPS server:

| Run | Iterations | GPU busy, of its span | GPU busy, of the host's CUDA span | Launches per iteration | GPU idle between kernels | Copies |
|---|---|---|---|---|---|---|
| ensemble s2, outer (23,754 nodes) | 10 | 98.4% | 84.5% | 1,307 | 0.08 s, median gap 1.2 µs | 244 MB up, 127 MB down |
| ensemble s2, inner (104,760 nodes) | 11 | 99.0% | 79.8% | 2,811 | 0.13 s | 1,061 MB up, 550 MB down |
| wind s2, outer | 10 | 98.9% | 88.5% | 1,307 | 0.08 s | 244 MB up, 127 MB down |
| wind s2, inner | 6 | 99.1% | 74.0% | 2,811 | 0.08 s | 1,060 MB up, 550 MB down |
| s04 `k3` (381,365 nodes) | 3 | 98.2% | 40.7% | 5,207 | 0.13 s | 3,738 MB up at the start, 1,922 MB down at the end |
| 4 s2 jobs under MPS (8 processes) | 58 | 90.9% | 87.1% | – | 1.8 s | – |

- `barracuda_sweep_diagonal`: 99.1 to 99.8% of the GPU's time in every run.
- Every run synchronises once per sweep (`cudaDeviceSynchronize`, four per
  iteration), waiting for that sweep's work.
- Under MPS the clients' kernels ran 50.3 s within 17.9 s: kernels of two or
  more clients overlapped for 83% of it.

### Nsight Compute

`--set full`; s04's `k3`, second iteration:

| Kernel | Grid × block | Registers | Occupancy, theoretical / achieved | Limited by | Duration | SM / memory throughput | L1 / L2 hit rate | DRAM throughput | Local memory |
|---|---|---|---|---|---|---|---|---|---|
| `barracuda_sweep_diagonal`, a long diagonal (444 points) | 444 × 32 | 255 | 16.7% / 11.5% | registers, 8 warps per SM | 580 µs | 9.7% / 26.5% | 76% / 96% | 9.1% | 41.5 MB loaded, 9.0 MB stored; 3.5% of its local instructions are spills |
| `barracuda_sweep_diagonal`, a short one (2 points) | 2 × 32 | 255 | 16.7% / 2.1% | registers | 429 µs | 0.1% / 0.2% | 93% / 63% | 0.1% | 0.07 MB loaded |
| `barracuda_swstpc_points` | 2,980 × 128 | 39 | 100% / 91.4% | registers | 12.6 ms, once per iteration | 2.2% / 27.7% | 71% / 56% | 27.7% | none |
| `wave_numbers_at_points` | 381,366 × 32 | 46 | 50% / 48.7% | blocks per SM | 1.19 ms, once per run | 84.6% / 14.0% | 82% / 99% | 11.8% | none |
| `barracuda_start_iteration_points`, `barracuda_replicate`, `barracuda_replicate_ww`, `barracuda_swstpc_dummy` | | 16–40 | | | 2–23 µs | | | | none |

Resource report: `barracuda_sweep_diagonal` has 255 registers (a thread's
maximum), an 880-byte stack frame, 80 bytes of spill stores and 64 of
reloads; the routines it calls without inlining spill 4 to 24 bytes each
(`ssurf`, `swcap`, `swind_dbyb`, `hjlim`, `swtrcf`).

### Method

The backend that `bcuda --backend cuda` runs
normally (never the diagnostic image or its serial mode), in a `BENCH=1`
window of a profiling image (Nsight Systems 2026.5, Nsight Compute 2026.4,
run as root with `SYS_ADMIN`).

1. **Builds**: `release-native`; `prof-native`, which adds only `-lineinfo`.
   Each kernel's registers, stack frame, spill stores and loads come from the
   final device link's resource report (`-Xnvlink -v`, as the link optimises
   the device code), and must agree between the builds.
2. **Nsight Systems** (`nsys profile --trace=cuda,osrt
   --cuda-memory-usage=true --stats=true`): one shape s2 ensemble job (the
   largest), one wind job, s04's `k3` run; 4 runs under MPS, the whole worker
   pool profiled as one process tree, every client on one timeline. From
   these: each run's GPU busy share and the host's work between sweeps;
   kernel launches per iteration and the gaps between them; synchronisations
   per iteration (`cudaStreamSynchronize`, `cudaDeviceSynchronize`, event
   waits) and their time; copies each way (count, bytes, time); under MPS,
   how much the clients' kernels overlap.
3. **Nsight Compute** (`ncu --set full --import-source yes`):
   - **launches**, chosen from the Nsight Systems timeline with
     `--kernel-name`, `--launch-skip` and `--launch-count 1`:
     `barracuda_sweep_diagonal` at a long and a short diagonal in s04; once
     each, the other kernels in the fast backend's trace. Expected, with
     these workloads' default stopping criteria:
     `barracuda_start_iteration_points`, `barracuda_swstpc_points`,
     `wave_numbers_at_points`, `barracuda_replicate`,
     `barracuda_replicate_wwint`; the `saccur` kernels run only under
     `NUM ACCUR`, `barracuda_set_scratch` only in the diagnostic mode. The
     backend and the physics stay as they are to suit the list;
   - **measurements**: achieved against theoretical occupancy, and its limit
     (registers, shared memory, blocks); warp stall reasons; L1, L2 and DRAM
     throughput and hit rates; local-memory traffic
     (`l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum` and `_st.sum`), spills
     and per-thread arrays alike, told apart by the link's spill counts and
     the SASS's local loads and stores (`cuobjdump -sass`, by source line with
     `-lineinfo`); instruction mix; the source view, by routine, line and
     array.
4. **The finding**: the backend's limiting resources, measured, each with its
   evidence; the parity-preserving work ranked by expected benefit, evidence
   and effort ([decisions](#decisions)).

## Protocol

### The workloads

#### The study ensemble

Hiyori nearshore study: a transfer table per site; each row a stationary
nested run (outer 250 m grid, inner 50 m grid nested in it) driven by one
JONSWAP partition on the outer boundary.

- **Site**: 2,205 rows: 15 directions (-105° to 105° off the shore normal) ×
  49 pairs of peak period (2 to 20 s) and height (0.25 to 7 m) × 3 water
  levels. Heights capped at steepness 0.05 at the next period on the axis (up
  to about 0.11 at the row's own period).
- **Study**: 8 sites, 17,640 nested runs; its runner: a pool of independent
  serial SWAN processes, one per CPU but one.

`ensemble`: 48 rows, six per site's grid shape.

| Shape | Outer meshes | Inner meshes | Nodes per job |
|---|---|---|---|
| s1 | 232 × 120 | 200 × 115 | 51,509 |
| s2 | 214 × 111 | 216 × 485 | 129,542 |
| s3 | 194 × 101 | 313 × 62 | 39,672 |
| s4 | 214 × 111 | 200 × 112 | 46,793 |
| s5 | 150 × 72 | 200 × 50 | 21,274 |
| s6 | 224 × 116 | 200 × 233 | 73,359 |
| s7 | 223 × 116 | 200 × 191 | 64,800 |
| s8 | 283 × 146 | 200 × 317 | 105,666 |

- **Rows**: six per shape, drawn uniformly at random (seed 132) from the
  table `bench.py` builds from the study's axes: stratified by site.
- **Inputs**: as [`tests/corpus/generate.py`](../tests/corpus/generate.py)
  writes `outer` and `inner`, per shape:
  - the study's commands: 36 directions, 35 frequencies
    (`CIRCLE 36 0.035 1.0 34`), `GEN3 WESTH`, `OFF QUAD`, `BREAKING`,
    `FRICTION JONSWAP`, `TRIAD`; table and spectrum output at five inner-grid
    points; the nest file the inner run reads;
  - every boundary segment: the row's JONSWAP spectrum, cos^2s spreading,
    s = 15 up to 8 s, 10 from 10 s (about the study's 20° and 24°);
  - levels -1.3, -0.1, 1.2 m;
  - `STOPC` defaults: Hs changes below 0.005 m or 1%, curvature below 0.005,
    in 99.5% of wet points; at most 50 iterations.
- **Depths** in metres (the generator's stretch with the grid, putting a
  study-size grid's output points on land): equilibrium beach 0.08 y^(2/3)
  (y metres offshore) to 2 km, then a shelf deepening 0.7 m per km; 1.5 m
  above datum at the shore; the generator's alongshore undulation and shoal.
  Every output point ≥ 0.5 m deep at the lowest level, every grid (tested).
  Wet fraction per run (manifest): 98% to 100% of nodes, study size.
- **Jobs**: outer run, then inner run, each in its own directory; the inner
  reads the outer's `inner.nst` through a link, as in the study. Manifest
  order, largest first, for every configuration.
- **Limits**: analytic bathymetry, not the sites' BlueTopo: iteration counts
  and wet fractions differ (study 2 to 10 iterations per run; here 2 to 13,
  [untimed GPU pass](#the-untimed-gpu-pass-3-december)). No study code
  copied: only the table's axes and the settings above.

| Workload | Jobs | Use |
|---|---|---|
| `wind` | 40 rows (seed 133, five per shape); uniform wind 5, 10, 15 or 20 m/s from the waves' direction, every speed per shape | Growth and SWAN's default quadruplets (DIA): the forecast runs' physics. Reported apart; extension only |
| `tune` | The ensemble's 48 jobs, runs stopped after two iterations: a third of the cost or less | Stage 1 screening. Startup weighs more: a family whose two best are within stage 1's noise is measured again on `ensemble` before stage 2 |

#### The single large simulation

- **Grid**: shape s4's outer grid refined s times each way, same domain
  (mesh 250/s m); row 2.5 m, 10 s, from the shore normal, -0.1 m.
- **Same bathymetry at every scale**: bottom-grid mesh written to four
  decimals (31.2500 m at s08); east boundary four coarse meshes from shore.
- **Paired runs**, in turn, stopped by `NUM STOPC npnts=101. STAT mxitst=k`
  (no fraction of points reaches 101%): `k0` before its first iteration,
  `kN` after N; difference: N iterations' cost. `s02-conv`: s02 to SWAN's
  default criteria.

| Job | Grid meshes | Nodes | N | AC2 | GPU memory, projected | Host memory, projected | Serial kN run, projected |
|---|---|---|---|---|---|---|---|
| s01 | 214 × 111 | 24,080 | 3 | 0.11 GiB | 0.5 GiB | 0.1 GiB | 18 s |
| s02 | 428 × 222 | 95,667 | 3 | 0.45 GiB | 0.9 GiB | 0.5 GiB | 72 s |
| s02-conv | 428 × 222 | 95,667 | to convergence: 9 in the GPU pass | 0.45 GiB | 0.9 GiB | 0.5 GiB | 3.6 min |
| s04 | 856 × 444 | 381,365 | 3 | 1.79 GiB | 2.5 GiB | 1.9 GiB | 4.8 min |
| s08 | 1712 × 888 | 1,522,857 | 2 | 7.15 GiB | 8.6 GiB | 7.5 GiB | 12.7 min |
| s10 | 2140 × 1110 | 2,378,651 | 1 | 11.17 GiB | 13.1 GiB | 11.7 GiB | 9.9 min |

- **AC2**: 36 directions × 35 frequencies × 4 bytes = 5,040 bytes per node.
- **GPU memory, projected** from the CUDA backend's allocations: about 5.5 kB
  per node (AC2, computational data), 0.55 MB per point of the longest
  diagonal (warps' work arrays), 0.35 GB CUDA context: the RTX 5000's 16 GB
  runs out near 2.9 million nodes, s = 11.
  - Measured peaks at s01 to s10 replace the per-node figure (derived); the
    largest grid that fits stays projected (no measured size reaches it),
    reported apart from the largest size measured to run.
  - A GPU allocation failure (run's output) is told from the container's
    memory limit (OOM kills).
  - Measured: about 2.5× too small ([GPU memory](#gpu-memory)).
- **Concurrent GPU runs**, same projection: 20 ensemble runs under MPS at
  their largest steps need about 16 GB; a candidate that runs out fails its
  jobs, reported so.
- **Host memory, projected**: about 5.3 kB per node, SWAN and BarraCUDA; the
  host's 31 GB and a window's 20 GB hold every size, every CPU
  configuration. Measured: s10 cannot start in a window.
- **Serial time, projected**: 0.25 ms per node and iteration: the serial
  reference on the 214 × 111 calm case, 2 December (30.1 s for 5 iterations,
  startup included).

**Small inputs** (`bench.py inputs --size tiny`): every workload on grids
about a tenth as large each way (s01, s02 for the large run); harness checks,
never results (their summaries say so).

### The programs

One source revision, built in the toolchain or MPI image:

| Program | Build | Notes |
|---|---|---|
| `swan` | `swan-ref`, `cpu-release` preset | The parity reference: SWAN 41.51, `switch.pl -unix`, gfortran 13.3.0, `-O2 -ffp-contract=off -fno-fast-math -finit-local-zero`, the math shim |
| `swan-omp` | `swan-ref`, `ref-omp` preset | The same, plus `-fopenmp` |
| `swan-mpi` | `tools/swan_variant.py build mpi --tree build/cpu/cpu-release`, MPI image | SWAN's `make mpi` (`switch.pl -unix -mpi`), block wavefront: each process sweeps a strip of the grid, taking the upstream strip's rows as they are done |
| `swan-mpi-jac` | `swan_variant.py build mpi-jac --tree build/cpu/cpu-release` | SWAN's `make jac` (`-jac -mpi`), block Jacobi: the strips sweep on their own and exchange edges once per iteration, after the four sweeps |
| `bcuda-cpu`, `bcuda-cuda` | `bcuda`, `release-native` preset (sm_89) | One executable, `--backend cpu` or `cuda`: the normal fast backend, never the diagnostic image or its serial mode |

MPI builds: every source compiled with the reference's own command (from
`compile_commands.json`) plus Open MPI's compile options
(`mpifort --showme:compile`); libraries linked after the objects
(`--showme:link`). Same gfortran-13, flags and math shim. Differences,
disclosed:

- `-mpi` (and `-jac`) select SWAN's MPI source lines;
- SWAN's clock pinned, as in every `swan_variant` build: only `PRINT`'s start
  time changes;
- Open MPI 4.1.6 (Ubuntu 24.04's 4.1.6-7ubuntu2), shared memory only
  (`--mca pml ob1 --mca btl self,vader`), no single-copy mechanism (the
  container does not allow it), backing files in `/tmp`;
- processes pinned by `taskset`, not Open MPI
  ([configurations](#configurations)).

MPI image ([`tools/bench/Dockerfile.mpi`](../tools/bench/Dockerfile.mpi)): the
toolchain image plus Open MPI; checks that the pinned gcc-13, gfortran-13 and
libgfortran5 are unchanged.

#### Not available

Reported, not measured or left out; properties of SWAN's or BarraCUDA's builds
as they stand, not of this comparison:

- **Hybrid MPI × OpenMP: does not build (upstream).** SWAN documents MPI or
  OpenMP, not both (implementation manual, "Run instructions":
  `swanrun -input file [-omp n | -mpi n]`); no Makefile target for both; with
  OpenMP, gfortran rejects the MPI source's branches out of an OpenMP
  structured block at `swancom1.f` lines 4787, 4886 and 9927 (the
  `IF (STPNOW()) RETURN` in the `OMP MASTER` regions of SWACC and SWSTPC).
  `swan_variant.py build mpi-openmp` shows it.
- **In-process batching in BarraCUDA: absent.** No BarraCUDA process runs
  several independent runs; runs share the GPU through MPS.
- **SWAN's OpenMP build on MDIA inputs (`QUAD 4`): aborts (upstream bug).**
  FAC4WW deallocates and reallocates the shared AF11 inside SWCOMP's parallel
  region when MDIA calls it per quadruplet (`swancom4.ftn` lines 232 and 431,
  from `swancom1.ftn` line 7678). Listed as "aborts
  (upstream bug)" for any MDIA input. Not these workloads: the ensemble turns
  quadruplets off; the wind runs use DIA, whose factors FAC4WW computes once,
  before the parallel region (`swancom1.ftn` line 959); no other routine their
  physics calls in the region allocates a shared array; OpenMP SWAN
  reproduces the serial reference exactly on the synthetic cases, 2 and 4
  threads ([small cases](#the-builds-on-small-cases-3-december)).
- **SWAN's MPI builds, 1-D runs, more than one process: refused (upstream).**
  Every process stops with "Terminating error: 1D mode is not supported in
  parallel run" and `MPI_ABORT`, error code 4. No workload here is 1-D.

### The host

| | |
|---|---|
| Machine | Dell Precision 5680 laptop, on AC power through USB-C |
| CPU | Intel Core i9-13900H, 20 threads: 6 performance (P) cores, two threads each (CPUs 0-11, up to 5.2-5.4 GHz); 8 efficient (E) cores (CPUs 12-19, up to 4.1 GHz); 24 MB L3; package limit 56 W sustained, 118 W short-term |
| Memory | 31 GiB; 2 GiB swap |
| GPU | NVIDIA RTX 5000 Ada Generation Laptop GPU: 16 GB, compute capability 8.9, 76 SMs, 64 MB L2, PCIe 4.0 x16; enforced power limit 80 W, the driver's default (95 W at most) |
| Driver | 595.112.07 (CUDA 13.2), every window. Runs the CUDA 13.5 toolkit's cubins by minor-version compatibility |
| Interconnect | None: one host |
| Software | Ubuntu 22.04.5, kernel 6.8. Toolchain image: Ubuntu 24.04, GCC 13.3.0, CUDA 13.5 from NVIDIA's wheels. MPI image: plus Open MPI 4.1.6 |
| CPU frequency | `intel_pstate`, governor `powersave`, turbo on |
| Power profile | `performance`, every window; power-profiles-daemon sets it here through the energy preference alone (`performance` on every CPU; `balanced` would set `balance_performance`, `power-saver` `power`); no platform profile |

`machine-<run>.json`, recorded by `bench.py run` with each run:

- CPU: model, topology, frequency governor, energy preference, turbo, SMT;
  the harness's own CPU affinity;
- container: memory limit, CPU quota, CPU set;
- power: AC, each battery's status and charge, the power profile, every
  CPU's energy preference. The profile's name comes from the operator
  (`BARRACUDA_POWER_PROFILE`, from `powerprofilesctl get`;
  [commands](#commands)): a container cannot ask the host's daemon;
- kernel, OS; the GPU's name, driver, VBIOS, memory, PCIe link, power limits,
  maximum clocks, persistence and compute modes;
- the compilers' and `mpirun`'s versions; each program's path and SHA-256,
  and the math shim's; each build tree's compilers, flags and BarraCUDA
  options;
- the `OMP_`, `OMPI_`, `CUDA_` and `BARRACUDA_` environment.

The operator adds the images' IDs (`docker image inspect --format
'{{.Id}}'`).

CPU and GPU share one power supply and cooling system; the GPU is often capped
by power and heat ([what this host cannot show](#what-this-host-cannot-show)).
So:

- the GPU runs at the driver's default power limit, 80 W. `nvidia-smi` cannot
  set it here (`power.limit` reads `[N/A]`): each GPU sample records the
  enforced limit and its default; the summary flags a measurement whose
  enforced limit left the default (Dynamic Boost can raise it). A 95 W limit
  is not measured;
- the host's state is recorded during every measurement
  ([what is measured](#what-is-measured)); the host cools to the same
  temperatures before each ([procedure](#procedure));
- CPU-only, GPU-only and mixed measurements are separate configurations. A
  GPU run still uses a CPU thread for its host side.

### Configurations

A configuration: pools of workers taking jobs from one queue, as the study's
process pool does. A pool: one program; its processes (workers), each with
its OpenMP threads or MPI processes; a placement:

| Placement | CPUs, in order |
|---|---|
| `any` | Placed by the kernel |
| `physical` | 0, 2, 4, 6, 8, 10 (a thread of each P core), 12-19 (the E cores), then 1, 3, 5, 7, 9, 11 (the P cores' second threads) |
| `p-first` | 0-11, then 12-19 |
| `e-first` | 12-19, then the P cores' first threads, then their second |

- **Pinning**: each pinned worker takes the next CPUs in its order, through
  `taskset`; a configuration's pinned pools share the first one's order.
- **OpenMP**: a worker's threads bind inside its CPUs (`OMP_PROC_BIND` close
  or spread, `OMP_PLACES=threads`).
- **MPI**: each process pins itself, by rank, to a core's threads or one
  hardware thread (`taskset` under `mpirun --bind-to none`): within a
  `--cpu-set`, Open MPI 4.1.6 left every process on the whole set, and it
  cannot bind memory in the container. Binding to cores is refused where two
  of a run's CPUs share a core.
- **GPU**: `bcuda --backend cuda`, under the MPS control daemon (started
  afresh for each measurement) or time-sliced.
- **`bench.py affinity PLAN`**: every worker of every configuration at once,
  on the tiny inputs, a probe in place of the program (SWAN's OpenMP build
  itself, with `OMP_DISPLAY_AFFINITY`). Fails if a probe fails or any
  process, MPI process or thread does not report; if any may run outside its
  worker's CPUs; or if two MPI processes share CPUs.

#### Stage 1: screening

Every candidate once, on `tune`, in two windows, each with `swan` at one end
and `swan-end` at the other: the same configuration, a second baseline outside
every family. Each candidate is disclosed with its result.

| Family | Candidates (`tune.json`) |
|---|---|
| Serial SWAN processes (`serial`) | 19 unpinned (the study's way, `swan-19`: the same as the primary baseline, `swan`, which is in no family, since it runs in both windows); 20 and 16 unpinned; 14, one per core; 20, one per hardware thread; 12 on both threads of the P cores; 6, one per P core |
| SWAN with OpenMP (`omp`), processes × threads, bound close | 10 × 2 (`physical`); 10 × 2 each on one core's threads or two E cores (`p-first`); 7 × 2, one thread per core; 6 × 2 and 3 × 4 on the P cores only; 5 × 4; 2 × 10; 1 × 20 unpinned |
| SWAN with MPI (`mpi`), runs × processes | 7 × 2 and 3 × 4, one process per core; 10 × 2 and 5 × 4, one per hardware thread |
| BarraCUDA's CPU backend (`bcuda-cpu`) | 19 unpinned; 14, one per core; 20, one per hardware thread |
| BarraCUDA on the GPU (`gpu`) | 1 run at a time; 4, 8 and 10 under MPS; 8 time-sliced. Not run: 12, 16 and 20 under MPS ([GPU memory](#gpu-memory)) |
| GPU and CPU together (`hybrid`), MPS | 10 GPU runs with 8 CPU-backend runs, or 8 serial SWAN runs, on the E cores; 8 GPU runs with 12 CPU-backend runs on the E cores and four P cores; 10 with 10 CPU-backend runs unpinned. Not run: the same with 16 or 12 GPU runs ([GPU memory](#gpu-memory)) |

| Family | Candidates for the large run (`large-tune.json`, s04) |
|---|---|
| SWAN with OpenMP (`omp`) | 4, 6, 8, 12, 14 and 20 threads, each bound close and spread, unpinned; 6 threads, one per P core; 12 on both threads of the P cores |
| SWAN with MPI (`mpi`) | 2, 4, 6, 8, 12 and 14 processes, one per core; 20, one per hardware thread; 12 on both threads of the P cores |
| Block Jacobi (`mpi-jac`) | 14, one per core; 20, one per hardware thread |

- Nothing to tune for the serial reference, the CPU backend or a single GPU
  run: one process for one run.
- Block Jacobi: stage 1 only; its two candidates give its speed against the
  block wavefront at s04, with its differences and iteration counts.

#### Stages 1b and 2: the best of each family

- **`best_of`**: a later plan's entry; takes a family's best configuration
  from earlier stages' records (`--select-from`), its pools whole, under the
  entry's name; records which one, its score and its source records.
- **Score**: mean completed jobs per hour (ensemble) or mean time of the run
  with iterations (large run), over valid measurements of the same input size
  and unit, each configuration as it ran. Within 1% of a better score, fewer
  CPUs ranks first.
- **Precedence**: `--select-from` takes records in order of precedence; a
  family is ranked within the first records that measured it, never across
  stages: the screening proxy's scores never compete with the ensemble's.
- **Noise** (stage 1): the larger of 3% and the largest spread, within a
  window, of the baseline's configuration (`swan`, `swan-end`; in window A
  also `swan-19`): (max − min) / mean jobs per hour. Within a window, as each
  family runs in one window: differences between windows
  ([variability](#what-is-measured)) would send nearly every family to stage
  1b. The summary prints each window's spread, the noise, and each family's
  best two and whether the second is within it.

| Stage | Plan | Measures |
|---|---|---|
| 1b | `finalists.json` | Only families whose second is within the noise of their first: first and second, with `swan`, once on `ensemble` |
| 2 | `ensemble.json` | The study's way and each family's best, twice; from stage 1b's records first, then stage 1's |
| 2, large run | `large.json` | The best OpenMP and MPI runs of `large-tune.json`, the serial reference, the CPU backend (s01, s02, s02-conv, s04) and the GPU, three times each; the serial reference once at s08 and s10 |

Extensions, only when asked for, where the results leave a question open:

| Extension | Plan |
|---|---|
| The wind runs: the ensemble's best but MPI, twice each, on `wind` | `wind.json` |
| A third round of stage 2, narrowing its intervals | `ensemble.json --reps 1` after the two |
| Block Jacobi's stage 2 | A `best_of: mpi-jac` entry in `large.json` |

The stage 1 and 1b tables are published with the results
([detail](#detail-stages-1-and-1b)).

### Numerical checks

- **Reference**: each job's first complete run by the serial reference
  (`swan`; `swan-big` in `large.json`), kept under the job's fingerprint (a
  digest of its manifest entry, input files and the reference program).
  Later windows find it, even measuring only some jobs; never one from other
  inputs or another build. No other configuration runs a job before its
  reference exists.
- **Comparison**, after each measurement, outside the clock: each completed
  job against its reference run, step by step: every file the step leaves
  (its inputs as left included), standard output and error, byte for byte,
  after the one normalisation every comparison of the port uses: the time in
  `PRINT`'s "Execution started at" line, and the same text on standard
  output, masked. Nothing else.
- **MPI runs**: the first process's `PRINT-001` and `Errfile-001` stand for
  `PRINT` and `Errfile`; the other processes' are listed, not compared.

| Verdict | Equal |
|---|---|
| *Strict* | Every file and both streams |
| *Outputs* | The step's products: the files its `TABLE`, `SPEC`, `NESTOUT` and `BLOCK` commands name |
| *Numbers* | The products' numbers: spectra decoded with each location's `FACTOR`; tables column by column, SWAN's exception values apart |
| *Iterations* | The iteration counts |

- **Differences**, for each differing file: its kind (output, log,
  configuration, stream, input or other); for spectra, header (locations,
  frequencies, directions), densities differing, largest absolute and
  relative difference, mismatched `ZERO`, `NODATA` or truncated locations;
  for tables, rows of different widths, each quantity's count and largest
  difference; otherwise, the first differing line and the numbers that
  differ. The first differing run per configuration and job is kept.
- **Completed job**: every step exits with status 0, writes `norm_end`,
  prints none of the study's failure markers ("Severe error", "** Error",
  "No start of computation") in any process's `PRINT`, writes every product
  it asks for, non-empty, and runs the iterations it should (at least one
  when run to convergence). A failed job is a failure, never completed, never
  a reference; its files are kept. A run to convergence records the share of
  wet points meeting the criteria at its last iteration: converged, or
  stopped by the iteration limit.

| Configurations | Requirement |
|---|---|
| Parity: every pool runs the serial reference or BarraCUDA | Every job the reference completed: complete, strict, equal iterations, every repetition. A failure or a difference stops the benchmark: a port bug, found from its first diverging iteration, sweep, point and bin |
| SWAN's OpenMP build | Parity-equivalent on these inputs if every run is strict with equal iterations; otherwise a non-parity-equivalent comparison, with its differences |
| SWAN's MPI builds | Always non-parity-equivalent comparisons, with their four verdicts, numerical differences and iteration counts. Domain decomposition can change SWAN's update order; a grid with at least as many rows as columns sweeps its strips in swapped loop order (the inner grids of shapes s2, s6 and s8); reductions run process by process |
| Block Jacobi | Changes the iteration by design: results and iteration counts differ; the report gives both |

Every configuration: the same stopping criteria, SWAN's defaults or a fixed
number of iterations. Nothing relaxed to make them agree.

#### The builds on small cases (3 December)

Synthetic cases `transect`, `transect-breaking-constant`, `outer`,
`outer-wind`, `inner`; each build's run against the reference's, SWAN's clock
pinned in both, compared as above:

| Build | Strict | Products' numbers | Iterations | Notes |
|---|---|---|---|---|
| OpenMP, 2 and 4 threads | 5 of 5 | equal | equal | |
| MPI, 1 process | 5 of 5 | equal | equal | |
| MPI, 2 processes | 0 of 5 | equal on the three 2-D cases | equal on the three 2-D cases | SWAN refuses the 1-D cases in a parallel run. Table rows and spectral headers lose their trailing blanks; `PRINT-001` is the first process's own log; `swaninit` gains a "speed of processor" line per process |
| MPI, 4 processes | 0 of 5 | equal on the 2-D cases, but for `outer`'s nest file: 376 densities differ, by at most 2.7e-7 relative | equal on the three 2-D cases | As with 2 processes |
| Block Jacobi, 2 and 4 processes | 0 of 5 | differ: Hs by up to 0.046 m, TM01 0.074 s, direction 0.7°, spreading 1.05°, and one peak period by 0.9 s | `outer` 8 to 7 and 9, `outer-wind` 12 to 12 and 14, `inner` 10 to 10 and 12 | SWAN refuses the 1-D cases |

### What is measured

| Quantity | Label | Definition |
|---|---|---|
| End-to-end time | measured | A job's first step's start to its last step's exit: startup, reading inputs, the GPU's context and transfers, writing outputs. Inputs copied fresh before the clock starts; between steps, only the exit status is checked; every other check after the clock stops |
| Makespan | measured | A measurement's start to its last job's end |
| Throughput | measured | Completed jobs per hour over the makespan |
| Tail-free rate | derived | Each pool's workers over the mean time of its completed jobs: the rate if no worker ever waited. Leans high: a batch's last jobs run with fewer beside them |
| A study's time | projected | Valid study-size ensemble measurements only; two scenarios, not bounds: the study's 17,640 jobs at the tail-free rate; at the measured rate, all the valid measurements' jobs over all their makespans (the batch repeated) |
| `kN` and `k0` runs | measured | Each run's end-to-end time |
| Incremental time per iteration | derived | (kN − k0)/N, from each job's paired runs. `k0` also skips work an iteration's first sweep sets up: not a compute-only time. The GPU's kernel time: Nsight Systems, labelled apart |
| × swan | derived | Ensemble tables: each window's mean jobs per hour over `swan`'s in that window, then the mean of those ratios over the windows, with its interval |

- **Valid measurements**, the only ones results use: every job completed;
  BarraCUDA and the reference agreed; no process left over or killed for
  memory; every GPU process under MPS attached to its daemon (matched by
  process ID); at study size, also: in a window, on AC power, started cool,
  the whole workload (no subset by `--jobs` or a configuration's own job
  patterns).
- **Variability**: stage 2 measures each ensemble configuration twice, each
  large-run configuration three times: mean, standard deviation, coefficient
  of variation (CV), the mean's 95% confidence interval (Student's t, n − 1
  degrees of freedom). Two measurements: about 9 standard deviations each side
  of the mean; three: about 2.5; one: no interval.
- **Windows differ**: on 4 December, benchmark windows
  on this host measured the same code 6 to 30% apart. Hence configurations
  set against each other (a comparison, a choice) share a window, in
  alternating order; and × swan cancels what a window does to all its
  configurations, but not what it does to some more than others (such as heat
  on the GPU), which each window's state explains.
- **Memory**: the container's, each second, anonymous (the programs' own) and
  in all (with the file cache), the sampled maximum a lower bound of the true
  peak; each step's largest process's peak resident size (`wait4`; an MPI
  run's largest process); the GPU's, each second (`nvidia-smi`: every
  context, MPS's server included); the container's `memory.peak`, only a
  bound over the window so far (kernel 6.8 cannot reset it).
- **Iterations** of every step, from `PRINT` (an MPI run's first process's);
  for a run to convergence, whether it met the criteria or stopped at the
  iteration limit.

| Host state | Recorded |
|---|---|
| During each measurement | CPU package temperature; the P and E cores' mean clocks; the GPU's temperature, SM clock, power, enforced power limit and default; the share of the GPU's samples capped by power (NVML reasons 0x4 and 0x80), slowed by heat (0x20, 0x40) or slowed by the hardware (0x8) |
| At its start and end | AC power, each battery's state, the power profile, the CPUs' energy preference |
| Before it | The cool-down's wait and whether it was reached; the load average; any other process on the GPU. In a window, a busy GPU, or one `nvidia-smi` cannot query before a GPU configuration, stops the benchmark |
| After it | Processes left over (killed and counted); the container's OOM kills; under MPS, how many GPU runs attached to its daemon |

A sensor that cannot be read is recorded as missing, never as zero.

- **Energy: not compared.** The CPU package's cannot be read here (RAPL's
  counters are root's only). The records keep the GPU board's (derived): each
  power sample counted until the next if that came within 1.5 sampling
  intervals; given only where these cover 90% of the measurement; reported
  alone, labelled the GPU board's sampled energy, or not at all. A study's
  electricity cost uses an assumed draw ([cost](#cost)).
- **`bench.py summary`**: each configuration's tables, labelled; a row per
  configuration as it ran (a name that took other pools, or other builds, in
  another window gets its own row). Counts every attempt beside the valid
  ones; flags each failed validity condition, a busy GPU, runs stopped at the
  iteration limit, the GPU off its default power limit, and a changed power
  profile or energy preference. Under each table: each window's driver, power
  profile, energy preference, AC power and batteries at its start (its
  `machine-<run>.json`).

### Cost

`bench.py summary --prices tools/bench/prices.json`: a study's cost on this
host for each configuration, in both scenarios of a study's time (projected).

| Item | Basis | Per hour |
|---|---|---|
| The host | $6,351.35 (PCMag's review unit, 3 September 2023) over three years of full use | $0.242 |
| Electricity | 18.19 cents per kWh, the U.S. average residential price (EIA, year to date through September 2026), at an assumed draw of 76 W with the CPU busy, 156 W with the GPU busy too | $0.014 or $0.028 |

- The hardware dominates: a study's cost follows its hours; electricity moves
  a GPU configuration's cost against a CPU one's by under 6%. At half use the
  hardware costs twice as much per hour, every configuration alike.
- **Cloud prices** (AWS on-demand, 3 December 2026), for break-even rates
  only: the jobs per hour an instance must complete to cost what the cheapest
  configuration here does at its measured rate, among those whose every job
  was compared with the reference and agreed strictly. Requirements, not
  measurements of those instances.

## How to run

### Procedure

1. **Preparation**, from one source revision in the MPI image: build
   `cpu-release`, `ref-omp`, `release-native` (with `CMakeUserPresets.json`)
   and the MPI variants; write the inputs, study-size and tiny; run the tools
   tests, the tiny plans and `bench.py affinity` on every plan (on the tiny
   inputs); record the images' IDs. An untimed GPU pass over the study-size
   inputs, outside any window, checks that every job runs; its iteration
   counts fix the [window time](#window-time).
2. **Windows**: each one `BENCH=1` container of the MPI image with the GPU,
   running alone; one at a time; none longer than two hours. Every window: AC power, one driver,
   one power profile, the GPU at its default power limit. Before each, the
   operator checks `nvidia-smi`'s driver, `powerprofilesctl get` and AC power
   against the first window's, and passes the profile in
   ([commands](#commands)); a changed driver or profile stops the windows
   until consistent conditions are restored. The harness refuses a study-size plan
   outside a window.
3. **Repetitions alternate**: each round measures every configuration once,
   in the plan's order, then reversed, then shuffled; single runs go job by
   job. A plan split over windows (`--reps`, `--configs`, `--jobs`) goes on
   numbering and alternating where it stopped, counting only the valid
   measurements of each configuration as it runs now (its pools, MPS and
   programs) on the same inputs: an invalid one, or one of another build, is
   measured again.
4. **Cool-down**: before each measurement, to 65 °C (CPU package) and 60 °C
   (GPU) for three readings 5 s apart, waiting at most 180 s (120 s before
   single runs). A hotter start is flagged and, at study size, not valid. The
   first window starts with five idle minutes to check that the limits are
   reachable; if not, the plans' limits move to the idle temperatures plus
   10 °C, for every window.
5. **Failures**: a measurement with failed jobs is repeated once in a later
   window; a second failure is reported, not hidden, with the failed jobs'
   files. A parity failure stops the benchmark.

### Commands

Each window: a `BENCH=1` container of the MPI image with the GPUs, alone on
the host, capped at 20 GB with `BARRACUDA_MEM=20g` (which `tools/bench.py`
checks); the host's shell reads the power profile before the container
starts:

```bash
docker run --rm --gpus all --memory 20g --memory-swap 20g -e BARRACUDA_MEM=20g \
    -e BARRACUDA_POWER_PROFILE="$(powerprofilesctl get)" -v "$PWD:$PWD" -w "$PWD" \
    barracuda-mpi python3 tools/bench.py run ...
```

The plans, a window each:

```bash
R=build/bench/results
# Stage 1, window A: serial SWAN and OpenMP
python3 tools/bench.py run tools/bench/tune.json --configs swan swan-19 swan-20 swan-16 \
    swan-14-core swan-20-thread swan-12-p swan-6-p omp-10x2 omp-10x2-smt omp-7x2 omp-6x2-p \
    omp-3x4-p omp-5x4 omp-2x10 omp-1x20 swan-end
# Stage 1, window B: MPI, the CPU backend, the GPU and the mixed pools, in
# a results directory of its own, so that it runs in the plan's order with
# swan and swan-end at its two ends
python3 tools/bench.py run tools/bench/tune.json --results $R/study-tune-b --configs swan \
    mpi-7x2 mpi-3x4 mpi-10x2-thread mpi-5x4-thread bcuda-cpu-19 bcuda-cpu-14-core \
    bcuda-cpu-20-thread gpu-1 gpu-4-mps gpu-8-mps gpu-10-mps gpu-8-shared hybrid-10+8e \
    hybrid-10+8e-swan hybrid-8+12 hybrid-10+10 swan-end
# Stage 1's noise, and each family's two best: the larger noise of the two
python3 tools/bench.py summary $R/study-tune/records.jsonl
python3 tools/bench.py summary $R/study-tune-b/records.jsonl
# Stage 1b, only for the families within the noise (here: serial, OpenMP, GPU)
python3 tools/bench.py run tools/bench/finalists.json \
    --select-from $R/study-tune/records.jsonl $R/study-tune-b/records.jsonl \
    --configs swan serial-1 serial-2 omp-1 omp-2 gpu-1 gpu-2
# Stage 2, two rounds, each in two windows that both measure swan (a round
# in one window would run about two hours): stage 1b's records first (left
# out if it did not run), then stage 1's
S="--select-from $R/study-finalists/records.jsonl $R/study-tune/records.jsonl \
    $R/study-tune-b/records.jsonl"
python3 tools/bench.py run tools/bench/ensemble.json --reps 1 $S \
    --configs swan omp-best mpi-best gpu-best
python3 tools/bench.py run tools/bench/ensemble.json --reps 1 $S \
    --configs swan serial-best bcuda-cpu-best hybrid-best
python3 tools/bench.py run tools/bench/large-tune.json
# Stage 2 of the large run, a window for each of s08 (on the CPU only), s04
# and 's0[12]*'; s10 runs in no window
python3 tools/bench.py run tools/bench/large.json --select-from $R/study-large-tune/records.jsonl \
    --jobs s08 --configs swan-big omp-best mpi-best
python3 tools/bench.py summary $R/study-ensemble/records.jsonl --prices tools/bench/prices.json
```

- Inputs: `build/bench/inputs/<size>/<workload>`; results:
  `build/bench/results/<size>-<plan>`.
- `--dry-run` prints every command line and runs none.
- `--not-exclusive` runs a study-size plan outside a window, its measurements
  flagged, never reported as results.

### Where everything goes

- **This repository**: the protocol (this file); the harness
  (`tools/bench.py`, tested by `tools/tests/test_bench.py`); the plans and
  prices (`tools/bench/`); the MPI image and SWAN's MPI variants
  (`tools/swan_variant.py`). The commands above reproduce the benchmark.
- **Each run's results**, in `build/bench/results/<size>-<plan>/`:
  `records.jsonl` (a record per job and per measurement),
  `machine-<run>.json`, `gpu/*.csv` (the GPU's samples), `reference/`,
  `differences/`. They and `bench.py summary`'s tables are not committed.
- **The results**: [Results](#results-5-and-6-december-2026), quoting the
  summaries, every number labelled.
- **The README's charts**: `tools/perf_chart.py` (tested by
  `tools/tests/test_perf_chart.py`) draws them as SVG from
  `docs/performance/`:
  - `study.json`: the results' speed-ups on this host, drawn as `study.svg`;
  - `community/*.json`: a `tools/community_bench.py` report per machine
    (schema 1), drawn as `by-gpu.svg` (each machine's serial and OpenMP SWAN
    and BarraCUDA GPU under its name in each panel) and written as the
    README's table between its `performance:by-gpu` markers.

  After changing either, run `python3 tools/perf_chart.py` from the
  repository root and commit what it writes; a test fails if the committed
  charts or README differ from what it writes.
- **A submitted result**: an issue from the `Benchmark result` form, one
  machine's report under its Results JSON heading.
  `tools/benchmark_intake.py` (tested by
  `tools/tests/test_benchmark_intake.py`) makes it a row, as
  [`DEVELOPING.md`](DEVELOPING.md#the-benchmark-intake) says:
  1. writes the report, as `results.json` holds it, to
     `docs/performance/community/<date>-<gpu>-issue-<number>.json`: the
     report's `date`; its GPU's name in lower case with hyphens, without
     "NVIDIA", "Generation" and "GPU"; the issue's number. For example,
     `2026-12-07-geforce-rtx-4090-issue-240.json`;
  2. runs `tools/perf_chart.py`, which checks each report as
     `tools/community_bench.py` checked its own (`perf_chart.check`), then
     redraws the charts and the README's table;
  3. adds the result to the one pull request of submitted results, which
     closes the issue. If BarraCUDA wrote different files from the reference
     (the report's `parity.identical` is false), that's a bug in BarraCUDA:
     its row says so, and the pull request only names the issue, which stays
     open until the bug is fixed.

  Before merging that pull request, read each report's `notes` and
  `problems`.

### Window time

#### The projection

From the rates measured on 2 December:

| Rate | Value |
|---|---|
| The serial reference | 0.25 ms per node and iteration, startup included |
| 20 processes at once | Each 1.98× slower |
| OpenMP on 20 threads | 2.98× faster than serial |
| One GPU run | 9.4× faster than serial |
| 16 GPU runs under MPS | 6.7× the rate of the 20 processes |

The other candidates' rates are interpolated; each measurement's jobs, with
the [untimed pass](#the-untimed-gpu-pass-3-december)'s iteration counts, are
scheduled over its workers largest first, as the harness runs them; a `k0`
run counts as a fifth of an iteration; each measurement waits a minute to
cool (half that before GPU runs and single runs under two minutes); stage 2
assumes each family's likely best. A budget for planning windows, not a
forecast of the results.

| Window | Part | Plan | Measurements | Projected |
|---|---|---|---|---|
| 1 | Stage 1: serial and OpenMP | `tune.json --configs ...` | 17 | 87 min |
| 2 | Stage 1: MPI, CPU backend, GPU, mixed | `tune.json --configs ...` | 19 | 55 min |
| 3 | Stage 1b, if a family is within the noise | `finalists.json --configs ...` | `swan`, and 2 per family | 13 min, and 25 per CPU family or 5 to 10 per GPU or mixed one |
| 4, 5 | Stage 2, a round in each | `ensemble.json --reps 1` | 7 in each | 70 min each |
| 6 | Large run, stage 1 | `large-tune.json` | 25 | 64 min |
| 7 | Large run, stage 2: s08, on the CPU only | `large.json --jobs s08 --configs ...` | 7 | 50 min |
| 8 | Large run, stage 2: s04 | `large.json --jobs s04` | 15 | 53 min |
| 9 | Large run, stage 2: s02, s02-conv, s01 | `large.json --jobs 's0[12]*'` | 45 | 69 min |
| 10 | GPU profile | [method](#method) | | 60 min |

- About 10 hours of benchmark windows (9.6 without stage 1b, 10.2 with one
  family) and an hour of profiling. No window projected over 90 minutes, so
  none runs over two hours if the projection is 30% short.
- If five or more families are within the noise, stage 1b takes two windows,
  split by `--configs`.

Optional extensions:

| Part | Plan | Measurements | Projected |
|---|---|---|---|
| Wind runs, a round in each of two windows | `wind.json --reps 1` | 6 in each | 100 min each |
| Stage 2, a third round | `ensemble.json --reps 1` | 7 | 70 min |
| Block Jacobi's stage 2 | `large.json` with a `best_of: mpi-jac` entry | 18 | 48 min |

The wind runs take twice the ensemble's iterations per node; seven of their
outer runs stop at the limit.

#### The untimed GPU pass (3 December)

Every study-size job once on the GPU (`bcuda --backend cuda`, the
`release-native` build of `main` at cb253af8), one at a time, outside any
window, untimed: a check of the inputs, not of the speed. BarraCUDA's
iteration counts are the serial reference's, as the parity contract requires
and every measurement checks.

| Workload | Jobs | Refused | Failed | Iterations per run | Node-weighted, per run | At the limit of 50 |
|---|---|---|---|---|---|---|
| `ensemble` | 48, 96 runs | 0 | 0 | 2 to 13; mean 7.35 outer, 7.00 inner | 6.74 | 0 |
| `wind` | 40, 80 runs | 0 | 0 | outer 6 to 50, median 14.5; inner 4 to 20, median 9 | 13.98 | 7 outer runs |
| `large` | s01, s02, s04 (`k0` and `k3`), s02-conv | 0 | 0 | 0 and 3; s02-conv 9 | | 0 |

- Every input runs on the GPU, so every configuration can run the ensemble.
- s08 and s10 need more host memory than a container outside a window has
  (7 GB): they first run in their stage-2 window.
