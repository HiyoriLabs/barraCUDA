<p align="center">
  <img src="docs/brand/barracuda-banner-readme.png" width="768" alt="Pixel-art barracuda surfing a breaking wave at sunset with a swan riding on its back, above the BarraCUDA wordmark">
</p>

<h3 align="center">SWAN on the GPU. Same answers, to the last bit.</h3>

<p align="center">
  <img src="https://img.shields.io/badge/status-beta-f77f00?style=for-the-badge" alt="Status: beta">
  <img src="https://img.shields.io/badge/parity-bit--for--bit-00b4d8?style=for-the-badge" alt="Parity: bit-for-bit">
  <img src="https://img.shields.io/badge/SWAN-41.51-3a0ca3?style=for-the-badge" alt="SWAN 41.51">
  <img src="https://img.shields.io/badge/coverage_floor-95%25-2a9d8f?style=for-the-badge" alt="Coverage floor: 95%">
  <img src="https://img.shields.io/badge/license-GPL--3.0--or--later-e63946?style=for-the-badge" alt="Licence: GPL-3.0-or-later">
</p>

<p align="center">
  <a href="#performance">Performance</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#parity">Parity</a> ·
  <a href="#status">Status</a> ·
  <a href="#building-from-source">Build</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

BarraCUDA is a C++/CUDA port of [SWAN](https://swanmodel.sourceforge.io/)
41.51, the third-generation spectral wave model from Delft University of
Technology.

**Author:** Chris Guagliano, [Hiyori Labs](https://hiyorilabs.com)

Unofficial port, not affiliated with or endorsed by TU Delft.

- Reads SWAN command files (`.swn`); writes SWAN output files.
- Output is byte-identical to a reference SWAN 41.51 build, iteration counts
  included.
- Runs on an NVIDIA GPU or on the CPU, with the same output.

## Why

- **Throughput.** Transfer tables, ensembles and hindcasts need thousands of
  runs. One nearshore study needed 10,000+ nested SWAN runs: about 150
  CPU-hours on a laptop.
- **Exactness.** GPU wave models usually trade exactness for speed. Here a
  differing output byte is a bug.
- **No migration.** Same `.swn` files, bathymetry and scripts; swap the
  executable.

## Performance

> [!TIP]
> One laptop: RTX 5000 Ada Laptop GPU, Core i9-13900H.
> - **11.9×** the throughput of SWAN on the study's 48 parallel simulations
>   (SWAN: 19 in parallel on the CPU).
> - **19.6×** serial SWAN on one large simulation (381,365 nodes, end to
>   end); **2.6×** SWAN's fastest MPI run.
> - Byte-identical output.

![BarraCUDA against Fortran SWAN on one laptop: the study's simulations 11.9 times as fast, and one large simulation 19.6 times as fast as serial SWAN](docs/performance/study.svg)

- Conditions: exclusive windows, AC power, performance profile, 5–6 December
  2026.
- Baselines: the parity reference build; the same source with OpenMP and MPI.
- Method, variability and cost:
  [`docs/benchmarks.md`](docs/benchmarks.md#results-5-and-6-december-2026).

### By GPU

- Cases: `calm` (no wind) and `wind` (8 m/s); 214 × 111 grid, 36 directions,
  35 frequencies; 5 iterations.
- 1× = one serial Fortran SWAN run on the reference laptop's Intel Core
  i9-13900H thread, so every machine shares one scale. Higher is better.
- A small grid leaves the GPU mostly idle, so these gains are below the large
  simulation's.

<!-- performance:by-gpu:start -->
![Fortran SWAN and BarraCUDA's GPU on each machine, against one serial SWAN run on the reference laptop's CPU](docs/performance/by-gpu.svg)

| GPU | CPU | Platform | One sim: SWAN OpenMP | One sim: GPU | Many sims: SWAN | Many sims: GPU | Parity | Date |
|---|---|---|---|---|---|---|---|---|
| GeForce RTX 3080 Ti (12 GB) | AMD Ryzen 9 9900X (24 threads) | Windows | 12.3× | 7.0× | 24.7× | 7.9× (time-sliced) | identical | 2026-12-06 |
| RTX 5000 Ada Generation Laptop (16 GB) | Intel Core i9-13900H (20 threads) | Linux | 3.3× | 6.7× | 6.9× | 35.4× (MPS) | identical | 2026-12-06 |
<!-- performance:by-gpu:end -->

### Benchmark your GPU

Requirements:

- NVIDIA GPU, compute capability 7.5+ (Turing or newer); driver R580+.
- Linux x86-64: Docker and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- Windows 10 21H2+ or 11:
  [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/)
  with WSL 2.
- 8 GB RAM; 10 GB free disk.

Linux:

```console
$ git clone https://github.com/HiyoriLabs/barraCUDA.git
$ cd barraCUDA
$ tools/community_bench.sh
```

Windows (PowerShell):

```powershell
git clone https://github.com/HiyoriLabs/barraCUDA.git
cd barraCUDA
powershell -ExecutionPolicy Bypass -File tools\community_bench.ps1
```

- Builds reference SWAN and BarraCUDA, measures both, checks parity.
- First run ~15 min (9 build, 5 measure); later runs reuse builds.
- For comparable numbers: close other programs; laptops on AC, performance mode.
- Reports parity and GPU speedup per case over serial, OpenMP and parallel SWAN (<1.0× = slower). Failures and parity mismatches exit nonzero.
- Output: `benchmark-results/<UTC time>/` (`summary.md`, `results.json`, `setup.log`, `build.log`).
- Submit: open the printed `submit.html`, click **Open pre-filled GitHub issue**, check fields, submit. Or use `gh` from the terminal. A comment links the PR that adds your row.
- Results hold GPU, CPU, memory, OS and power state only: no host name, user name or path. Nothing is sent unless you submit.
- Windows: WSL 2 has no MPS, so parallel simulations time-slice the GPU.
- A parity mismatch is a bug: submit it too.

## Quick start

```console
$ bcuda -input harbour                 # like swanrun: reads harbour.swn, writes harbour.prt
$ bcuda                                # like swan.exe: reads INPUT, writes PRINT
$ bcuda --backend cpu -input harbour   # no GPU: same output, slower
```

| SWAN | BarraCUDA |
|---|---|
| `swan.exe` | `bcuda` |
| `swanrun -input harbour` | `bcuda -input harbour` |
| `swanrun -input harbour -omp 8` | `bcuda -input harbour` |

| Option | Effect |
|---|---|
| `--backend cuda` | Default. GPU. Refuses, by name, what it doesn't run; never falls back silently. |
| `--backend cuda-serial` | GPU, one point at a time in SWAN's order. Runs trace output and TEST level 10 output, which `cuda` refuses. Slower than `cpu`. |
| `--backend cpu` | CPU, in SWAN's order. |
| `--device <id>` | GPU index, from 0. |
| `--version`, `--help` | |

For scripts that call `swan.exe` by path:

```sh
#!/bin/sh
exec bcuda "$@"
```

`bcuda -input` follows swanrun: copies `harbour.swn` to `INPUT`, runs,
renames `PRINT`, `Errfile` and `ERRPTS` to `harbour.prt`, `.erf` and `.erp`,
prints `norm_end`, removes `INPUT`, and exits with that last step's status.
Differences from swanrun:

- arguments are literal: no word splitting, globbing or `echo` escapes;
- no `machinefile` and no `swan.exe` link (no MPI);
- `type swan.exe` prints `bcuda is <path>`;
- the usage line lists `bcuda`'s options; `-omp` and `-mpi` are errors that
  point to `--backend`;
- file errors start with `bcuda:`, not `cp:`, `mv:` or `rm:`.

## Parity

Contract:

- Byte-identical output files and iteration counts against a reference SWAN
  41.51 built on the same machine.
- Reference: upstream SWAN, gfortran 13,
  `-ffp-contract=off -fno-fast-math -finit-local-zero`, no FMA-enabling
  `-march`, math library calls served by correctly rounded functions
  ([CORE-MATH](https://core-math.gitlabpages.inria.fr/)).
- Port: no FMA, no fast-math, IEEE division and square root, no
  flush-to-zero; floating-point reductions in Fortran loop order on one
  thread; no floating-point atomics.

Verification:

- All 31,206 counted reference lines run at parity on the CPU, in a corpus
  case or a routine-level test against SWAN's compiled routine.
- Every corpus case runs on the GPU byte for byte, or is refused for a named
  reason.
- CPU and GPU backends agree bit for bit; repeated GPU runs agree.
- A mismatch is localized to its first divergent iteration, sweep, grid point
  and spectral bin.
- `compute-sanitizer`, ASan and UBSan run clean.
- Drift against stock SWAN builds (FMA, fast-math, reordered sums): to be
  measured.

## How it works

```mermaid
flowchart LR
  INPUT[".swn command file"] --> CMD["command parser"]
  CMD --> SETUP["grids · inputs · boundaries"]
  SETUP --> SOLVER["solver"]
  SOLVER -->|ComputeBackend| CUDA["CUDA backend<br/>wavefront sweeps"]
  SOLVER -->|ComputeBackend| CPU["CPU backend<br/>SWAN serial order"]
  CUDA --> PHYS["physics + numerics<br/>shared host/device code"]
  CPU --> PHYS
  SOLVER --> OUT["SWAN-format output"]
```

- SWAN's stationary solver sweeps the grid in four directions per iteration;
  each point depends on its upwind neighbours.
- The GPU updates each anti-diagonal at once (wavefront), with a warp per grid
  point for the spectral work.
- Floating-point reductions keep Fortran's order.
- Both backends compile the physics and numerics from the same
  `__host__ __device__` source.

## Status

**Beta.** Complete for SWAN 41.51 within the scope below. Verified on one
machine so far: [benchmark your GPU](#benchmark-your-gpu).

Out of scope:

- MPI, OpenMP and `swanhcat` (the GPU replaces them);
- coupling: `couple2adcirc`, the ESMF hooks, `swan2coh`;
- exact-quadruplet code reached only through `xnl4v5.cfg`, which SWAN's
  commands never write.

Each exclusion and its reason:
[`tests/corpus/features.toml`](tests/corpus/features.toml). There is no
tolerance-based fast mode.

### Limitations

- **GPU refusals.** `--backend cuda` refuses these by name; `--backend cpu`
  runs them, with the same output:
  - unstructured grids: the quasi-coherent model; exact quadruplets (QUAD 51
    to 53); wave-induced set-up; surf beat's bound waves; the SWACC stopping
    criterion (PNUMS(21) 2); refraction or frequency shifting with a centroid
    dual of non-positive area;
  - any grid: quasi-coherent surf breaking (GEN4 with BREAKING);
  - trace output, and test output from TEST level 10: use
    `--backend cuda-serial`;
  - option edge cases in
    [`src/backend/cuda/unsupported.cpp`](src/backend/cuda/unsupported.cpp).
- **CPU-only verification.** 1,699 counted lines (36 rows of
  `features.toml`) run only in routine-level tests: mostly exact quadruplets
  (783), the quasi-coherent model (452) and the mesh solver (128). Each row's
  corpus cases run at parity on the GPU.
- **GPU architectures.** `release` builds sm_75, sm_80 (also runs sm_86 and
  sm_87), sm_89 and sm_90. Later GPUs JIT the main kernels from PTX. The
  separately loaded device images (unstructured grids, ADDDIS outputs, the
  quasi-coherent model, serial mode) carry no PTX yet, so those runs need a
  built architecture.
- **NetCDF output:** not yet implemented. `-DBARRACUDA_NETCDF=ON` builds both
  sides with NetCDF and reads SWAN's NetCDF options; a run that writes `.nc`
  stops, naming the unported routine (e.g. `swn_outnc_openblockfile`).

## Building from source

Requirements:

- Linux, x86-64 or arm64.
- NVIDIA GPU, compute capability 7.5+; driver R580+.
- GCC 13 with gfortran (reference build), CMake 3.28+, Ninja, Python 3.12;
  or the [toolchain container](docs/DEVELOPING.md#toolchain-container), which
  pins them. `tools/bootstrap.py` installs the pinned CUDA toolkit.

```console
$ git clone https://github.com/HiyoriLabs/barraCUDA.git
$ cd barraCUDA
$ python3 tools/bootstrap.py run --component cuda -- cmake --workflow --preset release
$ ./build/cuda/release/bin/bcuda --version
```

## Testing

```console
$ python3 tools/bootstrap.py run --component cpu  -- cmake --workflow --preset debug   # unit + integration, no CUDA
$ python3 tools/bootstrap.py run --component cuda -- ctest --preset gpu                # GPU tests, release build
$ python3 tools/bootstrap.py run --component tools -- python tools/parity.py --corpus small
```

- One suite: `ctest --preset unit` or `ctest --preset integration`.
- Coverage floor: 95% of lines and functions (C++, CUDA host code, tools):
  [`docs/coverage-policy.md`](docs/coverage-policy.md).

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/DEVELOPING.md`](docs/DEVELOPING.md). Non-negotiable:

- no fast-math;
- no FMA;
- no reordered floating-point reductions;
- a test for every change.

## Citing

BarraCUDA is implemented by **[Hiyori Labs](https://hiyorilabs.com)**.

Please acknowledge BarraCUDA in forecasts, products and publications that
use it. Cite the software using [`CITATION.cff`](CITATION.cff), and identify
the release or commit used.

Also cite SWAN:

> Booij, N., Ris, R. C., & Holthuijsen, L. H. (1999). A third-generation
> wave model for coastal regions: 1. Model description and validation.
> *Journal of Geophysical Research: Oceans*, 104(C4), 7649–7666.
> https://doi.org/10.1029/98JC02622

## Acknowledgements

- Tyler Amend, whose nearshore study started this project.
- Michael Lovisa, a driving force behind Hiyori Labs and our various
  partnerships.
- The SWAN team at Delft University of Technology, who have maintained SWAN
  as open source for decades.
- [CORE-MATH](https://core-math.gitlabpages.inria.fr/), for correctly rounded
  math.

BarraCUDA is an unofficial port, not affiliated with or endorsed by TU Delft
or NVIDIA. CUDA is a trademark of NVIDIA Corporation.

## License

[GPL-3.0-or-later](LICENSE). SWAN 41.51 is GPL-3.0-or-later; BarraCUDA is a
derivative work, so it carries the same licence. Attribution and the logo's
licence: [`NOTICE`](NOTICE).

- SWAN: Copyright © Delft University of Technology.
- BarraCUDA: Copyright © 2026 Hiyori Labs.

- Distributed copies must retain the notices required by the GPL and provide
  corresponding source as the GPL requires.
- Internal use and supplying forecast output alone do not trigger GPL
  source-sharing obligations.
- Public acknowledgment, citation, upstream contributions and data
  partnerships are requested, not additional licence conditions.
