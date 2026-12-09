# Developing BarraCUDA

Procedures. Rules: [`CONTRIBUTING.md`](../CONTRIBUTING.md), the
[coverage policy](coverage-policy.md).

| Task | Section |
|---|---|
| Install the pinned tools | [Setting up and running](#setting-up-and-running) |
| Build, test, measure coverage, lint | [Building and testing](#building-and-testing) |
| Build the reference SWAN | [Reference SWAN](#reference-swan) |
| Add a test case | [Corpus](#corpus) |
| Compare with the reference | [Parity tools](#parity-tools) |
| Port a SWAN routine | [Porting SWAN](#porting-swan) |
| Benchmark | [Benchmarks](#benchmarks) |
| Commit and push | [Git hooks](#git-hooks), [Continuous integration](#continuous-integration), [Stacked pull requests](#stacked-pull-requests) |
| Clean, relock, redraw the logo | [Maintenance](#maintenance) |

## Setting up and running

`tools/bootstrap.py` installs this worktree's pinned tools in `.venv` and
runs commands with them.

| Component | Installs | Checks on the host |
|---|---|---|
| `tools` (default) | ruff, mypy, pytest, coverage, pre-commit, pre-commit-hooks, uv | — |
| `reference` | — | `gcc`, `gfortran` |
| `cpu` | gcovr, clang-format, clang-tidy | `gcc`, `g++`, `gcov` |
| `cuda` | CUDA 13.5 toolkit (NVIDIA's wheels); sets `CUDACXX`, `CUDAToolkit_ROOT` | `gcc`, `g++` |

```bash
python3 tools/bootstrap.py run --component cpu -- gcovr --version   # set up if needed, then run
python3 tools/bootstrap.py setup --component cuda                    # set up only
```

- `run` sets a component up when it is new or its lock, a pin
  (`.python-version`, `.gcc-version`) or the bootstrap scripts changed. The
  command runs in the current directory, `.venv/bin` first on `PATH`; `run`
  exits with its status. Setup output: stderr.
- GPU: none to compile; driver R580+ to run.
- Broken `.venv`: delete it; the next `run` recreates it.

### Toolchains

| Pin | Version | Checks |
|---|---|---|
| `.python-version` | 3.12.3 | `.venv`'s Python, exactly; `setup` needs Python 3.12 |
| `.gcc-version` | 13 | major version of `gcc`, `g++`, `gcov`, `gfortran` on `PATH` |

- Ubuntu 24.04: `sudo apt install gcc g++ gfortran`.
- `setup` and `run` check the component's interpreter and compilers. A
  mismatch is an error with `CI=true` or `BARRACUDA_REQUIRE_PARITY=1`, else a
  warning: the results then don't show parity.
- Exact builds: the [toolchain container](#toolchain-container).

### Toolchain container

`.devcontainer/Dockerfile`: Ubuntu 24.04; pinned `gcc-13`, `g++-13`,
`gfortran-13`, `libgfortran5`, CMake, Ninja, Valgrind and NetCDF; Python
3.12.3; Git. `tools/bootstrap.py` adds the Python tools and CUDA, as on a
host. Open a dev container, or:

```bash
docker build -f .devcontainer/Dockerfile -t barracuda-toolchain .
docker run --rm -it --gpus all \
  -v "$PWD:/workspaces/barraCUDA" \
  -v barracuda-venv:/workspaces/barraCUDA/.venv \
  -v barracuda-build:/workspaces/barraCUDA/build \
  barracuda-toolchain
```

- Runs as uid 1000: on Linux, use a clone that uid owns.
- Use a standalone clone: a `git worktree` keeps its Git metadata outside
  the mount.
- `.venv` and `build`: named volumes, as both record absolute paths.
- `--gpus all`: needs the NVIDIA Container Toolkit; omit it without a GPU.
  The dev container adds it when Docker has the NVIDIA runtime.
- Apt pins: the Dockerfile's `ARG`s. When one stops resolving, list the
  current versions, update the pins, rebuild, rerun the parity tests:

```bash
docker run --rm ubuntu:24.04 sh -c 'apt-get update -qq &&
  apt-cache policy gcc-13 libgfortran5 cmake ninja-build valgrind libnetcdf-dev libnetcdff-dev'
```

## Building and testing

Each preset builds in `build/<component>/<preset>`.

| Preset | Component | Build | Tests |
|---|---|---|---|
| `debug` | `cpu` | Debug | unit, integration |
| `cpu-release` | `cpu` | Release, `-O3`, as `bcuda` ships | all |
| `coverage` | `cpu` | Debug, gcov | all |
| `sanitize` | `cpu` | Debug, `-O2`, ASan, UBSan | all |
| `release` | `cuda` | Release, CUDA backend | all but gpu |
| `cuda-coverage` | `cuda` | Debug, gcov, CUDA backend for this machine's GPU | all; needs a GPU |

- All: unit, integration; differential with the
  [reference](#reference-swan); gpu in `cuda-coverage`.
- Test presets `unit`, `integration`: those labels in `debug`. `gpu`: the
  `release` build's gpu tests, which fail without a GPU. Its conformance
  tests run each corpus case on both backends and compare every file byte for
  byte; with exact quadruplets, MEMNL4 too.

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --workflow --preset debug
python3 tools/bootstrap.py run --component cuda -- cmake --workflow --preset release
python3 tools/bootstrap.py run --component cpu -- ctest --preset unit
python3 tools/bootstrap.py run --component cuda -- ctest --preset gpu
python3 tools/bootstrap.py run --component cpu -- ctest --preset cpu-release --parallel "$(nproc)"
```

- `assert`s, such as `fortran::ArrayView`'s bounds checks: only in `debug`,
  `coverage`, `sanitize`. Every test: about 1 minute in `cpu-release`, over 15
  in `debug`.
- Tests share one working directory: a test writes and removes only a
  directory of its own.
- Warnings are errors; `sanitize` keeps `-Wmaybe-uninitialized` and
  `-Warray-bounds` as warnings. To see every warning:

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --preset debug --compile-no-warning-as-error
```

- Ninja runs a job per core; CUDA builds link one at a time. To keep a
  workstation responsive:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=4 nice -n 20 \
  python3 tools/bootstrap.py run --component cpu -- cmake --workflow --preset debug
```

### CUDA builds

- `release`: Turing, Ampere, Ada, Hopper, plus PTX of the programs' kernels
  for newer GPUs. The separately loaded [device images](#device-images) carry
  no PTX: those four only.
- This machine's GPU only: a preset in `CMakeUserPresets.json` (Git-ignored;
  one per worktree) that inherits `release` and sets
  `CMAKE_CUDA_ARCHITECTURES` to `native`.
- `CMAKE_CUDA_ARCHITECTURES`: numbers, with or without `-real` or `-virtual`,
  or `native`; `CMakeLists.txt` makes them device LTO flags.
- The device link gets `-Xnvvm=-fma=0`; `tests/gpu/parity_flags_test.cu`
  checks it. The `cuda` component links NVVM's library where the device link
  loads it.
- Needs Git on `PATH`: `git apply` patches CORE-MATH.
- Iterating on device code: `-DBARRACUDA_DIAGNOSTIC_IMAGE=OFF`.
- `gpu` checks every `src/mathlib/math.hpp` function on the device against
  the host, every float for one-float functions: about 20 CPU-minutes, 400 MiB
  of GPU memory a test. In parallel:

```bash
python3 tools/bootstrap.py run --component cuda -- ctest --preset gpu --parallel "$(nproc)"
```

### Coverage

Gates and floors: the [coverage policy](coverage-policy.md),
`coverage-baseline.json`. `tools/coverage_gate.py <gate> <report>` checks a
report; its docstring says how.

| Gate | Build | Suites, together |
|---|---|---|
| `cpu` | `coverage`, with the reference and [NetCDF output](#netcdf-output) | unit, integration, differential |
| `cuda` | `cuda-coverage`, configured on the machine that runs the tests | unit, integration, gpu |
| `python` | — | tools tests |

- `--report-only`: exits 0. One suite: `cpu`, a `--json-summary` of its
  tracefile; `cuda`, its tracefile.
- Each suite from zero counts: delete the `.gcda` files after `--show-only`
  and before each suite.
- `--gcov-suspicious-hits-threshold 0`: some lines run more than 2^32 times.

`cpu`:

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --preset coverage -DBARRACUDA_SWAN_SOURCE_DIR=/path/to/swan4151 -DBARRACUDA_NETCDF=ON
python3 tools/bootstrap.py run --component cpu -- cmake --build --preset coverage
python3 tools/bootstrap.py run --component cpu -- ctest --test-dir build/cpu/coverage --show-only > /dev/null
mkdir -p build/coverage
for suite in unit integration differential; do
  find build/cpu/coverage -name '*.gcda' -delete
  python3 tools/bootstrap.py run --component cpu -- ctest --test-dir build/cpu/coverage --label-regex "^$suite\$"
  python3 tools/bootstrap.py run --component cpu -- gcovr --root . --filter src/ \
    --gcov-suspicious-hits-threshold 0 --json "build/coverage/$suite.json" build/cpu/coverage
done
python3 tools/bootstrap.py run --component cpu -- gcovr --root . --add-tracefile build/coverage/unit.json \
  --add-tracefile build/coverage/integration.json --add-tracefile build/coverage/differential.json \
  --json-summary build/coverage/cpu.json
python3 tools/bootstrap.py run -- python tools/coverage_gate.py cpu build/coverage/cpu.json
```

`cuda`: the host code of `src/backend/cuda/`. `BARRACUDA_CUDA_COVERAGE`
instruments it; device code builds without assertions
(`cmake/device_ndebug.h`). `--gcov-ignore-errors=source_not_found`: nvcc
deletes its temporary sources.

```bash
python3 tools/bootstrap.py run --component cuda -- cmake --preset cuda-coverage
python3 tools/bootstrap.py run --component cuda -- cmake --build --preset cuda-coverage
python3 tools/bootstrap.py run --component cuda -- ctest --test-dir build/cuda/cuda-coverage --show-only > /dev/null
mkdir -p build/coverage
for suite in unit integration gpu; do
  find build/cuda/cuda-coverage -name '*.gcda' -delete
  python3 tools/bootstrap.py run --component cuda -- ctest --test-dir build/cuda/cuda-coverage \
    --label-regex "^$suite\$" --parallel "$(nproc)"
  python3 tools/bootstrap.py run --component cpu -- gcovr --root . --filter src/ \
    --gcov-suspicious-hits-threshold 0 --gcov-ignore-errors=source_not_found \
    --json "build/coverage/cuda-$suite.json" build/cuda/cuda-coverage
done
python3 tools/bootstrap.py run --component cpu -- gcovr --root . --add-tracefile build/coverage/cuda-unit.json \
  --add-tracefile build/coverage/cuda-integration.json --add-tracefile build/coverage/cuda-gpu.json \
  --json build/coverage/cuda.json
python3 tools/bootstrap.py run -- python tools/coverage_gate.py cuda build/coverage/cuda.json \
  --compile-commands build/cuda/cuda-coverage/compile_commands.json
```

`python`:

```bash
python3 tools/bootstrap.py run -- coverage run -m pytest
python3 tools/bootstrap.py run -- coverage combine
python3 tools/bootstrap.py run -- coverage json -o build/coverage/python.json
python3 tools/bootstrap.py run -- python tools/coverage_gate.py python build/coverage/python.json
```

### Formatting and static analysis

`.clang-format`, `.clang-tidy`. Check formatting; to fix, replace
`--dry-run --Werror` with `-i`:

```bash
git ls-files -z '*.cpp' '*.hpp' '*.cu' '*.cuh' |
  xargs -0r python3 tools/bootstrap.py run --component cpu -- clang-format --dry-run --Werror
```

clang-tidy reads a built tree's compile commands. `backend/cuda` and
`tests/gpu`: against `build/cuda/release` (CI's `cuda compile only`); the
rest: the pre-push hook. `.cu` files: formatting only.

```bash
git ls-files -z '*.cpp' ':!:*/backend/cuda/*' ':!:tests/gpu/*' |
  xargs -0r python3 tools/bootstrap.py run --component cpu -- clang-tidy -p build/cpu/debug --quiet
git ls-files -z '*/backend/cuda/*.cpp' 'tests/gpu/*.cpp' |
  xargs -0r python3 tools/bootstrap.py run --component cpu -- clang-tidy -p build/cuda/release --quiet
```

## Reference SWAN

Upstream SWAN 41.51, built by `cmake/SwanReference.cmake` when
`BARRACUDA_SWAN_SOURCE_DIR` points at an extracted `swan4151`:

```bash
cmake -S . -B build/ref -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBARRACUDA_SWAN_SOURCE_DIR=/path/to/swan4151 -DCMAKE_Fortran_COMPILER=gfortran
cmake --build build/ref --target swan-ref swan_ref
```

- `swan-ref`: SWAN's `swan.exe`. `swan_ref`: a static library of every other
  program unit, for tests that call SWAN's routines.
- With a preset: add `-DBARRACUDA_SWAN_SOURCE_DIR=/path/to/swan4151`. The
  differential tests build only then.
- `switch.pl -unix`; the stock gfortran flags plus
  `-ffp-contract=off -fno-fast-math -finit-local-zero`, at
  `BARRACUDA_SWAN_OPT` (default `-O2`).
- Math: `swan_ref` links `barracuda_libm` (`src/mathlib/libm.cpp`: the
  correctly rounded shim, under libm's names) ahead of libm; the port calls
  `src/mathlib/math.hpp`. `MathShim.ServesEveryMathCallOfTheReference` fails
  if the reference calls a libm function the shim doesn't serve.
- `Q_MAKEGRID` (QUAD 51 to 53) writes array elements it never sets to
  `quad*.bqf`: zeros only in a run's first computation. So the corpus makes
  grid files in first computations only, and the `sanitize` test preset sets
  `max_malloc_fill_size=0`.

### NetCDF output

`-DBARRACUDA_NETCDF=ON` builds both sides as `switch.pl -netcdf`: output files
named with `.nc` or `.NC` are NetCDF.

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --preset debug -DBARRACUDA_NETCDF=ON
```

- Reference: `switch.pl -unix -netcdf`; adds `agioncmd`, `nctablemd`,
  `swn_outnc`; links NetCDF Fortran and C. Port: `BARRACUDA_NETCDF` defined.
- Presets: off. CI's `cpu netcdf build and tests` and coverage jobs: on. That
  job's tests, locally:

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --preset cpu-release -B build/cpu/netcdf \
  -DBARRACUDA_NETCDF=ON -DBARRACUDA_SWAN_SOURCE_DIR=/path/to/swan4151
python3 tools/bootstrap.py run --component cpu -- cmake --build build/cpu/netcdf
python3 tools/bootstrap.py run --component cpu -- ctest --test-dir build/cpu/netcdf --output-on-failure \
  --label-regex '^(unit|integration|differential)$'
```

## Corpus

`tests/corpus/<set>/<case>/`: no subdirectories; the command file, `INPUT`,
and every file the run reads. Every directory under `tests/corpus/` is a set,
and every directory in a set a case: no lists to update.

- Every case: the program tests (`ProgramDifferential`), ERRCHK's and
  SWCLME's corpus tests, the `gpu` conformance tests.
- `synthetic` and `upstream` only: the [oracle](#the-oracle) tests.

| Set | Covers | Generator |
|---|---|---|
| `synthetic` | The Hiyori study's shapes | `generate.py` |
| `upstream` | SWAN's own test cases | — |
| `physics` | Stationary physics | `physics.py` |
| `environment` | Currents, obstacles, set-up, other environmental processes | `environment.py` |
| `nonstationary` | Nonstationary runs | `nonstationary.py` |
| `curvilinear` | Curvilinear grids, spherical coordinates | `curvilinear.py` |
| `unstructured` | Unstructured grids | `unstructured.py` |
| `outputs` | Outputs, nesting | `outputs.py` |
| `propagation` | Exception points, DEPMIN below -1 | `propagation.py` |
| `options` | A deck for each command option no other case runs | `options.py` |

A new case:

- Seconds in `cpu-release`.
- Runs in a copy of its directory. Only `inner` reads another case's output
  (`inner.nst`, from `outer`); give others such files from a generator.
- Exact quadruplets: grid files in first computations only.
- ERRCHK's and SWCLME's tests skip a case that the reference can't read up to
  `COMPUTE` without an error; the program tests still run it.
- Generated sets: edit `tests/corpus/<set>.py` (it writes with
  `generate.py`'s functions, its set as `root`), run it, commit the output:

```bash
python3 tests/corpus/generate.py
python3 tests/corpus/options.py
python3 tests/corpus/unstructured.py
```

Skips and refusals:

- A run that reaches `fortran::unported`: skipped, naming the routine.
- A case the CUDA backend refuses holds `cuda-refuses`: one line,
  `backend::cuda::unsupported()`'s reason, word for word. The conformance
  test fails unless the CUDA run stops with it.
- Lifting a refusal: delete the `cuda-refuses` of the cases it lets run; they
  must then match the CPU backend byte for byte.
- Lifting a refusal of an option on a mesh: the case goes in the section of
  `unstructured.py` named like the refusal's group in `unverified_on_meshes`
  (`src/backend/cuda/unsupported.cpp`). Delete the refusal's check from the
  group, and its line from the group's test in
  `tests/unit/backend/cuda/unsupported_test.cpp`.

`synthetic` (`generate.py`): the Hiyori nearshore study's command files,
grids and spectra.

| Case | Covers |
|---|---|
| `transect` | 1-D stationary transect; default breaking, friction, triads; no wind |
| `transect-breaking-constant` | `transect` with `BREAKING CONSTANT 1.0 0.6` |
| `outer` | Rotated 250 m regular grid; SPEC2D boundaries; a nest for `inner` |
| `outer-wind` | `outer` with uniform wind, quadruplets, whitecapping |
| `outer-current` | `outer` with uniform wind, quadruplets, an eddy current: DIA's direction range varies by point |
| `inner` | 50 m nested grid; boundaries from `outer` |

`upstream`: SWAN's `a11refr`, `a21sho01`, `a21sho03` and `a33curs`
(refraction, shoaling, a slanting current; regular grids), from SWAN's
`testcases` archives, mirrored by the `upstream-sources` release (SHA-256s:
`third_party/sources.json`). The `.swn` file as `INPUT`, beside the data
files it reads, byte for byte.

## Parity tools

### Reference variants

`tools/swan_variant.py` builds variants of the reference (`VARIANTS`), runs
its cases (`CASES`) with them, and compares runs byte for byte; its docstring
has the details. It needs `swan-ref` built in `build/cpu/debug`, or `--tree`
with another tree configured with the reference. `<dir>`: SWAN's test-case
archives.

```bash
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py build reference
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py run reference --testcases <dir>
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py build openmp
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py run openmp --testcases <dir>
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py compare reference openmp
```

`mpi` and `mpi-jac` (SWAN's `make mpi`, `make jac`): build and run them in the
MPI image, with `--ranks`. Compare them with `tools/bench.py compare`, which
reads their `PRINT-001` as `PRINT`:

```bash
docker build -f tools/bench/Dockerfile.mpi -t barracuda-mpi tools/bench
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py build mpi --tree build/cpu/cpu-release
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py run mpi --label mpi-4 --ranks 4 --cases outer
python3 tools/bootstrap.py run -- python3 tools/bench.py compare build/feasibility/runs/reference/outer build/feasibility/runs/mpi-4/outer
```

### The feature inventory

`tests/corpus/features.toml`: a row for each command and option of SWAN's
command language, owning the reference code that implements it; its header
lists the keys. `tools/inventory.py` runs cases with the `gcov` variant and
writes each row's `cases`, `port`, `cpu` and `gpu`; its docstring defines
them. Edit rows by hand, then:

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --build --preset cpu-release
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py build gcov --tree build/cpu/cpu-release
python3 tools/bootstrap.py run -- python3 tools/inventory.py run --jobs 2
python3 tools/bootstrap.py run -- python3 tools/inventory.py run-tests --jobs 2
python3 tools/bootstrap.py run -- python3 tools/inventory.py report
python3 tools/bootstrap.py run -- python3 tools/inventory.py update
```

- `run [<set>/<case>...]`: default, the whole corpus. `upstream/<case>`, such
  as `upstream/ring`, also runs SWAN cases outside the corpus, from
  `--testcases <dir>`.
- `run-tests [EXECUTABLE:FILTER...]`: default, every test a row names.
- `report` prints, `update` writes `features.toml`; both need a passing run
  of each. Data: `build/inventory/`.
- Done: every line compiled outside `excluded` rows runs at parity on both
  backends.

### The oracle

The reference with read-only hooks in `SWCOMP`, reporting what the port's
`SWCOMP` reports to `Snapshots`
([`src/solver/snapshots.hpp`](../src/solver/snapshots.hpp)): after each
sweep, each point's action density and computed quantities, in SWAN's order;
after each iteration, the accuracy, `AC2` and `COMPDA`.
[`cmake/SwanOracle.cmake`](../cmake/SwanOracle.cmake) adds them to a copy of
the switched `swancom1.f`: the `swan_oracle` object.

`oracle_tests` (`solver/oracle_test.cpp`) runs each case with the oracle's
`SWCOMP` and, on a copy of its state at each call, the port's: the records
must agree. On a mismatch, the localiser
([`tests/differential/support/snapshots.hpp`](../tests/differential/support/snapshots.hpp))
reruns the case and names the first differing record and element:

```text
call 1: iteration 1, sweep 1, point (2, 1) [KC 3], action density
210 of 1260 values differ, first bin (ID 1, IS 5): port 0x1.622974p-30, oracle 0x1.62293ap-30
```

It also runs the port one anti-diagonal at a time, each reversed, through
`ComputeBackend`, on `outer` and `outer-wind`.

```bash
cmake --build build/ref --target oracle_tests
ctest --test-dir build/ref -R Oracle
```

### Analytical solutions

`tools/analytical.py` reports the errors of runs of `a11refr`, `a21sho01` and
`a33curs` against the analytical solutions their archives ship: a physics
report, not a parity test.

```bash
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py build reference
python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py run reference --cases a11refr a21sho01 a33curs --testcases <dir>
python3 tools/bootstrap.py run -- python3 tools/analytical.py --testcases <dir> \
  build/feasibility/runs/reference/a11refr build/feasibility/runs/reference/a21sho01 \
  build/feasibility/runs/reference/a33curs
```

## Porting SWAN

Routine by routine. Example: `src/kinematics/kscip1.cpp` and its test.

- **Names.** SWAN's name in lower case (`SWOMPU`: `swompu`), namespace
  `barracuda::swan`; the same loops in the same order. Files:
  `src/<area>/<routine>.hpp`, `.cpp`; a helper with one caller may share its
  caller's. A comment names the Fortran file.
- **Areas.** Each `src/<area>/` builds `barracuda_<area>`, its sources listed
  in its `CMakeLists.txt`. `tests/differential/<area>/CMakeLists.txt` adds
  its differential tests to `differential_objects` and Fortran helpers to
  `differential_fortran`.
- **Arguments.** `model::Modules& m`; `fortran::Io& io` if it or a callee
  does I/O (`STRACE`, `MSGERR` included); SWAN's arguments, in order:
  - a scalar the routine may assign: a reference; others: by value;
  - an explicit-shape or assumed-size array: a pointer to its first element,
    with a trailing underscore, viewed under SWAN's name with its bounds:
    `const fortran::ArrayView<float, 2> imatra(imatra_, {mdc, msc});`;
  - an assumed-shape array: a `fortran::ArrayView`.
- **Module state.** `src/model/modules.hpp`: modules as structs in
  `model::Modules`; `GRAV` from `SWCOMM3` is `m.swcomm3.grav`. A C++ keyword
  gets a trailing underscore.
- **Linked lists** (`FOPS`, `FORQ`, `FBNDFIL`, `FBS`, `FBGP`, `FOBSTAC`):
  vectors of nodes, such as `m.outp_data.fops`. Element 0: the head, always
  present; the flag (`LOPS`, ...) says if it holds a node. Append:
  `assign(1, node)` while the flag is false, then `push_back(node)`. Walk
  `NEXT`: loop over the vector. A `POINTER` array component: a
  `fortran::Array`, unallocated when disassociated.
- **Local state.** `SAVE`: a function-local `static`, its `DATA` value the
  initialiser. A local SWAN reads before setting: zero (logicals false), as
  `-finit-local-zero` gives the reference.
- **Arrays and strings** (`src/fortran/`; column-major, SWAN's indexing):
  `fortran::Array` (allocatables, local arrays); `fortran::Fixed` (fixed-size
  module arrays); `fortran::ArrayView` (dummy arguments);
  `fortran::Character<N>` (`CHARACTER*N`).
- **Precision.** Keep precision and association: `A*B*C` is `(a * b) * c`.
  Spell out every `float`/`double` conversion. A real literal without `D` is
  single precision: `D*0.1` is `d * static_cast<double>(0.1F)`. Implicit
  typing: `I` to `N` `int`, else `float`.
- **Powers** (`src/fortran/intrinsics.hpp`), never folded by the compiler:

  | Exponent | C++ |
  |---|---|
  | `2`, `2.` | `x * x` |
  | Other constant integer | `powi<N>(x)` |
  | Integer variable | `powi(x, k)` |
  | Constant real -1, 0 or 1 | The matching multiplication or division |
  | Other real | `math::pow` |

- **Math.** Only through `src/mathlib/math.hpp`, correctly rounded, on the
  host and the device. `NINT`, `MOD`, `SIGN`, `INDEX`: `src/fortran/`. A CUDA
  target whose device code calls it links `barracuda_mathlib_device` and sets
  `CUDA_SEPARABLE_COMPILATION`. A new function:
  1. vendor its CORE-MATH file (`third_party/core-math/README.md`);
  2. list it in `src/mathlib/CMakeLists.txt`;
  3. extend `src/mathlib/core_math_device.patch` to it;
  4. declare it in `math.hpp`;
  5. if the reference calls it, define its C library name in
     `src/mathlib/libm.cpp`;
  6. check it in `tests/gpu/mathlib/`.
- **MIN and MAX.** Reals: `fortran::minss`, `fortran::maxss`; never
  `std::min`, `std::max`, `fminf`, `fmaxf`. Operands in the reference
  instruction's order, source last, cited:
  `// swancom1.f:4168: minss, PSCAT(2) the source.` Integers: `std::min`,
  `std::max`. A routine's instructions, in a build with the reference:

  ```bash
  python3 tools/bootstrap.py run --component tools -- \
      python3 tools/minmax_audit.py --tree build/cpu/debug --routine SWPRSET
  ```

- **Not ported yet.** A routine: `fortran::unported("SWPART");`. A branch:
  the routine and the command, in the manual's words, as in `features.toml`:
  `fortran::unported("SWREPS: NGRID UNSTRUCTURED");`. What remains:
  `grep -rn 'fortran::unported' src`.
- **NetCDF.** `!NCF` lines: `#ifdef BARRACUDA_NETCDF`; `!NNCF` lines: its
  `#else`. An unported NetCDF unit: `fortran::unported`.
- **I/O.** `src/fortran/io.hpp`, as gfortran: the `FORMAT` text, then each
  list item; an implied `DO` becomes a loop:

  ```cpp
  // WRITE (PRTEST, 6020) KCGRD(1), ETOT
  // 6020 FORMAT (' SSURF: POINT', I6, E12.4)
  io.write(m.ocpcomm4.prtest, "(' SSURF: POINT', I6, E12.4)") << kcgrd(1) << etot;
  ```

- **Between sweeps.** A SWCOMP step on the arrays a backend holds, such as
  DIFPAR, SETUPP or `smooth_biphase`: a `ComputeBackend` method
  (`src/solver/compute_backend.hpp`). The CUDA backend runs it on the host:
  it downloads what the step reads, then uploads what it wrote.

### The sweep on both backends

`SWOMPU` and its callees: one source for host and device. The CUDA build also
compiles their files for the device (relocatable device code), as their
area's `CMakeLists.txt` lists. When a supported case reaches a routine, list
its file there and convert it and its callers:

- `BARRACUDA_HD` (`src/mathlib/hd.hpp`), taking `model::Sweep& m`
  (`src/model/sweep.hpp`): copies of the value-only modules, views of the
  others' allocatable arrays.
- `BARRACUDA_SWEEP_HOST(name)` after the declaration: the host overload
  taking `model::Modules&`, through a `model::SweepScope`.
- A local array sized by arguments: `fortran::Automatic`
  (`src/fortran/automatic.hpp`), never `Array` or `std::vector`.
- A module the sweep reads with allocatable arrays: its other variables in a
  `...Values` base struct (`src/model/modules.hpp`), which `model::Sweep`
  copies.

Calls of a routine that takes the whole module state:

| Routine | Call through | On a device |
|---|---|---|
| Host only | `BARRACUDA_HOST_ONLY(m, name(full, io, ...))`; `BARRACUDA_HOST_ONLY_VALUE` if it returns a value; `BARRACUDA_HOST_ONLY_CALL` if it takes no module state | Stops: the CUDA backend refuses such configurations |
| Host and device | `BARRACUDA_HOST_VIA_MODULES(m, name(full, io, ...))` | `full` is the warp's `Sweep` |
| Heavy, such as QCSOURCE | `BARRACUDA_HEAVY_VIA_MODULES` | Runs in the diagnostic image; stops in the normal image |
| Host and diagnostic image, such as ADDDIS | `BARRACUDA_HOST_OR_DIAGNOSTIC` | Runs in the diagnostic image |

A host-only routine joining the device code:

1. Its body: a template `name_body<M>` in an anonymous namespace of its file
   (`smud_body` in `src/physics/smud.cpp`), after
   `#pragma nv_exec_check_disable` under `__CUDACC__`.
2. Its out-of-line `model::Modules&` overload stays, same signature, calling
   `name_body<Modules>`; it replaces `BARRACUDA_SWEEP_HOST`. No `SweepScope`
   in it.
3. A `BARRACUDA_HD` `model::Sweep&` overload calls `name_body<Sweep>`, only
   under `__CUDACC__` unless host code calls it, as `wave_numbers`
   (`src/numerics/swapar.cpp`) calls KSCIP2's.
4. Callers: `BARRACUDA_HOST_VIA_MODULES` or `BARRACUDA_HEAVY_VIA_MODULES`.
5. In DO CONCURRENT's lambdas: module arrays through `fortran::view`
   (`src/fortran/array.hpp`); module-state routines through their body
   template (`calc_tau_total_body` in `src/physics/calc_lfactor.cpp`) or a
   helper template marked the same way (`ng_for` in
   `src/kinematics/kscip2.cpp`).

Host and diagnostic image only (ADDDIS): `name_body<M>`, called by the
`model::Modules&` overload and a `__device__` `Sweep` overload that only the
diagnostic image compiles (`BARRACUDA_DEVICE_DIAGNOSTICS`), from files the
area's `CMakeLists.txt` marks `BARRACUDA_DIAGNOSTIC_DEVICE`. Every lane sums in
full; only lane 0 (`fortran::lane()`) makes a change that every lane would
make to the same memory.

Module arrays `model::Sweep` doesn't hold, such as SVEG's vegetation layers:

- a `__device__` `Sweep` overload, declared only under `__CUDACC__`, in place
  of `BARRACUDA_HD`;
- the body reads them through an accessor in `src/model/sweep_arrays.hpp`,
  such as `model::genarr(m)`; on a device, from `model::SweepArrays`, which
  the CUDA backend sets each sweep (`src/backend/cuda/sweep_arrays.hpp`), the
  diagnostic and mesh images through their `barracuda_set_sweep_arrays`. One
  `CudaBackend` sweeps at a time;
- a new array goes there, uploaded in `CudaBackend::start`, not into
  `model::Sweep`.

Meshes: SwanCompUnstruc's work at a vertex (`src/solver/swanvertex.cpp`) and
its mesh routines read the grid through `BARRACUDA_MESH(m)`
(`src/model/mesh.hpp`): `HostMesh` on the host, `DeviceMesh` over `MeshView`
on a device, each routine one `BARRACUDA_HD` function. More of the grid: an
accessor in both, its array in `MeshView`.

Writes during a sweep (`io.write`, `strace`, `msgerr`) run only on the host.
The normal image stops at them; the diagnostic image's serial mode and split
sweep record them, and the host replays them in order
(`src/fortran/device_records.hpp`, `src/backend/cuda/ring.hpp`).

- Pass string literals or C strings, never a `std::string_view` made on the
  device from a C string: nvcc drops the code.
- A routine host code also calls, such as KSCIP1, counts STRACE's entries on
  the host: an accessor, such as `swan::detail::kscip1_entries()`, in the
  replay's table in `src/backend/cuda/ring.cu`.
- Below TEST level 10: the [split sweep](#device-images)'s rule.

Heavy routines, such as QCSOURCE and its heavy callees: device entries
`__attribute__((noinline))`. An inline `__device__` overload passes such a
routine the values of SWOMPU's local arrays, not their addresses; the routine
takes the backend's arrays from `model::SweepArrays`, not as pointers
(`src/physics/qcsource.hpp`). Compare the sweep kernel's main body with
`cuobjdump -sass` before and after.

Work only ADDDIS reads, SWMATR's coefficients of the processes, transports
and leak: under `if constexpr (model::kRecordAdddis)`, so on the host and in
the diagnostic image only. Never a run-time check, even one that changes no
value: host code must compile as before. Compare the host objects with
`objdump -d` before and after; `Strsxy.KeepsTheReferencesNaNWhereTwoMeet` and
`Swcomp.TransectSetup` catch it in STRSXY.

Device shortcuts, faster device code for the same values:
`BARRACUDA_DEVICE_FAST` (`src/mathlib/hd.hpp`), never `__CUDA_ARCH__` alone.
The normal image takes them; the diagnostic image runs the host's code.

| Shortcut | The normal image | Test |
|---|---|---|
| SWAPAR | Gathers at SWOMPU's stencil the results at every grid point, computed once per SWCOMP: `wave_numbers`, `swapar_gathered`, with mud `dmw_gathered` (`src/numerics/swapar.hpp`; `src/backend/cuda/wave_cache.hpp`). A change to SWAPAR changes them too | `Swapar.GatheredMatchesReference` |
| SPROXY | CAX and CAY at the stencil's centre only. Elsewhere, device code reads `StencilVelocities` (`src/numerics/sproxy.hpp`), which SWOMPU passes to SPREDT and ACTION, and ACTION to SORDUP and STRSXY (`BARRACUDA_ON_DEVICE`, `src/model/sweep.hpp`) | `Sproxy.StencilVelocitiesMatchReference` |
| SANDL | CAX1 and CAY1 the same way, from the old depths' (and mud layers') group velocities, computed once per SWCOMP (`old_group_velocities`, `src/numerics/swapar.hpp`) | — |
| SWINTFXNL | `xnl_point_body` (`src/physics/xnl_device.cpp`), on tables of XNL_INIT's interaction grids (`src/physics/xnl_tables.hpp`); SOURCE calls it through `BARRACUDA_HOST_VIA_MODULES`; its device overload (`src/physics/swintfxnl.hpp`) stops in the diagnostic image | `XnlPoint.MatchesSwintfxnl`, `DeviceXnl.PointsMatchTheHost` |

- SANDL's warning of a Courant number over 10: noted on the device, written
  by the CUDA backend after the sweep (`sandl_courant_warning`,
  `src/numerics/sandl.hpp`). New sweep writes keep their order with it. The
  diagnostic image: CAX1 and CAY1 at every stencil point
  (`barracuda_set_old_velocities`), its own flag (`barracuda_set_courant`).
- Exception points share the dummy index 1. The CUDA backend clears it once
  before a sweep that visits one (`clear_dummy_point`); the stopping criteria
  count it on one thread in SWAN's order (`swstpc_occurrences`,
  `saccur_occurrences_*` in `src/solver/`). New device writes of index 1 do
  the same. Test: `DeviceCriterion.ExceptionPointsCountAsInSwansLoops`.
- The multiple DIA: every image loads FAC4WW's results for each lambda,
  computed once per SWCOMP, in place of FAC4WW (`load_dia_set`,
  `src/physics/fac4ww.hpp`; under `__CUDA_ARCH__`; the diagnostic image's
  setter: `barracuda_set_dia`). After a sweep that ran MDIA's loop, the
  backend gives the host the state SWAN's loop leaves.

### Device images

| Image | Holds | Built with | Runs |
|---|---|---|---|
| Normal | The sweep's kernels, in the programs' device link | — | Other computations on regular grids |
| Diagnostic | The sweep's device code again, and the `BARRACUDA_HEAVY_VIA_MODULES` routines | `BARRACUDA_DEVICE_DIAGNOSTICS`: no shortcuts; records ADDDIS's terms | ADDDIS outputs, the quasi-coherent model, the serial mode, the split sweep |
| Mesh | Unstructured grids' sweep kernels (`src/backend/cuda/vertex_kernels.cu`); its own scratch and module arrays | `BARRACUDA_MESH_IMAGE` | Meshes |
| Mesh diagnostic | The mesh kernels, linked with the diagnostic image's objects but `cuda_backend.cu`'s | `BARRACUDA_DEVICE_DIAGNOSTICS` | Meshes, where a regular grid needs the diagnostic image; serial mode: one vertex at a time, FLIST's order |

- Each image but the normal one is a fatbinary in `bcuda` and `gpu_tests`,
  device-linked on its own, loaded when needed with `cudaLibraryLoadData`
  (`DeviceImage`, `src/backend/cuda/cuda_backend.hpp`); kernels found by C
  name.
- A sweep writes at test points, beside dams of d'Angremond and Van der
  Meer, from TEST level 10, for TRACE, to ERRPTS and for SIGIMPL's output
  (`sweep_output`, `src/backend/cuda/unsupported.hpp`).
- Split sweep (`split_admits`: writes only at test points and beside such
  dams, below TEST level 10): each diagonal's other points at once, then
  each writing point alone (`split_writers`); the host replays the writes in
  SWAN's order.
- Serial mode (`bcuda --backend cuda-serial`): one point at a time, SWAN's
  order; about 4 ms a point per sweep, slower than `--backend cpu`. Other
  computations whose sweeps write: refused, except in the serial mode.
- Tests: `DiagnosticImage.Corpus/Conformance...`, every conformance case;
  `SerialImage.Corpus/Conformance...`, the transects, the writing cases and
  `outputs/split-*`.

Rules:

- A write a sweep makes below TEST level 10 prints only what its point
  computes or reads from upwind neighbours. Add its points to
  `split_writers`, or leave it to the serial mode.
- The diagnostic image runs only the options its own cases verify
  (`diagnostic_unsupported`, `src/backend/cuda/unsupported.hpp`); the
  `DiagnosticImage` tests skip the rest, naming them. To add one: a setter in
  the image for each device global it reads (as `barracuda_set_scratch`); its
  shortcuts under `BARRACUDA_DEVICE_FAST`; a case with ADDDIS output; take it
  off the list.
- A new kernel that shares `sweep_diagonal`'s routines: an image of its own.
  Check that `sweep_diagonal`'s SASS and resources (`cuobjdump -sass`,
  `-res-usage`) in `bcuda` and the diagnostic image don't change.
- The mesh images link no other backend file. A mesh routine that reads a new
  device global needs that global and a setter in the image (as `g_dia` in
  `vertex_kernels.cu`), or, for an option meshes refuse, a trapping
  definition. The setters run every sweep (`src/backend/cuda/vertex_sweep.cu`).

### Testing a port

A differential test for each routine, in `tests/differential/<area>/`: run
SWAN's routine from `swan_ref` and the port on the same inputs; compare the
outputs bit for bit (`differential::mismatches`) and the module state
(`differential::differences`).

- `support/modules_bridge.cpp` copies module state; maintained by hand.
- `support/lists_bridge.f90`, `.cpp` copy the linked lists: a pointer array
  component only when associated; `XQ`, `YQ` only for `PSTYPE` `'R'`. Not
  compared, as SWAN leaves them undefined: `MIP` in frames (`'F'`, `'H'`);
  `OPI`, `OPR` in other point sets (`'C'`, `'P'`, `'R'`, `'U'`); `OQI(4)`
  outside block output (`RQTYPE` `'BLK*'`).
- Routines that build lists: nullify on SWAN's side the node components it
  leaves undefined, such as `TRCF1D`, `TRCF2D`, `IGFRQD` in `SWREAD`'s
  obstacles (`command/swread_scrub.f90`). `SWREOQ` and `SWBOUN` keep their
  cursor in a `SAVE` variable `store` can't reach, and `SWREAD` `FOBSTAC`'s
  (`COBST`, `LOBST`): start them with the list's flag false.

| Test | Executable | Compares |
|---|---|---|
| `solver/swcomp_test.cpp` | `swcomp_tests` | `SWMAIN` on the corpus, `--wrap=swcomp_`: each `SWCOMP` call runs the port, then the reference, on one state |
| `solver/swancompunstruc_test.cpp` | `swancompunstruc_tests` | The same for `SwanCompUnstruc`. `ShuffledLevels` also runs the CUDA backend's mesh schedule on the host (`solver/shuffled_levels.hpp`), after every sweep |
| `solver/oracle_test.cpp` | `oracle_tests` | The port's `SWCOMP` with the [oracle](#the-oracle)'s |
| `program/program_test.cpp` | `differential_tests` | Whole runs, each in a fresh process and directory, clocks pinned: exit status, stdout, stderr, every file. Alone: `--gtest_filter='Corpus/*'` |

In a build with the reference:

```bash
cmake --build build/ref --target differential_tests swcomp_tests swancompunstruc_tests \
    oracle_tests
ctest --test-dir build/ref -L differential
```

DO CONCURRENT (`fortran/concurrent.hpp`): no iteration may depend on another.
`BARRACUDA_REVERSED_CONCURRENT` runs each loop on the host last iteration
first. A routine's differential tests must pass there too, except those
comparing the test output a loop writes:

```bash
python3 tools/bootstrap.py run --component cpu -- cmake --preset cpu-release -B build/cpu/reversed \
  -DBARRACUDA_REVERSED_CONCURRENT=ON -DBARRACUDA_SWAN_SOURCE_DIR=/path/to/swan4151
python3 tools/bootstrap.py run --component cpu -- cmake --build build/cpu/reversed --target differential_tests
python3 tools/bootstrap.py run --component cpu -- ctest --test-dir build/cpu/reversed -R 'Xnl'
```

## Benchmarks

### The CPU/GPU benchmark

Protocol and commands: [`benchmarks.md`](benchmarks.md).
`tools/bench.py` runs the plans in `tools/bench/`. Before any window, check
the harness in the MPI image with the GPU; these times aren't results:

```bash
python3 tools/bootstrap.py run -- python3 tools/bench.py inputs --size tiny
python3 tools/bootstrap.py run -- python3 tools/bench.py affinity tools/bench/tune.json --inputs build/bench/inputs/tiny/tune
python3 tools/bootstrap.py run -- python3 tools/bench.py run tools/bench/tiny.json
python3 tools/bootstrap.py run -- python3 tools/bench.py run tools/bench/tiny-best.json --select-from build/bench/results/tiny-tiny/records.jsonl
python3 tools/bootstrap.py run -- python3 tools/bench.py summary build/bench/results/tiny-tiny/records.jsonl
```

`tiny-wind.json` and `tiny-large.json`: the same for the wind runs and the
large run.

### The community benchmark

`tools/community_bench.sh` (Linux) and `tools/community_bench.ps1` (Windows)
run the README's [Benchmark your GPU](../README.md#benchmark-your-gpu). Their
headers and `tools/community_bench.py`'s docstring describe each step.

- They check: driver R580+; compute capability 7.5+; Docker with GPU access
  (Windows: Docker Desktop's WSL 2 engine); 8 GB memory; 10 GB free disk
  before the first run.
- They run `tools/community_bench.py run` in the toolchain image, in the
  container `barracuda-benchmark`, on a checkout of the clone's commit in the
  volume `barracuda-benchmark`, and copy the results to
  `benchmark-results/<UTC time>/`. The volume keeps the builds;
  `docker volume rm barracuda-benchmark` deletes them.
- A build step whose process died (killed, out of memory, or crashed)
  runs again at one job; dying again ends the run with what to fix.
- The terminal ends with `BENCHMARK SUCCEEDED` or
  `BENCHMARK COMPLETED WITH ERRORS`, parity and speedups against named
  baselines. Failed runs, unchecked parity and mismatches return a nonzero
  exit status, but still offer to submit the diagnostic results.
- After the submission instructions or confirmation, `FINAL STATUS` repeats
  whether the benchmark succeeded, so the last lines retain the verdict.
- Open the printed `submit.html` path to submit in a browser, or accept the
  signed-in `gh` prompt. The page links the pre-filled issue form and names
  the files to paste if a field is empty. No results are sent automatically.
- Detailed toolchain-image output is in `setup.log`, SWAN and BarraCUDA
  build output in `build.log`, the short verdict in `completion.txt`, and
  full results in `summary.md` and `results.json`, in the run's directory.
- Results become README rows through
  [the benchmark intake](#the-benchmark-intake).
- Benchmark submissions go to `HiyoriLabs/barraCUDA`. The pinned SWAN archive
  comes from its `upstream-sources` release, with SWAN's site as a fallback.

Tests, with stand-ins for Docker, nvidia-smi, gh, SWAN and bcuda:

```bash
python3 tools/bootstrap.py run -- pytest tools/tests/test_community_bench.py
```

The Windows script's tests need PowerShell 7 (`pwsh`) on `PATH`, else they
skip. In the toolchain container, which has no `curl`:

```bash
python3 -c "import urllib.request as u; u.urlretrieve('https://github.com/PowerShell/PowerShell/releases/download/v7.7.0/powershell-7.7.0-linux-x64.tar.gz', 'build/pwsh.tar.gz')"
mkdir -p build/pwsh && tar -xzf build/pwsh.tar.gz -C build/pwsh
PATH=$PWD/build/pwsh:$PATH DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1 \
  python3 tools/bootstrap.py run -- pytest tools/tests/test_community_bench.py
```

Untested: Windows PowerShell 5.1; Docker Desktop's GPU.

### The benchmark intake

`tools/benchmark_intake.py` makes each open issue with the form's
`### Results JSON` heading, labelled or not, a row of the README's by-GPU
chart and table: it rebuilds the branch `benchmark-intake/results` from
`main`, keeps one pull request open for it, and comments on the issue. Its
docstring describes a run.

`.github/workflows/benchmark-intake.yml` doesn't run in a private copy of the
repository. There, after each new or edited submission, run it from a
checkout of `main` with a `GH_TOKEN` that can push and write issues and pull
requests, where the hooks run (Python 3.12, or the toolchain container, which
has no `gh`: pass `-e GH_TOKEN`):

```bash
GH_TOKEN=$(gh auth token) python3 tools/benchmark_intake.py issue <number>
```

For a public repository:

- Settings > Actions > General: allow Actions; under Workflow permissions,
  allow GitHub Actions to create and approve pull requests.
- Before merging the intake's pull request, select Approve workflows to run
  in its merge box.

Tests, with a stand-in for GitHub's API and Git against a local origin:

```bash
python3 tools/bootstrap.py run -- pytest tools/tests/test_benchmark_intake.py
```

## Git hooks

Once per clone (the dev container does it); each worktree then runs its own
hooks, with its own `.venv`:

```bash
git config core.hooksPath tools/hooks
```

`.pre-commit-config.yaml`:

| Stage | Check | When |
|---|---|---|
| commit | ruff check, ruff format | Python files are staged |
| commit | mypy on `tools/` | Python files under `tools/`, or `pyproject.toml`, are staged |
| commit | clang-format | C++ or CUDA files outside `third_party/` are staged |
| commit | the `tools/tests` suite | files under `tools/` or `requirements/`, `pyproject.toml`, `.python-version` or `.gcc-version` are staged |
| commit | large files, case conflicts, conflict markers, shebangs and executable bits, YAML syntax | any file is staged |
| push | the `debug` workflow | the push changes `src/`, `tests/`, `CMakeLists.txt` or `CMakePresets.json` |
| push | clang-tidy on pushed `.cpp` files that differ from `origin/main`, except `backend/cuda` and `tests/gpu` | `.cpp` files are pushed |

- The formatters fix files and fail the commit: stage, commit again.
- Linux-specific benchmark harness tests skip on other hosts; Linux hooks run
  them. Mypy checks those tools against their Linux runtime APIs on every host.
- The push checks build the worktree without its unstaged changes: commit
  them first.
- A push of several branches, such as a stack, runs the push checks once on
  all their files (`tools/pre_push.py`), from the worktree: push a stack from
  its top.
- No hook builds the CUDA backend: run the `release` workflow.
- The commit checks run only here, not in CI. A wrong hook: fix it; never
  `--no-verify`.

Every check on every file:

```bash
python3 tools/bootstrap.py run -- pre-commit run --all-files
python3 tools/bootstrap.py run -- pre-commit run --all-files --hook-stage pre-push
```

## Continuous integration

`.github/workflows/ci.yml`: every pull request, push to `main` and manual
run, on `ubuntu-24.04`. Jobs with the [reference](#reference-swan) get SWAN's
sources from `.github/actions/swan-sources` (the tarball in
`third_party/sources.json`, SHA-256 checked) and compile it with
`gfortran-13`.

| Job | Does |
|---|---|
| `changes` | `tools/ci_scope.py` skips the C++ jobs for pull requests that change only documentation, or tools no C++ job runs. Pushes to `main` and manual runs: every job |
| `cpu build and tests` | `cpu-release` with the reference: unit, integration, differential |
| `cpu netcdf build and tests` | The same, with [NetCDF output](#netcdf-output) |
| `cpu sanitizers build`, `cpu sanitizers (1 of 4)` to `(4 of 4)` | `sanitize`: one build into the compiler cache; four shards, each every fourth test of each suite |
| `cpu coverage tests (1 of 8)` to `(8 of 8)`, `cpu coverage` | `coverage` with the reference and NetCDF, eight shards; then the [`cpu` gate](#coverage), for each suite and for all three together |
| `python coverage` | The tools tests; the `python` gate |
| `cuda compile only` | `release`: unit and integration tests, no GPU; clang-tidy on the code only the CUDA build compiles |

- `.github/workflows/benchmark-intake.yml` isn't CI:
  [the benchmark intake](#the-benchmark-intake).
- The sanitizer (`-O2`) and coverage (`-O0`) jobs keep the `assert`s on.
- `tests/sanitize/lsan.supp`, through the `sanitize` test preset, suppresses
  the leaks of SWAN, the tests' Fortran and libgfortran. A new leaking SWAN
  routine, named in LeakSanitizer's allocation stack: add an entry.
- Shards: `ctest --tests-information <shard>,,4` for the sanitizers, and
  `<shard>,,8` for coverage. Every suite runs, even after a failure.

To reproduce a failure:

- `CI=true` makes the [toolchain](#toolchains) checks strict.
- Build the job's preset with the reference; run the failing label with
  `ctest -L`, through `ctest --preset cpu-release` or
  `ctest --preset sanitize`.
- `cpu netcdf build and tests`: a separate build directory
  ([NetCDF output](#netcdf-output)).

## Stacked pull requests

For a change that depends on another open pull request:

1. Branch from the lower pull request's branch:

   ```bash
   git switch -c <name>/<topic> <name>/<lower-topic>
   ```

2. Open the pull request against it:

   ```bash
   gh pr create --base <name>/<lower-topic> --head <name>/<topic>
   ```

3. Once the chain is open, register the stack, bottom to top:

   ```bash
   gh api --method POST repos/HiyoriLabs/barraCUDA/stacks \
     -F 'pull_requests[]=<bottom number>' -F 'pull_requests[]=<top number>'
   ```

   A new top on an existing stack:

   ```bash
   gh api --method POST repos/HiyoriLabs/barraCUDA/stacks/<stack number>/add \
     -F 'pull_requests[]=<new top number>'
   ```

When a lower pull request merges, rebase the rest with GitHub's Rebase Stack
action.

## Maintenance

### Cleaning build output

`clean` lists the build trees under `build/<component>/`; `--apply` deletes
them. `--component reference`, `cpu` or `cuda`: one tree. It refuses a tree
with tracked or unignored files.

```bash
python3 tools/bootstrap.py clean
python3 tools/bootstrap.py clean --apply
```

### Regenerating the Python locks

`requirements/<component>.in`: the direct requirements of `tools`, `cpu` and
`cuda`. `tools/lock_python.py` resolves them together into
`requirements/constraints.txt` and writes each closure, hashed, to
`requirements/<component>.txt`. After editing an input, relock and commit
both:

```bash
python3 tools/bootstrap.py run -- python tools/lock_python.py
```

- It keeps every other locked version. `--upgrade`: refresh all transitive
  versions. `--check`: fail on a stale lock.
- Only the uv pinned in `requirements/tools.in` writes the locks. Another uv:

```bash
.venv/bin/pip install uv==<version>
# Set uv==<version> in requirements/tools.in, then:
python3 tools/bootstrap.py run -- python tools/lock_python.py
```

### Regenerating the logo

`docs/brand/make_logo.py` makes the banners from the source illustration,
with Pillow and NumPy in a scratch environment:

```bash
python3 -m venv /tmp/barracuda-logo
/tmp/barracuda-logo/bin/pip install pillow==13.0.0 numpy==2.5.5
/tmp/barracuda-logo/bin/python docs/brand/make_logo.py
```

Inspect the result at native size before committing. Update
[`PROVENANCE.md`](brand/PROVENANCE.md) if the source or conversion changes.
