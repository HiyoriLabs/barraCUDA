# Parity evidence

These experiments show why the port's design keeps the parity contract in
[`README.md`](../README.md#parity): byte-identical output files and identical
iteration counts against the reference SWAN 41.51. Experiments 1–5 cover
regular grids and the CUDA wavefront schedule; experiment 6 covers the vertex
schedule on unstructured meshes.

| Experiment | Result |
|---|---|
| [1. Anti-diagonal sweep order](#1-anti-diagonal-sweep-order) | Byte-identical to serial on all 14 cases, walking each diagonal either way |
| [2. SWAN's OpenMP build](#2-swans-openmp-build) | Byte-identical to serial on all 14 cases with two threads |
| [3. Uninitialised memory](#3-uninitialised-memory) | With breaking off, SWAN reads an unset variable that decides `QB` and switches the limiter off. No corpus output changes. The reference zeroes its local variables, and the port starts it at zero |
| [4. SAVE and module state](#4-save-and-module-state) | Only trace counters persist across the points of a sweep. 19 module variables are per-point scratch that a parallel sweep must keep per thread |
| [5. `-O0` against `-O2`](#5--o0-against--o2-and-the-oracle) | Confirmed on the synthetic corpus: only `outer-wind` differs. The Haringvliet cases differ too; `-O2` stays the reference level. The oracle is byte-identical to the reference |
| [6. Vertex sweep order](#6-vertex-sweep-order-on-unstructured-meshes) | SWAN's own graph levels are not independent: visiting a level in another order changes 7 of 9 mesh cases, and so does SWAN's OpenMP build. Any order that keeps SWAN's order of every two vertices of a cell is byte-identical on all 9, including levels built to keep it |

## How the runs are compared

- **The reference.** `build/cpu/debug`, configured as CI does, builds SWAN
  41.51 from the official tarball (SHA-256 `325c229f…26bb`) with
  `cmake/SwanReference.cmake`: `switch.pl -unix`, then GCC 13.3.0's
  `gfortran -g -O2 -ffp-contract=off -fno-fast-math -w -fno-second-underscore
  -fallow-argument-mismatch -nocpp`, plus `-ffree-line-length-none` for the
  free-form sources. These experiments used the host's glibc for math calls,
  not the math shim. The tool's variants link the shim, except `glibc`.
- **Variants.** [`tools/swan_variant.py`](../tools/swan_variant.py) copies
  the reference's switched sources, applies a variant's patches, and compiles
  them with the reference's own compile commands from `compile_commands.json`,
  in the order of SWAN's Makefile, adding only the variant's flags. The
  `reference` variant relinks `libswan_ref.a` itself.
- **Nothing is normalised.** Every executable links
  [`tools/feasibility/pinned_clock.c`](../tools/feasibility/pinned_clock.c)
  with `--wrap=_gfortran_date_and_time`, so `DATE_AND_TIME`, the only clock
  SWAN reads (in `OCDTIM`), returns one fixed time. All variants are the same
  SWAN version, so the banner matches too. Each comparison covers every file
  in the run directory, and the run's standard output, standard error and
  exit status, byte for byte. Iteration counts come from `PRINT`.
- **Controls.** The unpatched sources built by the tool (`rebuilt`), and a
  second run of the reference, are byte-identical to the reference on every
  case: the tool builds exactly what CMake builds, and the runs are
  deterministic.

### Cases

Experiments 1–5 run every structured case of the corpus: the five synthetic
cases, and the upstream test cases that run on a regular grid, from SWAN's
archives checked against their recorded SHA-256s. `inner` reads `inner.nst`
from the reference's run of `outer`. Experiment 6 runs the cases on meshes,
[listed there](#6-vertex-sweep-order-on-unstructured-meshes).

| Case | Grid points | Directions × frequencies | What it exercises | Iterations |
|---|---|---|---|---|
| `transect` | 81 × 1 (1-D) | 36 × 35 | default breaking, JONSWAP friction, DCTA triads | 8 |
| `transect-breaking-constant` | 81 × 1 (1-D) | 36 × 35 | `BREAKING CONSTANT` | 7 |
| `outer` | 21 × 13, rotated | 36 × 35 | SPEC2D boundaries, `NESTOUT` | 8 |
| `outer-wind` | 21 × 13, rotated | 36 × 35 | wind, DIA quadruplets, whitecapping | 12 |
| `inner` | 31 × 25, rotated | 36 × 35 | `BOUNDNEST1` | 10 |
| `a11refr` | 26 × 101 | 100 × 41 (sector) | refraction | 2 |
| `a21sho01` | 21 × 101 | 80 × 41 (sector) | shoaling, `NUM ACCUR` | 2 |
| `a21sho03` | 21 × 101 | 80 × 41 (sector) | shoaling over a step, `NUM ACCUR` | 2 |
| `a33curs` | 26 × 101 | 80 × 41 (sector) | slanting current | 2 |
| `ring` | 81 × 161 | 40 × 46 (sector) | ring current, QC scattering | 7 |
| `f31har01`–`04` | 99 × 89 | 36 × 32 | Haringvliet: wind, GEN3, breaking, friction, triads, quadruplets | 18, 18, 19, 16 |

## 1. Anti-diagonal sweep order

**Method.** `SWCOMP` runs each of the four sweeps row by row: for sweep 1,
`IY` from 2 to `MYC`, and within each row `IX` from 2 to `MXC`. Two patches
to the switched `swancom1.f`,
[`antidiagonal-forward.patch`](../tools/feasibility/antidiagonal-forward.patch)
and
[`antidiagonal-backward.patch`](../tools/feasibility/antidiagonal-backward.patch),
replace the two loops of every sweep with a loop over anti-diagonals, the
points with equal `(IX-IX1)/step + (IY-IY1)/step` in the sweep's own
direction, one diagonal after the next, on one thread. The forward patch
walks each diagonal in the order of its rows, the backward patch in reverse.
They differ in that one loop and change nothing else.

A third patch, [`trace-points.patch`](../tools/feasibility/trace-points.patch),
applied on top of each, writes `ITER`, `SWPDIR`, `IX` and `IY` as each point is
visited. On `transect`, `outer` and `inner` the traces show, for every sweep
of every iteration:

- each order visits exactly the points of the serial sweep, each once;
- every point comes after its upwind neighbours, including the second
  points of SORDUP's stencil;
- the walk is anti-diagonal. Sweep 1 of `outer` starts (2,2) (3,2) (4,2) … in
  serial order, (2,2) (3,2) (2,3) (4,2) (3,3) (2,4) … forwards and (2,2) (2,3)
  (3,2) (2,4) (3,3) (4,2) … backwards;
- the 1-D `transect` has one row, so its diagonals hold one point and every
  order is the serial one.

**Result.** Both orders are byte-identical to the reference on all 14 cases,
with the same iteration counts.

**Why.** At point (`IX`, `IY`), `SWOMPU` reads the action density of its
stencil only: `(IX+KSX, IY)` and `(IX, IY+KSY)` upwind, and for SORDUP, the
stationary default (`PROPSS = 2`), `(IX+2·KSX, IY)` and `(IX, IY+2·KSY)`.
Points 4 and 5, downwind, are read only for depth and currents, which do not
change during a sweep. No point of the stencil is ahead in one direction and
behind in the other, so every order that visits a point after its upwind
neighbours sees the same values. What else a point writes is either its own
(`AC2` and `COMPDA` at `KCGRD(1)`), or per-point scratch in module variables
that the point sets before reading ([section 4](#4-save-and-module-state)).

**For the CUDA design.** The wavefront schedule keeps parity on regular
grids: one anti-diagonal per step, and the points of a diagonal in any order,
in parallel, provided each keeps its own copy of the per-point scratch. Two
limits of this evidence:

- The corpus is stationary. The nonstationary default, S&L, reads `AC2`
  along the axes only, at up to three points upwind, the previous time
  level `AC1`, which no sweep changes, and its diagonal stencil points (10
  to 13) only for obstacle crossings, so the same argument holds, but this
  experiment does not verify a nonstationary case.
- The corpus has no obstacles, curvilinear or spherical grids, or grids that
  repeat in x (`KREPTX`). This experiment does not verify those configurations.

## 2. SWAN's OpenMP build

**Method.** The `openmp` variant compiles the same switched sources with
`-fopenmp`, which turns on their `!$` lines, links with `-fopenmp`, and runs
with `OMP_NUM_THREADS=2`. It links libgomp and runs on two threads.
SWAN's OpenMP build pipelines rows: `!$OMP DO SCHEDULE(STATIC,1)` deals the
rows of a sweep out to the threads in turn, and each point waits, on the lock
array `LLOCK`, for its upwind neighbour in the previous row.

**Result.** Byte-identical to serial on all 14 cases, with the same iteration
counts.

**Meaning.** A second parallel order, with real concurrency, gives the
same outputs. It also checks the list of module variables that SWAN itself
makes `THREADPRIVATE`, which is the per-point scratch found in section 4.
One part of SWAN's OpenMP build is not order-safe in general: `SACCUR`, the
`NUM ACCUR` convergence test, adds each thread's partial sums of `Hs` and
the mean frequency over its rows with `!$OMP ATOMIC`, which groups the
floating-point additions differently from serial. On `a21sho01` and
`a21sho03`, the two cases that use it, no output or iteration count
changed. The port must make those
sums in Fortran loop order on one thread, as the parity contract requires of every
reduction. `SWSTPC`, the default `STOPC` test, sums integers only.

## 3. Uninitialised memory

Without local zero-initialisation, the reference reads one unset variable on
the tested path, `KTETA`, whenever breaking is off, and it changes results: the `QB`
output quantity and, when the limiter is on, the spectra themselves. No
corpus output changes: the corpus cases with breaking off also have the
limiter off and write no `QB`, and the Hiyori cases have breaking on.

### The unset variable: `KTETA`

`SINTGRL` (`swancom1.f`) returns `KTETA`, the number of directional
partitions, through `INTENT(OUT)`, but only `BRKPAR` sets it, and `SINTGRL`
calls `BRKPAR` only when breaking is on (`ISURF > 0`). It then calls `FRABRE`
in every case, which computes `B = B / SQRT(KTETA)` and from `B` the
fraction of breakers `QB`. With breaking off, `KTETA` is whatever its slot in
`SWOMPU`'s stack frame holds. Memcheck reports exactly this, on every
corpus case with breaking off that it ran: `FRABRE`'s tests of `B`
(`swancom2.f:1749` and `1751`) depend on a value from a stack allocation in
`SWOMPU`.

With breaking off, `QB` reaches two places:

- the output quantity `QB`;
- the default limiter, `PHILIM`, which limits a point's change only while
  `QB < PNUMS(28)`, 1 by default.

The slot holds what SWAN's earlier calls left there, addresses among them,
so the result can change from one run to the next under address-space
randomisation. Usually it makes `QB` 1 at every point SWAN computes, and the
reference never limits; in 10 runs of each case below, in one directory, 4
and 3 runs gave another result. `BRKPAR` sets `KTETA = 1` when it ignores
directional spreading, which gives `QB = 0` here; the reference's result is
an accident of what the stack holds.

Two cases derived from the corpus show it. In each, `init-inf`, which
starts `KTETA` at infinity and so gives `QB = 0`, departs from the
reference, while `init-snan` and `init-zero`, which give `QB = 1` as the
stack usually does, match the reference's usual result byte for byte:

- **`outer-wind` with `OFF BREAKING`,** and `BLOCK 'COMPGRID' NOHEAD 'qb.dat'
  QB HSIGN` added. The reference usually reports `QB = 1` at all 252 wet
  points and takes 20 iterations; with `QB = 0` the limiter works and the
  run takes 11.
  Every output differs: at the first output point, `Hs` is 1.681 m in the
  reference and 1.639 m with the limiter working. The first divergence is
  in iteration 2, the first with the user's physics (iteration 1 is SWAN's
  first guess, without the limiter): `PRINT` reports `accuracy OK in
  33.34 %` instead of `31.75 %`.
- **`a11refr`** with `BLOCK 'COMPGRID' NOHEAD 'qb.dat' QB` added. The
  reference reports `QB = 1` at the 2,574 computed points. Nothing else
  changes, because the case has the limiter off.

### Looking for others

- **Memcheck** (Valgrind 3.22.0, `--track-origins=yes`) ran the reference on
  the small cases one at a time: `transect`, `transect-breaking-constant`,
  `outer`, `outer-wind`, `inner`, `a11refr`, `a21sho01` and `a21sho03`.
  Their outputs match the reference's byte for byte. It reported no invalid
  read or write, no unset heap value reaching a branch, an address or an
  output, and two unset stack values:
  - `KTETA`, in the three cases with breaking off;
  - in every case, the time string that `OCDTIM` builds for `DTSTTI`, whose
    characters 9 and 21 to 24 are never set. `DTSTTI`'s format reads
    characters 1 to 15; only libgfortran's `LEN_TRIM` of the whole string
    looks at the rest, so nothing changes.
- **Other initial values, without trapping.** Three variants start every
  local variable from given values instead of what memory held:
  `init-snan` (`-finit-real=snan -finit-integer=-999999`), `init-inf`
  (`-finit-real=inf -finit-integer=999999 -finit-logical=true
  -finit-character=120`) and `init-zero` (`-finit-local-zero`). All three
  are byte-identical to the reference on all 14 cases: no unset local
  variable changes a corpus output. These options reach local variables
  only, not allocated arrays; Memcheck covers those.
- **Trapping invalid operations** cannot run the corpus:
  - `-ffpe-trap=invalid` alone (`fpe-trap`) stops 12 of the 14 cases with
    `SIGFPE`. Two of the three places compute NaN from defined data, by
    design. `FAC3WW` (`swancom4.f:3694`, 9 cases) takes `K1**P` with
    `K = -1`, which SWAN sets at dry points, whose factors it never uses.
    `KSCIP1` (`swanser.f:694`, `a21sho01`) takes `SQRT(D/GRAV)` at dry
    points when `SWOEXA` computes the energy flux for `TRANSP` output; no NaN
    reaches an output file. The third, `FRABRE` (`swancom2.f:1744`,
    `a21sho03` and `ring`), is `0/0` from `KTETA`.
  - `-finit-real=snan -finit-integer=-999999
    -ffpe-trap=invalid` (`init-snan-trap`), stop all 14 cases at the first
    `CGRID` command: `INREAL` converts its caller's unset `FRLOW` with
    `DBLE(R)` before `INDBLE` replaces it with the command's value or the
    default. That read changes nothing, but the trap ends the run.

  The port must reproduce SWAN's NaNs without trapping, and give a defined
  value to what SWAN reads unset (`FRLOW` here, `KTETA` above).

### The reference's initial values

The reference is built with `-finit-local-zero`, so `KTETA` is zero on every
call, and the port starts it at zero too. The `init-zero` variant matches the
unpinned reference byte for byte on all 14 cases and both derived cases, so
no result changes; the reference only stops depending on the stack.

Without zero-initialisation, parity for runs with breaking off would rest
on an unrelated stack slot, which changes between runs and with any
compiler, flag or SWAN change.
Patching `SINTGRL` to set `KTETA = 1`, as `BRKPAR` does without directional
spreading, gives `QB = 0` and a working limiter, evidently SWAN's intent,
but departs from upstream 41.51.

**For the CUDA design.** Nothing here concerns the GPU in particular: the
port needs a defined `KTETA` on every path, zero, as above. No other unset
value changes a result on the tested path.

## 4. SAVE and module state

**Method.** Every program unit of the switched sources was parsed for its
`SAVE` and `DATA` statements, initialised declarations (which imply `SAVE`),
and assignments to module variables, then each candidate was read. The scope
is the 134 routines that the gcov build ran on the
synthetic and upstream cases listed above. The sweep is `SWCOMP`'s
point loop: `SWOMPU` and the 30 tested routines it calls, besides `STRACE`
and `MSGERR`. SWAN's own OpenMP declarations served as a cross-check.

**SAVE state.** The switched sources have 195 `SAVE` statements, 180 of them
only `SAVE IENT`.

| Class | What | Where |
|---|---|---|
| Trace counter | `IENT` in every routine: counts calls for `STRACE`, which prints only when tracing is on | all, including every routine of the sweep |
| Constant tables | `DATA` tables that are never assigned: `MONC`, `ABCUP`/`ABCLO`, `IVOTP`, `IUNT`, `IEXPT`, `TO_`/`FROM_`, `QUOTE`, `CRFORM`, `JUMPYEAR` | `DTSTTI`, `UPCASE`, `SWOEXA`, `SWPREP`, `SWREOQ`, `COPYCH`, `LEESEL`, `SWTABP`/`SWSPEC`, `DTSTTI` |
| Setup and I/O state | command reader (`NREP`; `SWREAD`'s `INCNUM`, `INCLEV`, `LOBST`, `LOGCOM`, `LWINDR`, `LWINDM`, `SWELLSET`, `WCAPSET`), files (`FOR`'s `IFUN`; `MSGERR`'s `IERR`, `IERRF`, `ERRFNM`), boundaries (`SWBCPT`'s cursor; `SWBOUN`'s `BNDDONE`; `RBFILE`'s `COUNT_IT`), output (`SWSPEC`'s `IVERF`) | set before or after the computation, never inside it |
| Reset on entry | `HSOBND`'s `HSRR`, assigned on every call before use | after the computation |

No `SAVE` variable carries state from one point of a sweep to the next.

**Module variables written during the sweep.** They are shared memory: a
parallel sweep must keep them per thread or per point. Most are set at the
point before the point reads them, so they carry nothing between points. Three
are not always: `SINTGRL` sets `ACTOT` only where the point has energy, and
`SIGM_WAM` only where `EDRKTOT` is positive too, and `SWGEOM` sets `COSLAT`
only at a stencil's grid points, not at its exception points. A point that
reads one it didn't set reads an earlier point's value: on a device, that of
the previous point its warp ran, not SWAN's previous point. `ACTOT` then only
reaches `AC2TOT`, which `SWOMPU` doesn't use. The CUDA backend refuses the runs
where the others can show (`unsupported()`): BKD breaking, whose `SSURF` reads
`SIGM_WAM`, with negative action densities, and SORDUP or S&L below DEPMIN -1
in spherical coordinates, which read `COSLAT` at exception points.

| Module | Variables | Set by |
|---|---|---|
| `SWCOMM3` | `IXCGRD`, `IYCGRD`, `KCGRD` (the stencil), `ICMAX` | `SWOMPU` |
| `SWCOMM3` | `COSLAT` | `SWGEOM` |
| `SWCOMM4` | `PROPSL` (the scheme at this point), `IPTST`, `TESTFL` | `SWOMPU` |
| `M_WCAP` | `ACTOT`, `EDRKTOT`, `EKTOT`, `ETOT1`, `ETOT2`, `ETOT4`, `KM01`, `KM_WAM`, `SIGM01`, `SIGM_10`, `SIGM_WAM` | `SINTGRL` |

These are exactly the tested variables that SWAN's OpenMP build declares
`THREADPRIVATE`; it adds `RDFSIN` and `CSETUP`, which these cases do not set
in the sweep, and `vs` for unstructured grids.
`SWCOMP`'s own work arrays, passed to `SWOMPU` (the propagation velocities,
`SWMATR`, `LSWMAT`, `KWAVE`, the DIA arrays, `WWINT` and the rest), are
per-point scratch too; the OpenMP build makes them `PRIVATE`.

**Module variables written outside the sweep.**

- Setup caches, written once before the first iteration and only read in the
  sweep: `FAC4WW`'s `MSC4MI`, `MSC4MA`, `MDC4MI`, `MDC4MA` and `AF11`;
  `FAC3WW`'s triad factors (`QTRI1`, `QTRI2`, `ISP`, `ISM`, `WISP`, `WISM`
  and their `1` forms); `SWCOMP`'s `COMPDA` and `SWMATR` column indices.
- Per-iteration settings, changed between iterations by `SWCOMP`'s master
  thread: the first-guess switches `IWIND`, `IWCAP`, `IQUAD` and `PNUMS(20)`,
  `PNUMS(30)` of iterations 1 and 2.

**Cross-point state.** Only these combine values from more than one point:

- integer counters, exact in any order: `INOCNT`/`INOCNV`, the points where
  the SIP solver did not converge; the wet-point and accuracy counts of
  `SWSTPC` and `SACCUR`;
- `SACCUR`'s floating-point sums `HSMN2` and `SMN2`, after the sweeps: one
  thread, Fortran order (section 2);
- `ISLMIN`, `NFLIM` and `NRSCAL`, per-point arrays summarised for test output
  after the sweeps.

**For the CUDA design.** The per-point state that `PointView` must hold is the 19 module variables above plus `SWCOMP`'s work arrays.
Everything else the sweep reads is either the point's own data, its upwind
neighbours' data, or set before the iteration. The trace counters change
nothing unless `TRACE` is on: `STRACE` then prints the first `ITRACE` calls
of each routine, and only then counts them in `IENT`.

## 5. `-O0` against `-O2`, and the oracle

The reference builds at `-O2` because, with glibc's math, `-O2` was
byte-identical to SWAN's own Makefile build on every case of the corpus, and
`-O0` was not. That holds on the synthetic corpus: the `O0` variant (the
reference's commands with `-O0` added) matches `-O2` byte for byte except on
`outer-wind`, whose `OP.sp2` and `inner.nst` differ in their last digits.
That is the case with wind and whitecapping, where
`KM_WAM = ( ETOT / EDRKTOT )**2.` calls `powf` at `-O0`.
The upstream cases add to it: the Haringvliet cases, which also have wind and
whitecapping, differ in the last digits of most outputs, with the same
iteration counts; the other upstream cases match. This experiment did not
trace the Haringvliet differences to their operation. GCC folds that `powf`
call to `x*x` from `-O1` on, and glibc's `powf` is not correctly rounded. The
math shim's is, so the call now equals `x*x`, yet `-O0` still differs from
`-O2` on `outer-wind` and the Haringvliet cases, for reasons not yet traced.
Neither result changes the decision to keep `-O2`, whose semantics the port
follows.

The oracle ([The oracle](DEVELOPING.md#the-oracle)) is byte-identical to the
reference on all nine cases of the corpus: every file each run leaves, its
standard output, standard error and exit status. Both executables were linked
from the `cpu-release` build's objects with the pinned clock, the oracle with
its `swancom1.f` object and hooks that do nothing. Its hooks only read, and
`oracle_tests` holds the port to it at every point of every sweep.

## 6. Vertex sweep order on unstructured meshes

Experiment 1 asked whether the GPU may sweep a regular grid one anti-diagonal
at a time. This one asks whether it may sweep a mesh in dependency levels,
every vertex of a level at once.

**How SWAN sweeps a mesh.** `SwanCompUnstruc` makes `nsweep` sweeps an
iteration, 3 or 4 by default (`SET NSWEEP` sets it), each over a sector of
directions; on a full circle, from the fourth iteration, one sweep over all
directions. `SwanVertlist` sets each sweep's order once per `COMPUTE`: the
vertex list, `vlist`, sorts the vertices by their distance along the sweep's
direction. The reference's sources come from `switch.pl -unix`, without
`-fixfront`, so they take SWAN 43.05's graph levels: walking the list, a
vertex's level is one more than the highest level of its neighbours earlier in
the list, and `flist` holds the vertices level by level, each level in list
order. The serial sweep visits `flist` in that order; SWAN's OpenMP build
visits each level's vertices in parallel.

**Method.** Patches to the switched `SwanVertlist.f90` change only `flist`,
once SWAN has made it, so that SWAN's own loop visits the vertices in another
order:

- [`vertex-reversed.patch`](../tools/feasibility/vertex-reversed.patch):
  each level in reverse;
- [`vertex-shuffled.patch`](../tools/feasibility/vertex-shuffled.patch):
  each level shuffled, by a Fisher–Yates shuffle with the minimal standard
  generator, seeded from `SWAN_VERTEX_SEED`; seeds 1, 2 and 3;
- [`vertex-topological.patch`](../tools/feasibility/vertex-topological.patch):
  a random order that keeps SWAN's order of every two vertices of a cell, and
  nothing else: each next vertex is drawn from those whose neighbours that
  SWAN visits first are all visited; seeds 1, 2 and 3;
- [`vertex-refined.patch`](../tools/feasibility/vertex-refined.patch):
  levels that keep that order, each shuffled. Walking `flist`, a vertex's
  level is one more than the highest level of the vertices it shares a cell
  with that come earlier; seeds 1, 2 and 3;
- [`vertex-vlist.patch`](../tools/feasibility/vertex-vlist.patch): the
  list's order, without levels, which the `-fixfront` build runs on one
  thread.

The `openmp` variant runs SWAN's OpenMP build with two threads.
[`trace-vertices.patch`](../tools/feasibility/trace-vertices.patch), on top
of each, writes the mesh once and then each vertex as `SwanCompUnstruc`
visits it. [`tools/vertex_orders.py`](../tools/vertex_orders.py) reads the
traces: it describes the reference's levels, and checks that each order
visits every vertex once in each sweep and which pairs of neighbours, two
vertices of one cell, it visits in another order than the reference.

The cases are SWAN's three upstream cases on meshes and six small meshes
that `tests/corpus/unstructured.py` writes into `tests/corpus/unstructured/`.
Each small mesh is a 30 × 20 grid of 100 m squares, its vertices moved at
random and each square cut along a random diagonal, over a beach sloping from
20 m to 2 m with a bar, where a few vertices are dry.

| Case | Vertices, cells | Directions × frequencies | What it exercises | Iterations |
|---|---|---|---|---|
| `a21sho02` | 2,612, 4,782 | 80 × 41 (sector) | shoaling on a sloping beach | 2 |
| `a21sho04` | 2,612, 4,782 | 80 × 41 (sector) | shoaling over a step | 2 |
| `f32har01` | 5,961, 11,489 | 36 × 32 | Haringvliet: wind, GEN3, breaking, friction, triads, quadruplets | 15 |
| `wind` | 651, 1,200 | 36 × 25 | wind, `GEN3 WESTH`, quadruplets, breaking, friction, triads | 14 |
| `current` | 651, 1,200 | 36 × 25 | an eddy: refraction, frequency shifting, the SIP solver, `NUM ACCUR` | 8 |
| `island` | 622, 1,120 | 36 × 25 | an island, a bay, a dry shoal, waves on two sides, wind, `SET SORT 57` | 8 |
| `crest` | 651, 1,200 | 36 × 25 | `SET NSWEEP 1`: one sweep over all directions each iteration | 10 |
| `nonstationary` | 651, 1,200 | 36 × 25 | 12 time steps of up to 3 iterations, wind | 32 |
| `obstacle` | 651, 1,200 | 36 × 25 | an obstacle that transmits and reflects | 9 |

**Result.** The controls, `rebuilt` and a second run of the reference, are
byte-identical to the reference on all nine cases. So are both orders that
keep SWAN's order of every two neighbours, with each of the three seeds:
`vertex-topological` and `vertex-refined`. Every other order changes the
seven cases on a full circle, and leaves the two on a sector of directions,
`a21sho02` and `a21sho04`, as they are. Each entry is the iteration count of
a run that differs from the reference, or "same" for one that is
byte-identical:

| Case | Reference | Levels reversed | Shuffled, 3 seeds | List order | OpenMP, 2 threads | Topological, 3 seeds | Refined levels, 3 seeds |
|---|---|---|---|---|---|---|---|
| `f32har01` | 15 | 15, differs | 15, 15, 15, differ | 15, differs | 15, differs | same | same |
| `wind` | 14 | 17 | 14 (differs), 16, 15 | 13 | 15 | same | same |
| `current` | 8 | 15 | 11, 12, 10 | 7 | 9 | same | same |
| `island` | 8 | 10 | 10, 8 and 8 (differ) | 8, differs | 8, differs | same | same |
| `crest` | 10 | 13 | 10 and 10 (differ), 12 | 9 | 10, differs | same | same |
| `nonstationary` | 32 | 32, differs | 32, differ | 32, differs | 32, differs | same | same |
| `obstacle` | 9 | 11 | 11, 9 (differs), 10 | 7 | 10 | same | same |
| `a21sho02`, `a21sho04` | 2 | same | same | same | same | same | same |

Where an order differs, its block output differs in every case, and in most
cases so do its tables and spectra and the accuracy that `PRINT` reports from
one of iterations 2 to 7 on. The traces show that each order visits every
vertex once in each sweep, and what it changes:

| Order | Visits moved, over all cases | Neighbour pairs visited in another order, per case |
|---|---|---|
| Levels reversed | 95% | 160 to 1,792 |
| Shuffled, seed 1 | 89% | 70 to 928 |
| List order | 99% | 56 to 564 |
| Topological, seed 1 | 98% | none |
| Refined levels, seed 1 | 91% | none |

Where an order changes the iteration count, the counts cover the sweeps both
runs make.

**Why.** At a vertex, the update reads the action density only at the vertex
and at the other two vertices of each of its cells (`SwanTranspX`, `SPREDT`;
with obstacles also the wave height, in `SWTRCF`), and writes only the
vertex's own action density and `COMPDA` values. Two orders that visit every
two vertices of a cell alike therefore read the same values. Nothing else that
vertices share depends on the order:

- **Per-vertex scratch**, set at a vertex before it is read: `IPTST`,
  `TESTFL`, `vs` and `KCGRD` (the stencil), `COSLAT`, and `SINTGRL`'s and
  `SOURCE`'s `M_WCAP` variables and `RDFSIN`, which SWAN's OpenMP build
  makes `THREADPRIVATE`, and `SwanCompUnstruc`'s work arrays, which it makes
  `PRIVATE`. The routines that only meshes use keep no `SAVE` state but their
  trace counters, and write no module variable.
- **Per-vertex arrays**, written and read at their own vertex only:
  `vert(:)%updated`, which makes `SOURCE` compute the quadruplets and the
  Ursell number at a vertex's first cell of an iteration; `memnl4`, `membrg`,
  `memqcm`, `memsina`, `memsinb` and `memqcb`, which keep such terms for its
  other cells; `islmin`, `nflim`, `nrscal`, `urmstop`; and the columns of
  `COMPDA`, `ADDDIS`'s sums among them.
- **Locals carried from one vertex to the next** are set again before use:
  `SwanGradDepthorK` and `SwanGradVel` zero their gradients before they
  return early at boundary vertices, `SINTGRL` runs at every vertex before
  the sources, `WINDP1`'s inputs `ufric` and `fpm` are reset, and both
  obstacle links of a cell are always among its faces. `kteta` stays zero with
  breaking off, as in [experiment 3](#3-uninitialised-memory).
- **Sums.** `SWACC` keeps maxima with a strict `>`, which no order changes,
  and no input reaches it: `PNUMS(21)` is only ever 0 or 1. `SWSIP`'s count
  of vertices where it does not converge is an integer. `SwanConvAccur` sums
  the wave height and the mean period over all vertices in index order, and
  each vertex's moments in spectral order; `SwanConvStopc` sums only within a
  vertex. Both count vertices in a `REAL`, exactly, and run after the sweeps,
  so the sweep's order changes neither.

SWAN's levels do not keep the order of every two neighbours, though its
comment says that "each level contains vertices that are independent by
construction". A vertex's level looks at only one of the other two vertices of
each cell, the first counterclockwise (`vu(1)`). Cells run counterclockwise,
since `SwanGridFace` refuses others, so an interior vertex sees every
neighbour that way, but a boundary vertex never sees the neighbour across the
last boundary edge of its fan of cells. When that neighbour comes earlier in
the list, the boundary vertex can share its level or take a lower one:

| SWAN's levels | `f32har01` | `a21sho02` | The six small meshes |
|---|---|---|---|
| Levels, by sweep direction | 316, 406, 418 | 54, 798, 58, 810 | 70 to 103 |
| Neighbour pairs in one level | 51, 76, 52, all on the boundary | 43, 11, 95, 0, all on the boundary | 10 to 33, all on the boundary |
| Neighbour pairs in another order than the list | 31, 30, 3 | 35, 9, 1, 0 | 0 to 9 |

A boundary vertex reads its missed neighbour like any other, so reversing or
shuffling a level that holds both changes whether it reads the neighbour's new
values or its old ones, and SWAN's OpenMP build races on the same pairs. The
pairs in another order than the list are why the list's order, the serial
`-fixfront` build, differs too. On `a21sho02` and `a21sho04`, whose
directions span 80° to 100°, reordering the same pairs changes no output.

**For the CUDA design.** The GPU can sweep a mesh in dependency levels and
keep parity, with these levels and conditions:

- **Levels.** Make SWAN's order exactly as the reference does: `SwanVertlist`'s
  sort, its levels from `vu(1)` alone, and `flist`. Then derive the refined
  levels: walking `flist`, a vertex's level is one more than the highest level
  of the vertices it shares a cell with that come earlier. Run a level's
  vertices in parallel and the levels in turn. `vertex-refined` runs this
  schedule, and `vertex-topological` shows that any order keeping neighbours'
  order would do. Neither SWAN's own levels nor the list's order may stand in
  for it. Recompute the levels whenever `SwanVertlist` runs, once per
  `COMPUTE`.
- **Width.** The refined levels number only slightly more than SWAN's:
  329, 408 and 419 for `f32har01`, 54, 808, 59 and 810 for `a21sho02`, at
  most 11 more on the small meshes. A level holds 14 to 18 vertices on
  average on `f32har01`, and 3 to 48 on `a21sho02` by direction, so a step's
  parallel work is mostly within each vertex: its bins, as on regular grids.
- **State.** Keep the per-vertex scratch above per vertex; the per-vertex
  arrays need nothing more. Count `SWSIP`'s failures as an integer in any
  order, and make `SwanConvAccur`'s and `SwanConvStopc`'s sums after the
  sweeps, in Fortran order on one thread, as the parity contract requires.
- **Output written in visit order.** Test points and `TEST` levels, `TRACE`,
  `SWSIP`'s report of each vertex where it does not converge (`NUM ...
  SIGIMPL` with `outp` 1 or more, and the `ERRPTS` file), and `SWTRCF`'s
  error for an obstacle whose Kt² + Kr² exceeds 1 write as SWAN visits
  vertices. The GPU must write them in SWAN's order, for example kept per
  vertex and written in `flist` order after each sweep, or refuse them, as it
  already refuses test points, `TEST` levels from 10, `TRACE` and the
  `ERRPTS` file.

The evidence has limits. No case has spherical coordinates, diffraction, the
quasi-coherent model, Bragg scattering, vegetation, mud or sea ice on a mesh.
Their terms are made before the sweep (`SwanDiffPar`), per vertex
(`COSLAT`, `memqcm`, `membrg`), or from fields that a sweep does not change,
so the argument above covers them, but this experiment does not verify
those configurations.

## Reproducing

Configure `build/cpu/debug` with the reference and build `swan-ref`, as
[Reference SWAN](DEVELOPING.md#reference-swan) describes. Then build and run
each variant and compare it with the reference. `TESTCASES` is a directory
with SWAN's test-case archives:

```bash
sv() { python3 tools/bootstrap.py run --component reference -- python3 tools/swan_variant.py "$@"; }
sv build reference
sv run reference --testcases "$TESTCASES"
for variant in rebuilt antidiagonal-forward antidiagonal-backward openmp \
               fpe-trap init-snan-trap init-snan init-inf init-zero O0; do
  sv build "$variant"
  sv run "$variant" --testcases "$TESTCASES"
  sv compare reference "$variant"
done
for variant in trace-serial trace-antidiagonal-forward trace-antidiagonal-backward; do
  sv build "$variant"
  sv run "$variant" --cases transect outer inner
done
sv run reference --label memcheck --valgrind --testcases "$TESTCASES" \
  --cases transect transect-breaking-constant outer outer-wind inner a11refr a21sho01 a21sho03
```

On a shared host, run each `build` under the build lock. Builds go to
`build/feasibility/<variant>/` and runs to
`build/feasibility/runs/<label>/<case>/`. A build takes about 2 minutes on
two cores, and the corpus about 4 minutes with the reference. The traces are
each run's `.stderr`: `sort` makes the three alike, and `head` shows the
order.

Experiment 6 runs the cases on meshes, with three seeds for the random
orders, then the traces, which `tools/vertex_orders.py` checks:

```bash
M="a21sho02 a21sho04 f32har01 wind current island crest nonstationary obstacle"
sv run reference --label reference-again --cases $M --testcases "$TESTCASES"
sv compare reference reference-again --cases $M
for variant in vertex-reversed vertex-vlist; do
  sv build "$variant"
  sv run "$variant" --cases $M --testcases "$TESTCASES"
  sv compare reference "$variant" --cases $M
done
for variant in vertex-shuffled vertex-topological vertex-refined; do
  sv build "$variant"
  for seed in 1 2 3; do
    sv run "$variant" --label "$variant-$seed" --env SWAN_VERTEX_SEED=$seed \
      --cases $M --testcases "$TESTCASES"
    sv compare reference "$variant-$seed" --cases $M
  done
done
sv run openmp --label openmp-2 --cases $M --testcases "$TESTCASES"
sv compare reference openmp-2 --cases $M
vo() { python3 tools/bootstrap.py run -- python3 tools/vertex_orders.py "$@"; }
orders="reversed shuffled topological refined vlist"
for variant in trace-vertices $(printf 'trace-vertex-%s ' $orders); do
  sv build "$variant"
  sv run "$variant" --env SWAN_VERTEX_SEED=1 --cases $M --testcases "$TESTCASES"
done
vo levels trace-vertices --cases $M
for order in $orders; do vo compare trace-vertices "trace-vertex-$order" --cases $M; done
```

A build takes about 30 seconds on two cores, and the nine cases a minute.
`f32har01` takes most of it; the small meshes take seconds each.

The two cases derived for `KTETA` are not in the corpus. Copy
`tests/corpus/synthetic/outer-wind`, replace its `BREAKING` line with
`OFF BREAKING`, and add `BLOCK 'COMPGRID' NOHEAD 'qb.dat' QB HSIGN` before
`COMPUTE`; or copy the reference's `a11refr` run inputs and add `BLOCK
'COMPGRID' NOHEAD 'qb.dat' QB`. Run `build/feasibility/<variant>/swan.exe` in
a copy of the directory for each of `reference`, `init-snan`, `init-inf` and
`init-zero`.

The oracle against the reference (section 5) links both executables from a
`cpu-release` build with the reference, on the pinned clock, the oracle with
its own `swancom1.f` object and hooks that do nothing:

```bash
B=build/cpu/cpu-release
cmake --build "$B" --target swan-ref swan_oracle
gcc -O2 -c tools/feasibility/pinned_clock.c -o pinned_clock.o
printf 'void bcuda_oracle_%s_(void) {}\n' point sweep iteration > hooks.c
gcc -O2 -c hooks.c -o hooks.o
link() {
  out=$1; shift
  g++ "$@" "$B/libswan_ref.a" "$B/src/mathlib/libbarracuda_libm.a" \
    "$B/src/mathlib/libbarracuda_mathlib.a" -lgfortran -lquadmath \
    -Wl,--wrap=_gfortran_date_and_time pinned_clock.o -o "$out"
}
link swan-ref "$B/CMakeFiles/swan-ref.dir/swan/swanprog.f.o"
link swan-oracle "$B/CMakeFiles/swan-ref.dir/swan/swanprog.f.o" \
  "$B/CMakeFiles/swan_oracle.dir/swan/oracle/swancom1.f.o" hooks.o
```

Run each executable in its own copy of each case of `tests/corpus/`, with
`inner.nst` from its own run of `outer`, and compare the two directories with
`diff -r`.
