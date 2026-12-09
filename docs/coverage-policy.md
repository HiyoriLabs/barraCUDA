# Coverage policy

A ported routine that no test runs is a routine whose parity nobody has
checked, so coverage gates are part of the parity contract. Preserve every
floor and measured scope. Never lower a floor, narrow what is measured, or add
an exclusion to make a check pass.

## Gates

| Gate | Measured code | Where it runs | Floors |
|---|---|---|---|
| `cpu` | All C++ outside `backend/cuda`, including the shared `__host__ __device__` numerics compiled for the host | GitHub-hosted CI | 95% line, 95% function |
| `cuda` | Host code in `backend/cuda`: scheduling, memory and launches. Not the host shadows of device code: every function declared `__global__`, or `__device__` without `__host__`, is left out with its lines, by its declaration, and listed. Nor a file that the build compiles for the device alone, by its compile commands, also listed | The GPU runner, or an approved GPU host | 95% line, 95% function |
| `python` | Tooling and harness code in `tools/` | GitHub-hosted CI | 95% line |

The `cpu` gate also has a branch floor. It is set from the first full CI run
and only ratchets up.

- gcov cannot see inside device code. Kernels therefore stay thin wrappers
  around `__host__ __device__` functions, which the `cpu` gate measures.
  What gcov does see of device code are its shadows on the host: nvcc's host
  pass gives each `__global__` function a wrapper, which runs only when host
  code launches the kernel with `<<<>>>`, and each `__device__` function a
  stub, which never runs. They are device code, so the `cuda` gate leaves
  them out by their declarations, never by a list of names, and prints each
  one. A file that the build compiles for the device alone, such as a device
  image's kernels, has no host code at all: the build's compile commands
  write only device code for it, and the `cuda` gate lists it apart instead
  of expecting it in its report. A file that nothing compiles is still
  expected.
- The `cpu` gate measures its unit, integration and differential tests
  together: the differential tests are what runs
  the ported routines. The `cuda` gate measures its unit, integration and
  `gpu` tests together: only the `gpu` tests run a device, so only they run
  the launches, device memory and scheduling that it measures. The `python`
  gate measures its unit and integration tests together. The floors apply to
  the combined result. When you report coverage for a change, give each
  suite separately.
- An inventory check fails when an eligible source file is missing from its
  gate's report. A file that nothing compiles or imports counts as uncovered;
  it never silently drops out.
- Tests are measured but do not count towards a gate.

## Changing floors

Floors only go up, and only as a deliberate maintenance change. Base a new
floor on comparable full-scope results from CI's pinned toolchain, not on a
local run, and round it down. Change every place that enforces the floor in
the same commit.
