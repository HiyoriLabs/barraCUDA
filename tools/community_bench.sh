#!/usr/bin/env bash
# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Benchmarks BarraCUDA on this machine's NVIDIA GPU against the reference SWAN,
# and offers to submit the result. From a clone of the repository:
#
#     tools/community_bench.sh
#
# It checks the machine first and stops with what to fix: Linux on x86-64,
# NVIDIA's driver R580 or newer, a GPU of compute capability 7.5 (Turing) or
# newer, Docker with the NVIDIA Container Toolkit, the memory and, before the
# first run, the disk space. Everything else runs in the toolchain container
# (.devcontainer/Dockerfile), as root, on a checkout of this clone's commit in
# the Docker volume barracuda-benchmark, which keeps the builds for the next
# run: tools/community_bench.py builds, measures and writes the results, which
# this script copies to benchmark-results/. Nothing in the container writes to
# the clone, so any user can run it. On Windows, run community_bench.ps1.
set -euo pipefail

readonly repository=HiyoriLabs/barraCUDA
readonly image=barracuda-toolchain
readonly volume=barracuda-benchmark
readonly container=barracuda-benchmark
# What CUDA 13 needs, and the memory and disk space that the builds and runs
# need (docs/DEVELOPING.md, "The community benchmark").
readonly min_driver=580 min_capability=75 min_memory_mib=7500 min_disk_gib=10

fail() {
  printf 'community_bench: %s\n' "$1" >&2
  shift
  [ $# -eq 0 ] || printf '  %s\n' "$@" >&2
  exit 1
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

[ "$(uname -s)" = Linux ] ||
  fail "This script runs on Linux. On Windows, run tools\\community_bench.ps1 in PowerShell."
[ "$(uname -m)" = x86_64 ] || fail "The benchmark needs an x86-64 machine; this one is $(uname -m)."
{ gitdir=$(git rev-parse --git-common-dir 2>/dev/null) && gitdir=$(cd "$gitdir" && pwd); } ||
  fail "Run this in a clone of the repository: git clone https://github.com/$repository.git"
commit=$(git rev-parse HEAD)

command -v nvidia-smi >/dev/null ||
  fail "nvidia-smi is missing: install NVIDIA's driver, R$min_driver or newer." \
    "https://www.nvidia.com/drivers/"
gpus=$(nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv,noheader 2>&1) ||
  fail "nvidia-smi finds no NVIDIA GPU. It said:" "$gpus"
gpu=
while IFS=, read -r index name capability driver; do
  driver=${driver// /}
  [ "${driver%%.*}" -ge "$min_driver" ] 2>/dev/null ||
    fail "NVIDIA's driver here is $driver; the benchmark needs R$min_driver or newer (CUDA 13)." \
      "Update it: https://www.nvidia.com/drivers/"
  capability=${capability// /}
  capability=${capability/./}
  if [ -z "$gpu" ] && [[ $capability =~ ^[0-9]+$ ]] && [ "$capability" -ge "$min_capability" ]; then
    gpu=${index// /}
    gpu_name=${name# }
  fi
done <<<"$gpus"
[ -n "$gpu" ] ||
  fail "No GPU here has compute capability 7.5 (Turing) or newer, which CUDA 13 needs:" "$gpus"
echo "Benchmarking GPU $gpu, $gpu_name."
echo "First run: about 15 minutes plus downloads; later runs reuse builds."

command -v docker >/dev/null ||
  fail "Docker is missing. Install Docker Engine: https://docs.docker.com/engine/install/"
if ! said=$(docker info --format '{{.ServerVersion}}' 2>&1); then
  case $said in
    *"permission denied"*)
      fail "Your user can't use Docker. Add it to the docker group, then log out and in again:" \
        'sudo usermod -aG docker "$USER"' ;;
    *) fail "Docker isn't running. Start it: sudo systemctl start docker. Docker said:" "$said" ;;
  esac
fi
memory_mib=$(($(getconf _PHYS_PAGES) / 1024 * $(getconf PAGE_SIZE) / 1024))
[ "$memory_mib" -ge "$min_memory_mib" ] ||
  fail "The benchmark needs 8 GB of memory; this machine has $((memory_mib / 1024)) GiB."
if ! docker volume inspect "$volume" >/dev/null 2>&1; then
  docker_root=$(docker info --format '{{.DockerRootDir}}')
  free_gib=$(df -Pk "$docker_root" 2>/dev/null | awk 'NR == 2 { print int($4 / 1048576) }') ||
    free_gib=
  if [ -n "$free_gib" ] && [ "$free_gib" -lt "$min_disk_gib" ]; then
    fail "The first run needs $min_disk_gib GB of disk space where Docker keeps its data" \
      "($docker_root); it has $free_gib GiB free."
  fi
fi
out=benchmark-results/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
echo "Checking container GPU access and downloading the base image..."
base=$(sed -n 's/^FROM //p' .devcontainer/Dockerfile)
docker pull --quiet "$base" >/dev/null || fail "Docker can't pull $base. Check the network."
said=$(docker run --rm --gpus all "$base" nvidia-smi -L 2>&1) ||
  fail "Docker can't give containers the GPU. Install the NVIDIA Container Toolkit, then restart Docker:" \
    "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html" \
    "Docker said: $said"

echo "Building the toolchain image (first run may take several minutes; log: $out/setup.log)..."
docker build --file .devcontainer/Dockerfile --tag "$image" . >"$out/setup.log" 2>&1 ||
  fail "The toolchain image didn't build. See $out/setup.log."
echo "Toolchain image ready."
if [ "$(docker container inspect --format '{{.State.Running}}' "$container" 2>/dev/null)" = true ]; then
  fail "A benchmark is already running, in the container $container." \
    "Wait for it to end, or stop it: docker rm -f $container"
fi
docker rm --force "$container" >/dev/null 2>&1 || true
docker volume create "$volume" >/dev/null
echo "Checking out $commit in the Docker volume $volume..."
in_volume=(docker run --rm --user 0:0 --volume "$gitdir:/src.git:ro" --volume "$volume:/work" "$image")
# Git refuses to read another user's repository, and the clone isn't root's.
# The fetch's own -c doesn't reach the upload-pack that reads it.
{
  "${in_volume[@]}" git init --quiet /work/barraCUDA &&
    "${in_volume[@]}" git -C /work/barraCUDA fetch --quiet --depth 1 \
      --upload-pack 'git -c safe.directory=/src.git upload-pack' /src.git "$commit" &&
    "${in_volume[@]}" git -C /work/barraCUDA checkout --quiet --force --detach FETCH_HEAD
} || fail "Checking out $commit in the volume failed; git's message is above."

os_name=$(. /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-}") || os_name=
profile=$(powerprofilesctl get 2>/dev/null || cat /sys/firmware/acpi/platform_profile 2>/dev/null) ||
  profile=
# A quarter of the memory stays free, so that the builds can't freeze the machine.
cap=$((memory_mib * 3 / 4))m
trap 'docker rm --force "$container" >/dev/null 2>&1 || true' EXIT
status=0
# The container sees only the chosen GPU, as its GPU 0. Given every GPU and
# CUDA_VISIBLE_DEVICES, the MPS server would number the chosen one 0, and
# the parallel simulations, still asking for its index, would find no GPU.
docker run --name "$container" --init --gpus "\"device=$gpu\"" --user 0:0 \
  --memory "$cap" --memory-swap "$cap" --env PYTHONUNBUFFERED=1 --env BARRACUDA_BENCH_GPU=0 \
  --env BARRACUDA_BENCH_OS="$os_name" --env BARRACUDA_POWER_PROFILE="$profile" \
  --volume "$volume:/work" --workdir /work/barraCUDA \
  "$image" python3 tools/community_bench.py run --out /results || status=$?
copied=0
docker cp "$container:/results/." "$out" >>"$out/setup.log" 2>&1 || copied=$?
if [ "$copied" -ne 0 ]; then
  trap - EXIT
  fail "Couldn't copy benchmark results (status $copied). The stopped container was kept." \
    "Retry: docker cp $container:/results/. $out" \
    "Details: $out/setup.log"
fi
docker rm --force "$container" >/dev/null 2>&1 || true
trap - EXIT
if [ ! -s "$out/summary.md" ]; then
  [ ! -s "$out/build.log" ] || echo "The builds' output is in $out/build.log." >&2
  if [ "$status" -ne 0 ]; then
    echo "community_bench: The benchmark stopped (status $status) before its results." >&2
    exit "$status"
  fi
  fail "The benchmark stopped (status $status) before its results."
fi

echo
echo "================================================================"
if [ -s "$out/completion.txt" ]; then
  cat "$out/completion.txt"
else
  cat "$out/summary.md"
fi
[ "$status" -eq 0 ] || echo "Benchmark process exited with status $status; this run did not succeed."
echo
echo "Results and logs: $out/"
submitted=false
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  echo
  answer=
  read -r -p "Submit this benchmark now with gh, as your GitHub account? [y/N] " answer || true
  case $answer in
    [Yy]*)
      issue=$(gh issue create --repo "$repository" --label benchmark \
        --title "$(cat "$out/issue-title.txt")" --body-file "$out/issue.md") ||
        fail "gh couldn't file the issue. Use $out/issue-url.txt to submit in your browser."
      echo "SUBMITTED: $issue"
      echo "Next step: none. Your benchmark issue has been filed."
      submitted=true ;;
  esac
fi
if [ "$submitted" = false ]; then
  echo
  if [ -s "$out/submit.html" ]; then
    echo "NEXT STEP: Open $root/$out/submit.html in your browser."
    echo "Click 'Open pre-filled GitHub issue', check the fields, then click 'Submit new issue'."
  else
    echo "NEXT STEP: Open the GitHub link saved in $out/issue-url.txt."
  fi
  echo "Remote/headless machine: copy the link with: cat $out/issue-url.txt"
  echo "Nothing was sent. You can submit later; the files and cached builds stay saved."
fi
if [ "$status" -eq 0 ]; then
  echo "FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed."
else
  echo "FINAL STATUS: BENCHMARK FAILED. See $out/summary.md for details."
fi
echo "================================================================"
exit "$status"
