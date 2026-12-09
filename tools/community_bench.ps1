# BarraCUDA
# Copyright (C) 2026 Chris Guagliano (Hiyori Labs)
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Benchmarks BarraCUDA on this PC's NVIDIA GPU against the reference SWAN, and
# offers to submit the result. From a clone of the repository, in PowerShell:
#
#     powershell -ExecutionPolicy Bypass -File tools\community_bench.ps1
#
# It needs Windows 10 21H2 or Windows 11 on x86-64, NVIDIA's Windows driver
# R580 or newer, a GPU of compute capability 7.5 (Turing) or newer, and Docker
# Desktop with its WSL 2 engine, which runs the same toolchain container as
# tools/community_bench.sh does on Linux. It checks those, the memory that WSL
# gives Docker and, before the first run, the disk space, and stops with what
# to fix. A native Windows build can't keep the parity contract: nvcc on
# Windows takes only MSVC, and parity needs g++-13 and gfortran-13.
#
# The benchmark runs on a checkout of this clone's commit in the Docker volume
# barracuda-benchmark, made from the clone's .git inside the container: never
# on the Windows drive, which is slow, and never through Git's line-ending
# conversion, which would break the inputs and the scripts. The volume keeps
# the builds for the next run. The results land in benchmark-results\.

#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

$Repository = 'HiyoriLabs/barraCUDA'
$Image = 'barracuda-toolchain'
$Volume = 'barracuda-benchmark'
$Container = 'barracuda-benchmark'
# What WSL's GPU and CUDA 13 need, and the memory and disk space that the
# builds and runs need (docs/DEVELOPING.md, "The community benchmark").
$MinBuild = 19044
$MinDriver = 580
$MinCapability = 75
$MinMemoryMiB = 7500
$MinDiskGiB = 10

function Fail {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Message)
    throw ($Message -join "`n  ")
}

# Runs a program and returns its exit status and its output, stderr included,
# without Windows PowerShell's turning each line of stderr into an error.
function Invoke-Native {
    param([string]$File, [string[]]$Arguments)
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $File @Arguments 2>&1 | ForEach-Object { "$_" }
        [pscustomobject]@{ Status = $LASTEXITCODE; Output = (@($output) -join "`n").Trim() }
    } finally {
        $ErrorActionPreference = $saved
    }
}

# What the container can't see of Windows: the operating system, the PC's
# processor and memory rather than WSL's virtual machine's, its power, and the
# space free where Docker Desktop keeps its data.
function Get-WindowsFacts {
    $os = Get-CimInstance Win32_OperatingSystem
    $current = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
    $release = if ($current.PSObject.Properties['DisplayVersion']) { " $($current.DisplayVersion)" } else { '' }
    $processors = @(Get-CimInstance Win32_Processor)
    $batteries = @(Get-CimInstance Win32_Battery)
    $scheme = (powercfg /getactivescheme) -join ' '
    $drive = (Split-Path -Qualifier $env:LOCALAPPDATA).TrimEnd(':')
    @{
        Architecture = $env:PROCESSOR_ARCHITECTURE
        Build = [int]$os.BuildNumber
        Os = "$($os.Caption)$release (build $($os.BuildNumber))"
        Cores = ($processors | Measure-Object -Property NumberOfCores -Sum).Sum
        Threads = ($processors | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
        Memory = [int64](Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
        # Win32_Battery's status 1 is discharging; a PC without one is on mains.
        Ac = if ($batteries.Count -eq 0) { '' } elseif (@($batteries | Where-Object { $_.BatteryStatus -eq 1 }).Count) { '0' } else { '1' }
        Profile = if ($scheme -match '\(([^)]+)\)\s*$') { $Matches[1] } else { '' }
        Drive = "${drive}:"
        DiskFree = (Get-PSDrive -Name $drive).Free
    }
}

function Assert-Windows($Facts) {
    if ($Facts.Architecture -ne 'AMD64') {
        Fail "The benchmark needs an x86-64 PC; this one is $($Facts.Architecture)."
    }
    if ($Facts.Build -lt $MinBuild) {
        Fail "WSL 2 reaches the GPU from Windows 10 21H2 (build $MinBuild) or Windows 11; this is build $($Facts.Build). Update Windows."
    }
}

# The first GPU, in nvidia-smi's order, that CUDA 13 runs on.
function Select-Gpu {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        Fail "nvidia-smi is missing: install NVIDIA's Windows driver, R$MinDriver or newer." 'https://www.nvidia.com/drivers/'
    }
    $query = Invoke-Native nvidia-smi @('--query-gpu=index,name,compute_cap,driver_version', '--format=csv,noheader')
    if ($query.Status -ne 0 -or -not $query.Output) {
        Fail 'nvidia-smi finds no NVIDIA GPU. It said:' $query.Output
    }
    $chosen = $null
    foreach ($line in $query.Output -split "`n") {
        $index, $name, $capability, $driver = @($line -split ',' | ForEach-Object { $_.Trim() })
        $major = 0
        if (-not [int]::TryParse(($driver -split '\.')[0], [ref]$major) -or $major -lt $MinDriver) {
            Fail "NVIDIA's driver here is $driver; the benchmark needs R$MinDriver or newer (CUDA 13)." 'Update it: https://www.nvidia.com/drivers/'
        }
        $level = 0
        if (-not $chosen -and [int]::TryParse($capability.Replace('.', ''), [ref]$level) -and $level -ge $MinCapability) {
            $chosen = [pscustomobject]@{ Index = $index; Name = $name }
        }
    }
    if (-not $chosen) {
        Fail 'No GPU here has compute capability 7.5 (Turing) or newer, which CUDA 13 needs:' $query.Output
    }
    $chosen
}

function Assert-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Fail 'Docker is missing. Install Docker Desktop, with its WSL 2 engine:' 'https://docs.docker.com/desktop/setup/install/windows-install/'
    }
    $info = Invoke-Native docker @('info', '--format', '{{.OSType}}|{{.KernelVersion}}|{{.MemTotal}}')
    if ($info.Status -ne 0) {
        Fail "Docker isn't running: start Docker Desktop. Docker said:" $info.Output
    }
    $os, $kernel, $memory = $info.Output -split '\|'
    if ($os -ne 'linux') {
        Fail 'Docker Desktop runs Windows containers: switch it to Linux containers, from its icon in the notification area.'
    }
    if ($kernel -notmatch 'microsoft') {
        Fail 'Docker Desktop must use its WSL 2 engine, which alone reaches the GPU:' 'Settings > General > Use the WSL 2 based engine.'
    }
    $mib = [int64]$memory / 1MB
    if ($mib -lt $MinMemoryMiB) {
        Fail "WSL 2 gives Docker $([math]::Round($mib / 1024, 1)) GiB of memory; the benchmark needs 8 GB." "Raise it with memory=12GB under [wsl2] in $env:USERPROFILE\.wslconfig, then run wsl --shutdown and start Docker Desktop again."
    }
}

function Assert-GpuInContainers([string]$Root) {
    $dockerfile = Join-Path (Join-Path $Root '.devcontainer') 'Dockerfile'
    $base = (Select-String -LiteralPath $dockerfile -Pattern '^FROM (\S+)').Matches[0].Groups[1].Value
    $pull = Invoke-Native docker @('pull', '--quiet', $base)
    if ($pull.Status -ne 0) {
        Fail "Docker can't pull $base. Check the network. Docker said:" $pull.Output
    }
    $probe = Invoke-Native docker @('run', '--rm', '--gpus', 'all', $base, 'nvidia-smi', '-L')
    if ($probe.Status -ne 0) {
        Fail "Docker Desktop can't give containers the GPU. Update WSL (wsl --update), NVIDIA's driver and Docker Desktop, then start Docker Desktop again." "Docker said: $($probe.Output)"
    }
}

# The image's build context, with the line ends that Git may have turned into
# CRLF on checkout turned back: .gcc-version's "13`r" would name no package.
function New-ImageContext([string]$Root) {
    $context = Join-Path ([IO.Path]::GetTempPath()) "barracuda-image-$PID"
    if (Test-Path -LiteralPath $context) { Remove-Item -LiteralPath $context -Recurse -Force }
    New-Item -ItemType Directory -Path $context | Out-Null
    $files = [ordered]@{
        'Dockerfile' = @('.devcontainer', 'Dockerfile')
        'Dockerfile.dockerignore' = @('.devcontainer', 'Dockerfile.dockerignore')
        '.python-version' = @('.python-version')
        '.gcc-version' = @('.gcc-version')
    }
    foreach ($name in $files.Keys) {
        $source = $Root
        foreach ($part in $files[$name]) { $source = Join-Path $source $part }
        $text = [IO.File]::ReadAllText($source) -replace "`r", ''
        [IO.File]::WriteAllText((Join-Path $context $name), $text)
    }
    $context
}

function Build-Image([string]$Root, [string]$Out) {
    $log = Join-Path $Out 'setup.log'
    Write-Host "Building the toolchain image (first run may take several minutes; log: $log)..."
    $context = New-ImageContext $Root
    try {
        $build = Invoke-Native docker @('build', '--file', (Join-Path $context 'Dockerfile'), '--tag', $Image, $context)
        [IO.File]::WriteAllText($log, $build.Output)
        if ($build.Status -ne 0) { Fail "The toolchain image didn't build. See $log." }
        Write-Host 'Toolchain image ready.'
    } finally {
        Remove-Item -LiteralPath $context -Recurse -Force
    }
}

function Get-Commit([string]$Root) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $head = Invoke-Native git @('-C', $Root, 'rev-parse', 'HEAD')
        if ($head.Status -eq 0) { return $head.Output }
    }
    'HEAD'
}

function Sync-Volume([string]$GitDir, [string]$Ref) {
    $running = Invoke-Native docker @('container', 'inspect', '--format', '{{.State.Running}}', $Container)
    if ($running.Status -eq 0 -and $running.Output -eq 'true') {
        Fail "A benchmark is already running, in the container $Container." "Wait for it to end, or stop it: docker rm -f $Container"
    }
    Invoke-Native docker @('rm', '--force', $Container) | Out-Null
    Invoke-Native docker @('volume', 'create', $Volume) | Out-Null
    Write-Host "Checking out $Ref in the Docker volume $Volume..."
    $run = @('run', '--rm', '--user', '0:0', '--volume', "${GitDir}:/src.git:ro", '--volume', "${Volume}:/work", $Image)
    # Git refuses to read another user's repository, and the clone isn't
    # root's. The fetch's own -c doesn't reach the upload-pack that reads it.
    $steps = @(
        @('git', 'init', '--quiet', '/work/barraCUDA'),
        @('git', '-C', '/work/barraCUDA', 'fetch', '--quiet', '--depth', '1', '--upload-pack', 'git -c safe.directory=/src.git upload-pack', '/src.git', $Ref),
        @('git', '-C', '/work/barraCUDA', 'checkout', '--quiet', '--force', '--detach', 'FETCH_HEAD')
    )
    foreach ($step in $steps) {
        & docker @run @step | Out-Host
        if ($LASTEXITCODE -ne 0) { Fail "Checking out $Ref in the volume failed; git's message is above." }
    }
}

function Invoke-Benchmark($Gpu, $Facts, [string]$Out) {
    $environment = [ordered]@{
        PYTHONUNBUFFERED = '1'
        CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
        CUDA_VISIBLE_DEVICES = $Gpu.Index
        BARRACUDA_BENCH_GPU = $Gpu.Index
        BARRACUDA_BENCH_OS = $Facts.Os
        BARRACUDA_POWER_PROFILE = $Facts.Profile
        BARRACUDA_BENCH_AC = $Facts.Ac
        BARRACUDA_BENCH_CPU_CORES = "$($Facts.Cores)"
        BARRACUDA_BENCH_CPU_THREADS = "$($Facts.Threads)"
        BARRACUDA_BENCH_RAM_BYTES = "$($Facts.Memory)"
    }
    $arguments = @('run', '--name', $Container, '--init', '--gpus', 'all', '--user', '0:0')
    foreach ($name in $environment.Keys) { $arguments += @('--env', "$name=$($environment[$name])") }
    $arguments += @('--volume', "${Volume}:/work", '--workdir', '/work/barraCUDA', $Image,
        'python3', 'tools/community_bench.py', 'run', '--out', '/results')
    $copied = $false
    try {
        # Out-Host shows the output as it comes, rather than returning it.
        & docker @arguments | Out-Host
        $status = $LASTEXITCODE
        New-Item -ItemType Directory -Force -Path $Out | Out-Null
        $copy = Invoke-Native docker @('cp', "${Container}:/results/.", $Out)
        if ($copy.Status -ne 0) {
            Fail "Couldn't copy benchmark results (status $($copy.Status)). The stopped container was kept." "Retry: docker cp ${Container}:/results/. `"$Out`"" "Docker said: $($copy.Output)"
        }
        $copied = $true
    } finally {
        if ($copied) { Invoke-Native docker @('rm', '--force', $Container) | Out-Null }
    }
    $status
}

function Read-Text([string]$Path) {
    [IO.File]::ReadAllText($Path).Trim()
}

function Show-Results([string]$Out, $Status) {
    $summary = Join-Path $Out 'summary.md'
    $completion = Join-Path $Out 'completion.txt'
    if (-not (Test-Path -LiteralPath $summary)) {
        $log = Join-Path $Out 'build.log'
        if (Test-Path -LiteralPath $log) { [Console]::Error.WriteLine("The builds' output is in $log.") }
        if ($Status -ne 0) {
            [Console]::Error.WriteLine("community_bench: The benchmark stopped (status $Status) before its results.")
            return $Status
        }
        Fail "The benchmark stopped (status $Status) before its results."
    }
    Write-Host ''
    Write-Host '================================================================'
    $display = if (Test-Path -LiteralPath $completion) { $completion } else { $summary }
    Write-Host (Read-Text $display)
    if ($Status -ne 0) { Write-Host "Benchmark process exited with status $Status; this run did not succeed." }
    Write-Host ''
    Write-Host "Results and logs: $Out"
    $submitted = $false
    if ((Get-Command gh -ErrorAction SilentlyContinue) -and (Invoke-Native gh @('auth', 'status')).Status -eq 0) {
        Write-Host ''
        $answer = Read-Host 'Submit this benchmark now with gh, as your GitHub account? [y/N]'
        if ($answer -match '^[Yy]') {
            $issue = Invoke-Native gh @('issue', 'create', '--repo', $Repository, '--label', 'benchmark',
                '--title', (Read-Text (Join-Path $Out 'issue-title.txt')), '--body-file', (Join-Path $Out 'issue.md'))
            if ($issue.Status -ne 0) { Fail "gh couldn't file the issue. Use $(Join-Path $Out 'issue-url.txt') to submit in your browser." $issue.Output }
            Write-Host "SUBMITTED: $($issue.Output)"
            Write-Host 'Next step: none. Your benchmark issue has been filed.'
            $submitted = $true
        }
    }
    if (-not $submitted) {
        Write-Host ''
        $submit = Join-Path $Out 'submit.html'
        if (Test-Path -LiteralPath $submit) {
            Write-Host "NEXT STEP: Open $submit in your browser."
            Write-Host "Click 'Open pre-filled GitHub issue', check the fields, then click 'Submit new issue'."
        } else {
            Write-Host "NEXT STEP: Open the GitHub link saved in $(Join-Path $Out 'issue-url.txt')."
        }
        Write-Host "Remote/headless machine: copy the link from $(Join-Path $Out 'issue-url.txt')."
        Write-Host 'Nothing was sent. You can submit later; the files and cached builds stay saved.'
    }
    if ($Status -eq 0) {
        Write-Host 'FINAL STATUS: BENCHMARK SUCCEEDED. All runs completed; output parity passed.'
    } else {
        Write-Host "FINAL STATUS: BENCHMARK FAILED. See $(Join-Path $Out 'summary.md') for details."
    }
    Write-Host '================================================================'
    $Status
}

function Main {
    param([string]$Root = (Split-Path -Parent $PSScriptRoot))
    Set-Location -LiteralPath $Root
    $facts = Get-WindowsFacts
    Assert-Windows $facts
    $gitDir = Join-Path $Root '.git'
    if (-not (Test-Path -LiteralPath $gitDir -PathType Container)) {
        Fail "Run this in a clone of the repository, not in a download or a git worktree:" "git clone https://github.com/$Repository.git"
    }
    $gpu = Select-Gpu
    Write-Host "Benchmarking GPU $($gpu.Index), $($gpu.Name)."
    Write-Host 'First run: about 15 minutes plus downloads; later runs reuse builds.'
    Assert-Docker
    if ((Invoke-Native docker @('volume', 'inspect', $Volume)).Status -ne 0 -and $facts.DiskFree -lt $MinDiskGiB * 1GB) {
        Fail "The first run needs $MinDiskGiB GB of disk space on $($facts.Drive), where Docker Desktop keeps its data; it has $([math]::Floor($facts.DiskFree / 1GB)) GB free."
    }
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
    $out = Join-Path (Join-Path $Root 'benchmark-results') $stamp
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    Write-Host 'Checking container GPU access and downloading the base image...'
    Assert-GpuInContainers $Root
    Build-Image $Root $out
    Sync-Volume $gitDir (Get-Commit $Root)
    $status = Invoke-Benchmark $gpu $facts $out
    Show-Results $out $status
}

# Dot-sourcing the script, as its tests do, defines its functions and runs nothing.
if ($MyInvocation.InvocationName -ne '.') {
    try {
        exit (Main)
    } catch {
        [Console]::Error.WriteLine("community_bench: $($_.Exception.Message)")
        exit 1
    }
}
