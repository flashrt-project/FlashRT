# Build FlashRT CUDA extensions natively on Windows (MSVC + nvcc + Ninja).
#
#   powershell -ExecutionPolicy Bypass -File scripts\windows\build_windows.ps1 `
#       [-GpuArch 86] [-CudaPath <dir>] [-BuildDir build] [-Jobs 8] `
#       [-CMakeArgs '-DOPTION=VALUE', ...] [-Clean] [-KeepGoing]
#
# -BuildDir is relative to the repo root (or absolute). -Clean deletes it first,
# but only if it is a CMake build directory configured from this checkout.
#
# Example (RTX 3060, SM86, slim build):
#   scripts\windows\build_windows.ps1 -GpuArch 86 -CMakeArgs '-DFLASHRT_SLIM_BUILD=ON'
#
# What this does that a plain PowerShell does not:
#   * imports the MSVC x64 toolchain environment (vcvars64.bat, located with
#     vswhere) into this process, so no "x64 Native Tools" shell is needed —
#     this also makes the build usable over SSH;
#   * locates the CUDA toolkit (-CudaPath, $env:CUDA_PATH, or the newest
#     default install) and points CMake at its nvcc;
#   * uses the Python on PATH (activate your venv first) for pybind11 and as
#     the interpreter the .pyd is built against.
# CMake owns the source set exactly as on Linux; output lands in flash_rt\.
[CmdletBinding()]
param(
    [string]$GpuArch = "",
    [string]$CudaPath = "",
    [string]$BuildDir = "build",
    [int]$Jobs = 0,
    [string]$BuildType = "Release",
    [string[]]$CMakeArgs = @(),
    [switch]$Clean,
    # Keep compiling after a failure (ninja -k 0) to see every error at once.
    [switch]$KeepGoing
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Import-VcVars {
    if ($env:VCToolsInstallDir -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        Write-Host "MSVC environment already active: $env:VCToolsInstallDir"
        return
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "vswhere.exe not found. Install Visual Studio 2022 Build Tools with the 'Desktop development with C++' workload."
    }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "No Visual Studio installation with the MSVC x64 toolset was found." }
    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "Importing MSVC environment: $vcvars"
    # Run vcvars64 in cmd and copy the resulting environment into this process.
    $envDump = & cmd.exe /s /c "`"$vcvars`" >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed ($LASTEXITCODE)" }
    foreach ($line in $envDump) {
        $i = $line.IndexOf("=")
        if ($i -gt 0) { [Environment]::SetEnvironmentVariable($line.Substring(0, $i), $line.Substring($i + 1), "Process") }
    }
}

function Resolve-Cuda([string]$hint) {
    $cands = @($hint, $env:CUDA_PATH)
    $default = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $default) {
        $cands += Get-ChildItem $default -Directory | Sort-Object { [version]($_.Name.TrimStart('v')) } -Descending | ForEach-Object FullName
    }
    foreach ($c in $cands) {
        if ($c -and (Test-Path (Join-Path $c "bin\nvcc.exe"))) { return (Resolve-Path $c).Path }
    }
    throw "CUDA toolkit not found. Pass -CudaPath or set CUDA_PATH (needs bin\nvcc.exe)."
}

Import-VcVars
$Cuda = Resolve-Cuda $CudaPath
$env:CUDA_PATH = $Cuda
# CUDA 13 ships its DLLs under bin\x64; CUDA 12 under bin.
$env:PATH = "$Cuda\bin;$Cuda\bin\x64;$env:PATH"
Write-Host "CUDA toolkit: $Cuda"
& "$Cuda\bin\nvcc.exe" --version | Select-Object -Last 1

$py = (Get-Command python.exe -ErrorAction Stop).Source
Write-Host "Python: $py"
foreach ($tool in @("cmake", "ninja")) {
    if (-not (Get-Command "$tool.exe" -ErrorAction SilentlyContinue)) {
        throw "$tool not found on PATH. Install with: python -m pip install cmake ninja"
    }
}
if (-not (Test-Path (Join-Path $Root "third_party\cutlass\include\cutlass\cutlass.h"))) {
    throw "CUTLASS not found. Run: git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party\cutlass"
}

# Resolve -BuildDir (relative to the repo, or absolute) to a normalized full
# path, so "." / ".." / "build\.." are seen for what they are.
$bdir = if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $Root $BuildDir }
$bdir = [IO.Path]::GetFullPath($bdir).TrimEnd('\', '/')

# -Clean deletes recursively, so it only touches a verified build directory:
# never the repo, one of its parents or a drive root, and only a directory
# holding a CMakeCache.txt that was configured from this source tree.
function Assert-CleanableBuildDir([string]$dir) {
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\', '/')
    $driveRoot = [IO.Path]::GetPathRoot($dir).TrimEnd('\', '/')
    if ($dir -eq $driveRoot -or
        ($rootFull + '\').StartsWith($dir + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "-Clean refused: '$dir' is the repository, one of its parent directories or a drive root."
    }
    $cache = Join-Path $dir "CMakeCache.txt"
    if (-not (Test-Path -LiteralPath $cache -PathType Leaf)) {
        throw "-Clean refused: '$dir' has no CMakeCache.txt, so it is not a CMake build directory."
    }
    $cmakeHome = Select-String -LiteralPath $cache -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$' |
        Select-Object -First 1
    if (-not $cmakeHome -or
        [IO.Path]::GetFullPath($cmakeHome.Matches[0].Groups[1].Value).TrimEnd('\', '/') -ne $rootFull) {
        throw "-Clean refused: '$dir' was not configured from this source tree ($rootFull)."
    }
}

if ($Clean -and (Test-Path -LiteralPath $bdir)) {
    Assert-CleanableBuildDir $bdir
    Write-Host "Removing build directory: $bdir"
    Remove-Item -LiteralPath $bdir -Recurse -Force
}

$cfg = @("-S", $Root, "-B", $bdir, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=$BuildType",
         "-DCMAKE_CUDA_COMPILER=$($Cuda -replace '\\','/')/bin/nvcc.exe",
         "-DCUDAToolkit_ROOT=$($Cuda -replace '\\','/')",
         "-DPython3_EXECUTABLE=$($py -replace '\\','/')")
if ($GpuArch) { $cfg += "-DGPU_ARCH=$GpuArch" }
# `powershell -File` hands a comma-separated list over as one string; split
# it so both `-CMakeArgs '-DA=ON','-DB=ON'` call styles behave the same.
$cfg += $CMakeArgs | ForEach-Object { $_ -split ',' } | Where-Object { $_ }
Write-Host "cmake $($cfg -join ' ')"
& cmake @cfg
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

if ($Jobs -le 0) { $Jobs = [Environment]::ProcessorCount }
$buildArgs = @("--build", $bdir, "-j", $Jobs)
if ($KeepGoing) { $buildArgs += @("--", "-k", "0") }
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
Write-Host "Built extensions:"
Get-ChildItem (Join-Path $Root "flash_rt") -Filter "*.pyd" | ForEach-Object { "  " + $_.Name }
