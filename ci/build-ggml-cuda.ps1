# Builds the portable ggml-cuda.dll on its own, with the CUDA runtime it needs.
# Its output depends only on the ggml pin and toolchain, so release runs can reuse it.
#
# ggml-cuda is most of a Windows package build: every kernel is compiled for
# each architecture in ggml's portable default. It is configured from ggml/
# directly rather than through mrt.cpp's CMakeLists.txt, so nothing outside the
# pin can change it, and -PrintKey names everything that can.
# release-windows.yml keeps the result as an artifact under that key, and
# package-windows.ps1 -PrebuiltCuda packages it. sa3.cpp, yuey.cpp, stems.cpp
# and audiocraft.cpp release the same way.
#
# The flags below are the ones mrt.cpp's CMakeLists.txt and the release build
# give ggml, CUDA graphs included. If either changes how ggml is configured,
# make the same change here, which also changes the key.
#
# -PrivateGgml builds the ggml-cuda a MRT_PRIVATE_GGML build loads, named
# mrt-<ggml commit>-ggml-cuda.dll, for the MRTIPlug2Embedded plug-in. Its key
# differs, so the two builds are kept apart.
#
# Usage (CUDA_TOOLKIT_VERSION is the full toolkit version, like 12.8.1):
#   ci\build-ggml-cuda.ps1 [-PrivateGgml] -PrintKey
#   ci\build-ggml-cuda.ps1 [-PrivateGgml] [-BuildDir build-cuda] [-OutDir ggml-cuda-bundle] [-Jobs 4]
param(
    [switch]$PrintKey,
    [switch]$PrivateGgml,
    [string]$BuildDir = "build-cuda",
    [string]$OutDir = "ggml-cuda-bundle",
    [int]$Jobs = 4
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Fail([string]$message) {
    Write-Error "build-ggml-cuda: $message"
    exit 1
}

function Invoke-Checked([string]$program, [string[]]$arguments) {
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$program exited with $LASTEXITCODE" }
}

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Fail "vswhere was not found" }
$instance = & $vswhere -version "[17.0,18.0)" -latest -property installationPath
if (-not $instance) { Fail "Visual Studio 2022 was not found" }
$toolsetFile = Join-Path $instance "VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt"
if (-not (Test-Path $toolsetFile)) { Fail "$toolsetFile is missing" }
$toolset = (Get-Content $toolsetFile -Raw).Trim()

$ggmlCommit = (git -C ggml rev-parse HEAD).Trim()
if (-not $env:CUDA_TOOLKIT_VERSION) { Fail "CUDA_TOOLKIT_VERSION is not set (the full toolkit version, like 12.8.1)" }

# This script holds the configure flags, so a change to it is a change to the
# output. Line endings are normalized so a checkout's autocrlf doesn't matter.
$scriptText = (Get-Content $PSCommandPath -Raw).Replace("`r`n", "`n")
$sha = [System.Security.Cryptography.SHA256]::Create()
$scriptHash = -join ($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($scriptText)) | ForEach-Object { $_.ToString("x2") })
$key = "$($ggmlCommit.Substring(0, 12))-cuda$env:CUDA_TOOLKIT_VERSION-msvc$toolset-$($scriptHash.Substring(0, 12))"
# The same name CMakeLists.txt's MRT_PRIVATE_GGML gives the rest of ggml.
$prefix = if ($PrivateGgml) { "mrt-$($ggmlCommit.Substring(0, 8))-" } else { '' }
if ($PrivateGgml) { $key = "private-$key" }

if ($PrintKey) {
    Write-Output $key
    exit 0
}

if (git -C ggml status --porcelain --untracked-files=no) { Fail "ggml has local changes; the bundle would not match its pin" }
if (-not $env:CUDA_PATH) { Fail "CUDA_PATH is not set; install the CUDA Toolkit" }
if ($Jobs -lt 1) { Fail "-Jobs must be positive" }
$versionJson = Join-Path $env:CUDA_PATH "version.json"
$cudaVersion = if (Test-Path $versionJson) {
    (Get-Content $versionJson -Raw | ConvertFrom-Json).cuda.version
} else {
    (Split-Path -Leaf $env:CUDA_PATH).TrimStart("v")
}
if (-not $env:CUDA_TOOLKIT_VERSION.StartsWith($cudaVersion) -and -not $cudaVersion.StartsWith($env:CUDA_TOOLKIT_VERSION)) {
    Fail "CUDA_TOOLKIT_VERSION is $env:CUDA_TOOLKIT_VERSION but $env:CUDA_PATH is $cudaVersion"
}

$cmake = (Get-Command cmake.exe -ErrorAction SilentlyContinue)
$cmake = if ($cmake) { $cmake.Source } else { Join-Path $instance "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" }
if (-not (Test-Path $cmake)) { Fail "CMake was not found on PATH or in Visual Studio 2022" }
# The toolkit's own MSBuild integration, so a cached toolkit works without the
# files its installer registers inside Visual Studio.
Invoke-Checked $cmake @(
    "-S", "ggml", "-B", $BuildDir,
    "-G", "Visual Studio 17 2022", "-A", "x64", "-T", "cuda=$env:CUDA_PATH",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_NATIVE=OFF",
    "-DGGML_BACKEND_DL=ON",
    "-DGGML_CPU_ALL_VARIANTS=ON",
    "-DGGML_CUDA=ON",
    "-DGGML_CUDA_GRAPHS=ON",
    "-DGGML_LIBRARY_PREFIX=$prefix",
    "-DGGML_BUILD_TESTS=OFF",
    "-DGGML_BUILD_EXAMPLES=OFF"
)
Invoke-Checked $cmake @("--build", $BuildDir, "--config", "Release", "--target", "ggml-cuda", "--parallel", "$Jobs")

$cudaMajor = ($env:CUDA_TOOLKIT_VERSION -split "\.")[0]
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force $OutDir | Out-Null
Copy-Item (Join-Path $BuildDir "bin\Release\${prefix}ggml-cuda.dll") $OutDir
foreach ($name in "cudart64_$cudaMajor.dll", "cublas64_$cudaMajor.dll", "cublasLt64_$cudaMajor.dll") {
    Copy-Item (Join-Path $env:CUDA_PATH "bin\$name") $OutDir
}
Copy-Item (Join-Path $env:CUDA_PATH "EULA.txt") (Join-Path $OutDir "NVIDIA-CUDA-EULA.txt")

$info = [ordered]@{
    key           = $key
    library_prefix = $prefix
    ggml_commit   = $ggmlCommit
    cuda          = $env:CUDA_TOOLKIT_VERSION
    msvc_toolset  = $toolset
    source_commit = (git rev-parse HEAD).Trim()
    run_id        = $env:GITHUB_RUN_ID
}
# .NET resolves relative paths against the process directory, not this script's location.
[System.IO.File]::WriteAllText(
    (Join-Path (Resolve-Path $OutDir).Path "BUNDLE-INFO.json"),
    ($info | ConvertTo-Json) + "`n",
    (New-Object System.Text.UTF8Encoding($false)))
Get-ChildItem $OutDir | ForEach-Object { Write-Host ("{0,-28} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
Write-Host "ggml-cuda bundle $key -> $OutDir"
