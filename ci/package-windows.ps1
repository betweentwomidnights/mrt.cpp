[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Version,
    [Parameter(Mandatory)][string]$BuildDirectory,
    [Parameter(Mandatory)][string]$LiteRtDll,
    [Parameter(Mandatory)][string]$LiteRtLicense,
    [Parameter(Mandatory)][string]$SentencePieceLicense,
    [string]$OutputDirectory = 'dist',
    # A folder from ci/build-ggml-cuda.ps1: ggml-cuda.dll, the CUDA runtime it
    # needs and BUNDLE-INFO.json. The build itself then has MRT_CUDA off.
    [string]$PrebuiltCuda = '',
    [switch]$Development
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$build = (Resolve-Path -LiteralPath $BuildDirectory).Path
$out = [IO.Path]::GetFullPath($OutputDirectory)
$bin = Join-Path $build 'bin/Release'
$cache = Get-Content -LiteralPath (Join-Path $build 'CMakeCache.txt')
if ($Version -notmatch '^v\d+\.\d+\.\d+$') { throw 'Version must look like v0.1.0' }
$tag = $Version.Substring(1)
$dirty = [bool](git -C $root status --porcelain)
if (!$Development -and $dirty) { throw 'Release packages require a clean source tree' }
if (!$Development -and !(Test-Path -LiteralPath (Join-Path $root 'LICENSE'))) {
    throw 'The gary4local packaging contract requires the project LICENSE'
}
# A MRT_PRIVATE_GGML build names every ggml library with this prefix. Its
# archives are named darius-<version>-windows-x64-plugin-*.zip, for the
# MRTIPlug2Embedded plug-in, so they can't be mistaken for gary4local's.
$prefix = (($cache | Select-String '^GGML_LIBRARY_PREFIX:STRING=(.*)$').Matches | Select-Object -First 1 |
    ForEach-Object { $_.Groups[1].Value })
if (!$prefix) { $prefix = '' }
$privateGgml = [bool]$prefix
if ($privateGgml -and !($cache -match '^MRT_PRIVATE_GGML:BOOL=ON$')) {
    throw 'GGML_LIBRARY_PREFIX is set by hand; configure with MRT_PRIVATE_GGML=ON instead'
}
$required = @('GGML_BACKEND_DL','GGML_CPU_ALL_VARIANTS','MRT_VULKAN','MRT_MUSICCOCA','MRT_BUILD_TESTS')
if (!$PrebuiltCuda) { $required += 'MRT_CUDA' }
foreach ($option in $required) {
    if (!($cache -match "^${option}:BOOL=ON$")) { throw "$option must be ON for the split runtime packages" }
}
if (!($cache -match '^GGML_NATIVE:BOOL=OFF$')) { throw 'GGML_NATIVE must be OFF for packaging' }
if (!$Development -and ($cache -match '^CMAKE_CUDA_ARCHITECTURES:(STRING|UNINITIALIZED)=.+$')) {
    throw 'Release CUDA packages must use GGML portable architecture defaults'
}
if ($PrebuiltCuda) {
    # The bundle must be the one this checkout would build: same pin, toolkit,
    # compiler and configure flags, which is exactly what its key records.
    if ($cache -match '^MRT_CUDA:BOOL=ON$') { throw 'With -PrebuiltCuda the build must have MRT_CUDA off' }
    $cudaSource = (Resolve-Path -LiteralPath $PrebuiltCuda).Path
    $bundle = Get-Content -Raw -LiteralPath (Join-Path $cudaSource 'BUNDLE-INFO.json') | ConvertFrom-Json
    $env:CUDA_TOOLKIT_VERSION = $bundle.cuda
    $expected = & (Join-Path $PSScriptRoot 'build-ggml-cuda.ps1') -PrintKey -PrivateGgml:$privateGgml
    if ($LASTEXITCODE -ne 0 -or !$expected) { throw 'Could not compute the ggml-cuda key' }
    if ($bundle.key -ne $expected) { throw "The ggml-cuda bundle is $($bundle.key), but this checkout builds $expected" }
    Copy-Item -LiteralPath (Join-Path $cudaSource "${prefix}ggml-cuda.dll") -Destination $bin -Force
    $cudaEula = Join-Path $cudaSource 'NVIDIA-CUDA-EULA.txt'
} else {
    $cudaSource = Join-Path $env:CUDA_PATH 'bin'
    $cudaEula = Join-Path $env:CUDA_PATH 'EULA.txt'
}

$ctest = ($cache | Select-String '^CMAKE_CTEST_COMMAND:INTERNAL=(.+)$').Matches.Groups[1].Value
$runtimeLiteRt = Join-Path $bin 'libLiteRt.dll'
if ((Resolve-Path -LiteralPath $LiteRtDll).Path -ne $runtimeLiteRt) {
    Copy-Item -LiteralPath $LiteRtDll -Destination $runtimeLiteRt
}
& $ctest --test-dir $build -C Release --output-on-failure --no-tests=error
if ($LASTEXITCODE -ne 0) { throw 'The runtime contract tests failed' }

$instance = ($cache | Select-String '^CMAKE_GENERATOR_INSTANCE:INTERNAL=(.+)$').Matches.Groups[1].Value
$redistVersion = (Get-Content -Raw -LiteralPath (Join-Path $instance 'VC/Auxiliary/Build/Microsoft.VCRedistVersion.default.txt')).Trim()
$redist = Join-Path $instance "VC/Redist/MSVC/$redistVersion/x64"
if ($PrebuiltCuda -and [int]($redistVersion -split '\.')[1] -lt [int]($bundle.msvc_toolset -split '\.')[1]) {
    # The runtime shipped must be at least as new as every compiler involved.
    throw "The ggml-cuda bundle needs a 14.$(($bundle.msvc_toolset -split '\.')[1]) VC runtime; this build ships $redistVersion"
}
$assets = @('darius-server.exe','mrt-generate.exe','mrt-musiccoca.exe','mrt-runtime.dll',"${prefix}ggml.dll","${prefix}ggml-base.dll")
$cpu = Get-ChildItem -LiteralPath $bin -Filter "${prefix}ggml-cpu-*.dll"
if (@($cpu).Count -lt 2) { throw 'The core package must include portable CPU variants' }
$serverFiles = $assets | ForEach-Object { Get-Item -LiteralPath (Join-Path $bin $_) }
$runtime = foreach ($dll in @('msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll','vcruntime140_threads.dll','vcomp140.dll')) {
    $path = Get-ChildItem -LiteralPath $redist -Recurse -Filter $dll | Select-Object -First 1
    if (!$path) { throw "The Visual C++ redistributable is missing $dll" }
    $path
}

New-Item -ItemType Directory -Force $out | Out-Null
$stage = Join-Path $out ([guid]::NewGuid().ToString('N'))
$core = Join-Path $stage 'core'
New-Item -ItemType Directory -Force $core | Out-Null
foreach ($file in @($serverFiles) + @($cpu) + @($runtime)) { Copy-Item -LiteralPath $file.FullName -Destination $core }
Copy-Item -LiteralPath $LiteRtDll -Destination (Join-Path $core 'libLiteRt.dll')
Copy-Item -LiteralPath (Join-Path $root 'include/mrt/c_api_v1.h') -Destination $core
Copy-Item -LiteralPath (Join-Path $root 'ggml/LICENSE') -Destination (Join-Path $core 'LICENSE-ggml.txt')
Copy-Item -LiteralPath (Join-Path $root 'docs/C_ABI_V1.md'),(Join-Path $root 'THIRD_PARTY_NOTICES.md') -Destination $core
Copy-Item -LiteralPath (Join-Path $root 'vendor/sa3.LICENSE') -Destination (Join-Path $core 'LICENSE-sa3.txt')
Copy-Item -LiteralPath (Join-Path $root 'vendor/cpp-httplib/LICENSE') -Destination (Join-Path $core 'LICENSE-cpp-httplib.txt')
Copy-Item -LiteralPath (Join-Path $root 'vendor/yyjson/LICENSE') -Destination (Join-Path $core 'LICENSE-yyjson.txt')
Copy-Item -LiteralPath $LiteRtLicense -Destination (Join-Path $core 'LICENSE-LiteRT.txt')
Copy-Item -LiteralPath $SentencePieceLicense -Destination (Join-Path $core 'LICENSE-SentencePiece.txt')
if (Test-Path -LiteralPath (Join-Path $root 'LICENSE')) { Copy-Item -LiteralPath (Join-Path $root 'LICENSE') -Destination $core }

$probe = Join-Path $core 'darius-server.exe'
if ((& $probe --version).Trim() -ne $tag) { throw 'The built runtime version does not match the requested tag' }
$props = & $probe --props | ConvertFrom-Json
if ($props.service -ne 'darius' -or !$props.devices.Count -or @($props.devices | Where-Object backend -NE 'CPU').Count) {
    throw 'Core-only package must discover CPU and no GPU backends'
}
$buildInfo = [ordered]@{
    service = 'darius'; version = $Version; commit = (git -C $root rev-parse HEAD)
    ggml_commit = (git -C (Join-Path $root 'ggml') rev-parse HEAD); dirty = ($dirty -or $Development.IsPresent)
    platform = 'windows-x64'; backends = @('cuda','vulkan'); vc_redist = $redistVersion; tests_run = $true
    ggml_library_prefix = $prefix
    built_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')
}
if ($PrebuiltCuda) {
    # The release attestation covers the zips. The one on ggml-cuda.dll itself
    # belongs to the run named here.
    $buildInfo.ggml_cuda_key = $bundle.key
    $buildInfo.ggml_cuda_built_by_run = $bundle.run_id
    $buildInfo.ggml_cuda_built_from_commit = $bundle.source_commit
}
$buildInfo | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $core 'BUILD-INFO.json') -Encoding utf8

$flavor = if ($privateGgml) { '-plugin' } else { '' }
$archivePrefix = if ($Development) { "darius-$Version-windows-x64$flavor-dev" } else { "darius-$Version-windows-x64$flavor" }
$files = @()
foreach ($name in @('core','cuda','vulkan','standalone')) {
    $archive = Join-Path $out "$archivePrefix-$name.zip"
    if (Test-Path -LiteralPath $archive) { throw "Archive already exists at $archive" }
    $source = if ($name -eq 'core') { $core } elseif ($name -eq 'standalone') {
        $all = Join-Path $stage 'standalone'
        Copy-Item -LiteralPath $core -Destination $all -Recurse
        Copy-Item -LiteralPath (Join-Path $bin "${prefix}ggml-cuda.dll"),(Join-Path $bin "${prefix}ggml-vulkan.dll") -Destination $all
        foreach ($dll in @('cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll')) {
            Copy-Item -LiteralPath (Join-Path $cudaSource $dll) -Destination $all
        }
        Copy-Item -LiteralPath $cudaEula -Destination (Join-Path $all 'NVIDIA-CUDA-EULA.txt')
        $all
    } else {
        $backend = Join-Path $stage $name
        New-Item -ItemType Directory $backend | Out-Null
        Copy-Item -LiteralPath (Join-Path $bin "${prefix}ggml-$name.dll") -Destination $backend
        $backend
    }
    [IO.Compression.ZipFile]::CreateFromDirectory($source, $archive)
    $files += $archive
}
$checksums = $files | ForEach-Object { "$((Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash.ToLowerInvariant())  $([IO.Path]::GetFileName($_))" }
[IO.File]::WriteAllText((Join-Path $out 'SHA256SUMS'), (($checksums -join "`n") + "`n"))
