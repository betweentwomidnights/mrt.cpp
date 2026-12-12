[CmdletBinding()]
param([Parameter(Mandatory)][string]$Directory)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Directory = [IO.Path]::GetFullPath($Directory)
New-Item -ItemType Directory -Force $Directory | Out-Null

function Get-Source($url, $tag, $commit, $destination, $sparsePaths) {
    if (!(Test-Path -LiteralPath $destination)) {
        if ($sparsePaths) {
            git clone --depth 1 --branch $tag --filter=blob:none --sparse $url $destination
            git -C $destination sparse-checkout set @sparsePaths
        } else {
            git clone --depth 1 --branch $tag $url $destination
        }
    }
    if ((git -C $destination rev-parse HEAD) -ne $commit) { throw "Unexpected source revision at $destination" }
}

$lite = Join-Path $Directory 'litert'
$spm = Join-Path $Directory 'sentencepiece'
Get-Source 'https://github.com/google-ai-edge/LiteRT.git' 'v2.4.1' '28e1e805d5abc7ecd1951f8cf0fbde739cd6f709' $lite @('litert/c','litert/build_common')
Get-Source 'https://github.com/google/sentencepiece.git' 'v0.2.1' '31646a467d2051eb904e0b45de3a73e91fe1c1e3' $spm

$wheel = Join-Path $Directory 'ai_edge_litert-2.4.1-cp311-cp311-win_amd64.whl'
if (!(Test-Path -LiteralPath $wheel)) {
    python -m pip download --no-deps --only-binary=:all: --platform win_amd64 --implementation cp --python-version 311 --abi cp311 --dest $Directory 'ai-edge-litert==2.4.1'
}
if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne 'C1CDC43FED13C15C7A38651771076ED1310446049E926F76C483685339645192') {
    throw 'LiteRT wheel checksum mismatch'
}
$dll = Join-Path $Directory 'libLiteRt.dll'
python -c 'import sys,zipfile,pathlib; z=zipfile.ZipFile(sys.argv[1]); pathlib.Path(sys.argv[2]).write_bytes(z.read("ai_edge_litert/libLiteRt.dll"))' $wheel $dll | Out-Null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$instance = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$instance) { throw 'Visual Studio 2022 with the C++ toolset is required' }
$toolset = (Get-Content -LiteralPath (Join-Path $instance 'VC/Auxiliary/Build/Microsoft.VCToolsVersion.default.txt') -Raw).Trim()
$tools = Join-Path $instance "VC/Tools/MSVC/$toolset/bin/HostX64/x64"
$exports = & (Join-Path $tools 'dumpbin.exe') /exports $dll | ForEach-Object {
    if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(LiteRt\w+)') { $Matches[1] }
}
if (!$exports) { throw 'LiteRT C API exports were unavailable' }
$definition = Join-Path $Directory 'LiteRt.def'
$importLibrary = Join-Path $Directory 'LiteRt.lib'
@('LIBRARY libLiteRt.dll', 'EXPORTS') + $exports | Set-Content -LiteralPath $definition -Encoding ascii
& (Join-Path $tools 'lib.exe') /nologo /machine:x64 "/def:$definition" "/out:$importLibrary"

$spmBuild = Join-Path $Directory 'sentencepiece-build'
cmake -S $spm -B $spmBuild -G 'Visual Studio 17 2022' -A x64 -DSPM_ENABLE_SHARED=OFF -DSPM_BUILD_TEST=OFF -DSPM_ENABLE_TCMALLOC=OFF
cmake --build $spmBuild --config Release --target sentencepiece-static --parallel 4
