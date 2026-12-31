"""Build the flat Apple Silicon darius package: one archive with Metal and the CPU backend.

LiteRT publishes macOS wheels for arm64 only, so unlike sa3.cpp there is no
Intel slice. Shared GGML dylibs and the precompiled Metal libraries sit beside
darius-server, and every non-system import is rewritten to @loader_path.

Signing is optional for a local check and required for a release:
MRT_SIGN_IDENTITY (a Developer ID Application identity) signs with hardened
runtime; MRT_NOTARY_KEY (a .p8 path), MRT_NOTARY_KEY_ID and MRT_NOTARY_ISSUER
notarize the zip. --require-signing refuses to run without all four. Bare
binaries in a zip cannot be stapled, so Gatekeeper checks the ticket online.

--private-ggml builds with MRT_PRIVATE_GGML, so every GGML dylib is named
libmrt-<ggml commit>-ggml*, for the MRTIPlug2Embedded plug-in. Its archive is
darius-<version>-macos-arm64-plugin.zip and is not notarized: it is an input
to ci/package-jam.py, which signs and notarizes the bundles it goes into.
--release builds it as a release, from a clean tree and without -dev, when
the tag being released is an app's (mrtiplug2-v<version>) rather than darius's.

Usage: python3 ci/package-macos.py --build-dir build-dist-macos --output-dir dist [--tag v0.3.0 | --release] [--private-ggml]
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
# LiteRT's dylib is built for macOS 14 (minos 14.0) although its wheel is tagged
# macosx_12_0, so the package cannot run on anything older.
DEPLOYMENT_TARGET = '14.0'
LITERT_REVISION = '28e1e805d5abc7ecd1951f8cf0fbde739cd6f709'
SPM_REVISION = '31646a467d2051eb904e0b45de3a73e91fe1c1e3'
# The SHA-256 digest and file path of the LiteRT 2.4.1 PyPI release for Apple Silicon.
WHEEL = (
    'ai_edge_litert-2.4.1-cp311-cp311-macosx_12_0_arm64.whl',
    'fc/32/5317e3f566dc1315f415eb4b26133d3454d698e50279d9a3b814026beb52',
    'a4616b2e04c737ee7e090a829bb5e4ab6b6f4f1a420bca2072ab5727f6f355da',
)
TOOLS = ('darius-server', 'mrt-generate', 'mrt-codec', 'mrt-musiccoca')


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def sha256(path):
    # Not hashlib.file_digest: macOS's own python3 is 3.9.
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def source(dest, repo, version, revision, sparse=()):
    if not dest.exists():
        options = ['--filter=blob:none', '--sparse'] if sparse else []
        run('git', 'clone', '--depth', '1', '--branch', version,
            *options, f'https://github.com/{repo}.git', dest)
        if sparse:
            run('git', '-C', dest, 'sparse-checkout', 'set', *sparse)
    if output('git', '-C', dest, 'rev-parse', 'HEAD') != revision or output(
            'git', '-C', dest, 'status', '--porcelain'):
        raise RuntimeError(f'{dest} must be clean at {revision}')


def dependencies(deps, jobs):
    lite = deps / 'litert'
    spm = deps / 'sentencepiece'
    spm_build = deps / 'sentencepiece-build'
    source(lite, 'google-ai-edge/LiteRT', 'v2.4.1', LITERT_REVISION, ('litert/c', 'litert/build_common'))
    source(spm, 'google/sentencepiece', 'v0.2.1', SPM_REVISION)
    name, path, digest = WHEEL
    wheel = deps / name
    if not wheel.exists():
        download = wheel.with_suffix('.download')
        with urlopen(f'https://files.pythonhosted.org/packages/{path}/{name}', timeout=60) as reply:
            with download.open('wb') as stream:
                shutil.copyfileobj(reply, stream)
        download.replace(wheel)
    if sha256(wheel) != digest:
        raise RuntimeError(f'LiteRT wheel checksum mismatch for {wheel}')
    library = deps / 'libLiteRt.dylib'
    with ZipFile(wheel) as archive:
        library.write_bytes(archive.read('ai_edge_litert/libLiteRt.dylib'))
    run('cmake', '-S', spm, '-B', spm_build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_OSX_ARCHITECTURES=arm64', f'-DCMAKE_OSX_DEPLOYMENT_TARGET={DEPLOYMENT_TARGET}',
        '-DCMAKE_POSITION_INDEPENDENT_CODE=ON', '-DSPM_ENABLE_SHARED=OFF',
        '-DSPM_BUILD_TEST=OFF', '-DSPM_ENABLE_TCMALLOC=OFF',
        # Its errors print __FILE__ too, from outside this repository. It maps those for GCC and Clang, not Apple's Clang.
        f'-DCMAKE_CXX_FLAGS="-ffile-prefix-map={deps}/="')
    run('cmake', '--build', spm_build, '--target', 'sentencepiece-static', '--parallel', jobs)
    return lite, library, spm, spm_build / 'src/libsentencepiece.a'


def imports(file):
    lines = output('otool', '-L', file).splitlines()[1:]
    return sorted({line.split()[0] for line in lines if line.startswith(('\t', ' '))})


def flatten(stage, binaries):
    """Point every non-system import at the package directory, then ad-hoc sign."""
    for name in binaries:
        file = stage / name
        if name.endswith('.dylib'):
            run('install_name_tool', '-id', f'@rpath/{name}', file)
        for dep in imports(file):
            if dep.startswith(('/usr/lib/', '/System/Library/')) or dep == f'@rpath/{name}':
                continue
            base = Path(dep).name
            if not (stage / base).is_file():
                raise RuntimeError(f'{name} depends on unstaged {dep}')
            run('install_name_tool', '-change', dep, f'@loader_path/{base}', file)
        # Drop build-tree rpaths so nothing outside the package can be loaded.
        rpaths = re.findall(r'cmd LC_RPATH\n\s+cmdsize \d+\n\s+path (\S+)', output('otool', '-l', file))
        for rpath in rpaths:
            run('install_name_tool', '-delete_rpath', rpath, file)
        run('codesign', '--force', '--sign', '-', file)


def check_build_paths(files, *folders):
    """Refuse a package that names a folder of the build machine: a home folder can name its owner."""
    folders = [os.fsencode(folder) + b'/' for folder in (ROOT, Path.home(), *folders)]
    for file in files:
        if file.is_file():
            content = file.read_bytes()
            if any(folder in content for folder in folders):
                raise RuntimeError(f'{file.name} contains this machine\'s folder paths')


def notarize(archive, key, key_id, issuer):
    reply = subprocess.run(['xcrun', 'notarytool', 'submit', archive, '--key', key, '--key-id', key_id,
                            '--issuer', issuer, '--wait', '--timeout', '30m', '--output-format', 'json'],
                           text=True, capture_output=True)
    try:
        result = json.loads(reply.stdout)
    except json.JSONDecodeError:
        result = {}
    print(f"notarization {result.get('id', '')}: {result.get('status', 'no status')}")
    if result.get('status') != 'Accepted':
        print(reply.stdout, reply.stderr)
        if result.get('id'):
            subprocess.run(['xcrun', 'notarytool', 'log', result['id'], '--key', key,
                            '--key-id', key_id, '--issuer', issuer])
        raise RuntimeError('notarization was not accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--tag')
    parser.add_argument('--release', action='store_true',
                        help='package as a release without checking a darius tag (for an app release)')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--require-signing', action='store_true')
    parser.add_argument('--allow-no-metal', action='store_true',
                        help='accept a host without a usable Metal device (CI virtual machines)')
    parser.add_argument('--private-ggml', action='store_true',
                        help='name the GGML dylibs libmrt-<ggml commit>-ggml* (for plug-ins)')
    args = parser.parse_args()
    release = bool(args.tag) or args.release
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        parser.error('Apple Silicon macOS is required')

    identity = os.environ.get('MRT_SIGN_IDENTITY', '')
    notary = [os.environ.get(name, '') for name in ('MRT_NOTARY_KEY', 'MRT_NOTARY_KEY_ID', 'MRT_NOTARY_ISSUER')]
    if args.require_signing and not (identity and all(notary)):
        parser.error('--require-signing: MRT_SIGN_IDENTITY and the MRT_NOTARY_* variables must all be set')
    if all(notary) and not identity:
        parser.error('notarizing needs MRT_SIGN_IDENTITY too')
    if all(notary) and not Path(notary[0]).is_file():
        parser.error(f'MRT_NOTARY_KEY {notary[0]} does not exist')

    dirty = bool(output('git', '-C', ROOT, 'status', '--porcelain'))
    license_path = ROOT / 'LICENSE'
    if release and (dirty or not license_path.is_file()):
        parser.error('tagged packages require a clean tree and the project LICENSE')
    build = args.build_dir.resolve()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    deps = build / 'dependencies'
    deps.mkdir(parents=True, exist_ok=True)
    jobs = str(args.jobs)
    lite, litert, spm, static_spm = dependencies(deps, jobs)
    binary = build / 'bin'
    binary.mkdir(parents=True, exist_ok=True)
    litert = Path(shutil.copy2(litert, binary))
    xcode = output('xcodebuild', '-version').splitlines()[0]
    print(f'mrt.cpp {output("git", "-C", ROOT, "rev-parse", "--short", "HEAD")}, macOS '
          f'{output("sw_vers", "-productVersion")}, {xcode}, deployment target {DEPLOYMENT_TARGET}')
    run('cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_OSX_ARCHITECTURES=arm64', f'-DCMAKE_OSX_DEPLOYMENT_TARGET={DEPLOYMENT_TARGET}',
        '-DBUILD_SHARED_LIBS=ON', '-DGGML_NATIVE=OFF', '-DGGML_BACKEND_DL=OFF',
        '-DMRT_METAL=ON', '-DGGML_METAL_EMBED_LIBRARY=OFF', '-DGGML_METAL_PRECOMPILE_BF16=ON',
        f'-DGGML_METAL_MACOSX_VERSION_MIN={DEPLOYMENT_TARGET}',
        '-DMRT_CUDA=OFF', '-DMRT_VULKAN=OFF', '-DMRT_MUSICCOCA=ON', '-DMRT_BUILD_TESTS=ON',
        f'-DMRT_PRIVATE_GGML={"ON" if args.private_ggml else "OFF"}',
        f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={binary}',
        f'-DMRT_LITERT_INCLUDE_DIR={lite}', f'-DMRT_LITERT_LIBRARY={litert}',
        f'-DMRT_SENTENCEPIECE_INCLUDE_DIR={spm / "src"}', f'-DMRT_SENTENCEPIECE_LIBRARY={static_spm}')
    run('cmake', '--build', build, '--parallel', jobs)
    run('ctest', '--test-dir', build, '--output-on-failure', '--no-tests=error')
    version = 'v' + output(binary / 'darius-server', '--version')
    if args.tag and version != args.tag:
        raise RuntimeError(f'tag {args.tag} does not match runtime {version}')
    cache = (build / 'CMakeCache.txt').read_text(encoding='utf-8')
    prefix = re.search(r'^GGML_LIBRARY_PREFIX:STRING=(.*)$', cache, re.MULTILINE)
    prefix = prefix.group(1) if prefix else ''
    if bool(prefix) != args.private_ggml:
        raise RuntimeError(f'the build names its GGML libraries lib{prefix}ggml*, which --private-ggml does not expect')
    ggml_name = re.compile(r'lib' + re.escape(prefix) + r'ggml[-a-z]*\.\d+\.dylib')
    name = (f'darius-{version}-macos-arm64' + ('-plugin' if args.private_ggml else '') +
            ('' if release else '-dev') + '.zip')
    archive = destination / name
    sums = destination / 'SHA256SUMS-macos'
    if archive.exists() or sums.exists():
        raise FileExistsError('use a fresh package output directory')

    with tempfile.TemporaryDirectory(prefix='darius-package-') as temp:
        stage = Path(temp) / 'darius'
        stage.mkdir()
        binaries = list(TOOLS) + ['libmrt-runtime.dylib', 'libLiteRt.dylib']
        for tool in binaries:
            shutil.copy2(binary / tool, stage)
        # Each GGML library under its soname (libggml-metal.1.dylib for GGML
        # 1.x), which is what the binaries import. On macOS that name is a
        # symlink to the fully versioned file; copy2 follows it.
        for file in sorted(build.rglob(f'lib{prefix}ggml*.dylib')):
            if deps in file.parents or not ggml_name.fullmatch(file.name):
                continue
            if file.name in binaries:
                raise RuntimeError(f'two builds of {file.name}')
            shutil.copy2(file, stage / file.name)
            binaries.append(file.name)
        if not any(re.fullmatch(r'lib' + re.escape(prefix) + r'ggml-metal\.\d+\.dylib', name) for name in binaries):
            raise RuntimeError('the Metal backend was not built')
        metallibs = ['default.metallib', 'default-bf16.metallib']
        if (binary / 'ggml-tensor.metallib').is_file():
            metallibs.append('ggml-tensor.metallib')
        for file in metallibs:
            shutil.copy2(binary / file, stage)
        flatten(stage, binaries)

        for file in [ROOT / 'include/mrt/c_api_v1.h', ROOT / 'docs/C_ABI_V1.md', ROOT / 'THIRD_PARTY_NOTICES.md']:
            shutil.copy2(file, stage)
        if license_path.is_file():
            shutil.copy2(license_path, stage)
        for file, label in [(ROOT / 'ggml/LICENSE', 'ggml'), (ROOT / 'vendor/sa3.LICENSE', 'sa3'),
                            (ROOT / 'vendor/cpp-httplib/LICENSE', 'cpp-httplib'),
                            (ROOT / 'vendor/yyjson/LICENSE', 'yyjson'), (lite / 'LICENSE', 'LiteRT'),
                            (spm / 'LICENSE', 'SentencePiece')]:
            shutil.copy2(file, stage / f'LICENSE-{label}.txt')
        check_build_paths(stage.iterdir(), build)

        if identity:
            for file in binaries:
                run('codesign', '--force', '--options', 'runtime', '--timestamp', '--sign', identity, stage / file)
                run('codesign', '--verify', '--strict', '--verbose=2', stage / file)

        # Probe from outside the package, with no build-tree library on any search path.
        env = {key: value for key, value in os.environ.items() if not key.startswith('DYLD_')}
        props = json.loads(output(stage / 'darius-server', '--props', cwd=temp, env=env))
        backends = {device['backend'] for device in props['devices']}
        if props['service'] != 'darius' or props['version'] != version[1:] or 'CPU' not in backends:
            raise RuntimeError(f'package probe did not find the runtime: {props}')
        if 'MTL' not in backends and not args.allow_no_metal:
            raise RuntimeError(f'package probe found no Metal device: {props}')
        print('devices:', ', '.join(f"{d['name']} ({d['backend']})" for d in props['devices']))

        info = {
            'service': 'darius', 'version': version, 'platform': 'macos-arm64',
            'commit': output('git', '-C', ROOT, 'rev-parse', 'HEAD'),
            'ggml_commit': output('git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'),
            'dirty': dirty or not release, 'backends': ['metal', 'cpu'], 'tests_run': True,
            'ggml_library_prefix': prefix,
            'macos_deployment_target': DEPLOYMENT_TARGET, 'xcode': xcode, 'signed': bool(identity),
            'built_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }
        (stage / 'BUILD-INFO.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
        # Flat at the root, like the other platforms. ditto keeps signatures and modes.
        run('ditto', '-c', '-k', '--norsrc', stage, archive)
    if identity and all(notary) and not args.private_ggml:
        notarize(archive, *notary)
    sums.write_text(f'{sha256(archive)}  {archive.name}\n', encoding='ascii')
    print(f'{archive.name}  {archive.stat().st_size // (1 << 20)} MB  {sha256(archive)}')


if __name__ == '__main__':
    main()
