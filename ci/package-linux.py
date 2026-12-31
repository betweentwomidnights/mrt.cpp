"""Build the flat Linux darius core and Vulkan archives on Ubuntu 24.04."""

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
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
LITERT_REVISION = '28e1e805d5abc7ecd1951f8cf0fbde739cd6f709'
SPM_REVISION = '31646a467d2051eb904e0b45de3a73e91fe1c1e3'
# These are the SHA-256 digests and file paths from the LiteRT 2.4.1 PyPI release.
WHEELS = {
    'x86_64': (
        '22/d0/94e708f506ae985f68959d98554c7554b3c93b52a5fe14a87a158252ef47',
        '959d893e031072c6eb24bbab139c894ab942bb6c98e689232eaf580dbab868d0',
    ),
    'aarch64': (
        '18/67/d9fce3cdde59530c37a340689d82e4be81843c33589442a785b5d44eb5e2',
        '7f6ee881bf23762b383303c43c87e3beafa3614be827a637b1c8e1b43c06974a',
    ),
}


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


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


def dependencies(deps, arch, jobs):
    lite = deps / 'litert'
    spm = deps / 'sentencepiece'
    spm_build = deps / 'sentencepiece-build'
    source(lite, 'google-ai-edge/LiteRT', 'v2.4.1', LITERT_REVISION, ('litert/c', 'litert/build_common'))
    source(spm, 'google/sentencepiece', 'v0.2.1', SPM_REVISION)
    path, digest = WHEELS[arch]
    wheel = deps / f'ai_edge_litert-2.4.1-cp311-cp311-manylinux_2_27_{arch}.whl'
    if not wheel.exists():
        download = wheel.with_suffix('.download')
        with urlopen(f'https://files.pythonhosted.org/packages/{path}/{wheel.name}', timeout=60) as reply:
            with download.open('wb') as stream:
                shutil.copyfileobj(reply, stream)
        download.replace(wheel)
    if sha256(wheel) != digest:
        raise RuntimeError(f'LiteRT wheel checksum mismatch for {wheel}')
    library = deps / 'libLiteRt.so'
    with ZipFile(wheel) as archive:
        library.write_bytes(archive.read('ai_edge_litert/libLiteRt.so'))
    run('cmake', '-S', spm, '-B', spm_build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_POSITION_INDEPENDENT_CODE=ON', '-DSPM_ENABLE_SHARED=OFF',
        '-DSPM_BUILD_TEST=OFF', '-DSPM_ENABLE_TCMALLOC=OFF')
    run('cmake', '--build', spm_build, '--target', 'sentencepiece-static', '--parallel', jobs)
    return lite, library, spm, spm_build / 'src/libsentencepiece.a'


def stage_icu(core):
    dependencies = output('ldd', core / 'darius-server')
    libraries = re.findall(r'^\s*(libicu(?:uc|data)\.so\.(\d+)) => (/\S+)', dependencies, re.M)
    if len(libraries) != 2 or len({version for _, version, _ in libraries}) != 1:
        raise RuntimeError('could not resolve both ICU runtime libraries')
    for name, version, path in libraries:
        shutil.copy2(path, core / name)
        run('patchelf', '--set-rpath', '$ORIGIN', core / name)
    shutil.copy2(f'/usr/share/doc/libicu{version}/copyright', core / 'LICENSE-ICU.txt')


def check_build_paths(files, *folders):
    """Refuse a package that names a folder of the build machine: a home folder can name its owner."""
    folders = [os.fsencode(folder) + b'/' for folder in (ROOT, Path.home(), *folders)]
    for file in files:
        if file.is_file():
            content = file.read_bytes()
            if any(folder in content for folder in folders):
                raise RuntimeError(f'{file.name} contains this machine\'s folder paths')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--tag')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    arch = platform.machine()
    if platform.system() != 'Linux' or arch not in WHEELS:
        parser.error('Linux x86-64 or aarch64 is required')
    platform_name = 'linux-x64' if arch == 'x86_64' else 'linux-arm64'
    dirty = bool(output('git', '-C', ROOT, 'status', '--porcelain'))
    license_path = ROOT / 'LICENSE'
    if args.tag and (dirty or not license_path.is_file()):
        parser.error('tagged packages require a clean tree and the project LICENSE')
    build = args.build_dir.resolve()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    deps = build / 'dependencies'
    deps.mkdir(parents=True, exist_ok=True)
    jobs = str(args.jobs)
    lite, litert, spm, static_spm = dependencies(deps, arch, jobs)
    binary = build / 'bin'
    binary.mkdir(parents=True, exist_ok=True)
    # The ABI test links against libmrt-runtime, whose LiteRT dependency is
    # resolved relative to that shared library even during linking.
    litert = Path(shutil.copy2(litert, binary))
    run('cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=ON', '-DGGML_NATIVE=OFF', '-DGGML_BACKEND_DL=ON',
        '-DGGML_CPU_ALL_VARIANTS=ON', '-DMRT_VULKAN=ON', '-DMRT_CUDA=OFF', '-DGGML_CUDA=OFF',
        '-DMRT_MUSICCOCA=ON', '-DMRT_BUILD_TESTS=ON', '-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON',
        '-DCMAKE_INSTALL_RPATH=$ORIGIN', f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={binary}',
        f'-DMRT_LITERT_INCLUDE_DIR={lite}', f'-DMRT_LITERT_LIBRARY={litert}',
        f'-DMRT_SENTENCEPIECE_INCLUDE_DIR={spm / "src"}', f'-DMRT_SENTENCEPIECE_LIBRARY={static_spm}')
    run('cmake', '--build', build, '--parallel', jobs)
    run('ctest', '--test-dir', build, '--output-on-failure', '--no-tests=error')
    version = 'v' + output(binary / 'darius-server', '--version')
    if args.tag and version != args.tag:
        raise RuntimeError(f'tag {args.tag} does not match runtime {version}')
    prefix = f'darius-{version}-{platform_name}' + ('' if args.tag else '-dev')
    archives = {name: destination / f'{prefix}-{name}.zip' for name in ('core', 'vulkan')}
    sums = destination / f'SHA256SUMS-{platform_name}'
    if any(path.exists() for path in [*archives.values(), sums]):
        raise FileExistsError('use a fresh package output directory')

    with tempfile.TemporaryDirectory(prefix='darius-package-') as temp:
        stage = Path(temp)
        core = stage / 'core'
        core.mkdir()
        backend = binary / 'libggml-vulkan.so'
        files = [binary / name for name in ('darius-server', 'mrt-generate', 'mrt-musiccoca',
                                            'libmrt-runtime.so', 'libLiteRt.so')]
        files += [file for file in binary.glob('libggml*.so*') if not file.name.startswith('libggml-vulkan.')]
        files += [ROOT / 'include/mrt/c_api_v1.h', ROOT / 'docs/C_ABI_V1.md', ROOT / 'THIRD_PARTY_NOTICES.md']
        if license_path.is_file():
            files.append(license_path)
        for file in files:
            shutil.copy2(file, core)
        for file, name in [(ROOT / 'ggml/LICENSE', 'ggml'), (ROOT / 'vendor/sa3.LICENSE', 'sa3'),
                           (ROOT / 'vendor/cpp-httplib/LICENSE', 'cpp-httplib'),
                           (ROOT / 'vendor/yyjson/LICENSE', 'yyjson'), (lite / 'LICENSE', 'LiteRT'),
                           (spm / 'LICENSE', 'SentencePiece')]:
            shutil.copy2(file, core / f'LICENSE-{name}.txt')
        env = {key: value for key, value in os.environ.items() if key != 'LD_LIBRARY_PATH'}
        stage_icu(core)
        props = json.loads(output(core / 'darius-server', '--props', cwd=stage, env=env))
        if props['service'] != 'darius' or props['version'] != version[1:] or not props['devices'] or any(
                device['backend'] != 'CPU' for device in props['devices']):
            raise RuntimeError(f'core package probe did not find a CPU-only runtime: {props}')
        info = {
            'service': 'darius', 'version': version, 'platform': platform_name,
            'commit': output('git', '-C', ROOT, 'rev-parse', 'HEAD'),
            'ggml_commit': output('git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'),
            'dirty': dirty or not args.tag, 'backends': ['vulkan'], 'tests_run': True,
            'built_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }
        (core / 'BUILD-INFO.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
        check_build_paths([*core.iterdir(), backend], build)
        for name, files in [('core', sorted(core.iterdir())), ('vulkan', [backend])]:
            with ZipFile(archives[name], 'x', ZIP_DEFLATED) as archive:
                for file in files:
                    archive.write(file, file.name)
    sums.write_text(''.join(f'{sha256(path)}  {path.name}\n' for path in archives.values()), encoding='ascii')


if __name__ == '__main__':
    main()
