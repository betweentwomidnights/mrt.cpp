"""Package MRTIPlug2Demo and MRTIPlug2Embedded from a jam/ build.

MRTIPlug2Demo is the app and VST3 that connect to a darius server, such as
gary4local's. MRTIPlug2Embedded is an app that runs MRT3 in its own process,
so it ships the darius C ABI runtime from the release pinned below; it
downloads its models itself. Archives:

  Windows  MRTIPlug2Demo-<version>-windows-x64.zip
           MRTIPlug2Embedded-<version>-windows-x64-vulkan.zip  (any Vulkan GPU)
           MRTIPlug2Embedded-<version>-windows-x64-cuda.zip    (NVIDIA; CUDA runtime and Vulkan included)
  macOS    MRTIPlug2Demo-<version>-macos-arm64.zip
           MRTIPlug2Embedded-<version>-macos-arm64.zip

with SHA256SUMS-mrtiplug2-<platform>. On macOS, MRT_SIGN_IDENTITY (a Developer
ID Application identity) signs every bundle with the hardened runtime, and
MRT_NOTARY_KEY (a .p8 path), MRT_NOTARY_KEY_ID and MRT_NOTARY_ISSUER notarize
and staple them. --require-signing refuses to run without all four. Without
an identity the bundles are signed ad hoc, which runs only on the building Mac
or after clearing quarantine.

Usage: python3 ci/package-jam.py --build-dir build-jam --output-dir dist-jam [--tag mrtiplug2-v0.6.0]
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
JAM = ROOT / 'jam'
TAG_PREFIX = 'mrtiplug2-v'
# The darius runtime MRTIPlug2Embedded ships. These are the archives and
# checksums gary4local pins for the same release.
RUNTIME = 'v0.3.0'
RUNTIME_URL = f'https://github.com/betweentwomidnights/mrt.cpp/releases/download/{RUNTIME}/'
ARCHIVES = {
    'core': ('darius-v0.3.0-windows-x64-core.zip', '9d500ebc4ff5008b20732af522bd6815fb1187c7989bcd629996aae487777f7d'),
    'vulkan': ('darius-v0.3.0-windows-x64-vulkan.zip', '12b741c19943aa77afe1c4bc2c069e5878c0d4e569519e52559c7be30cdc4f23'),
    'standalone': ('darius-v0.3.0-windows-x64-standalone.zip',
                   '118f3c7d4f5e497d939bcff5d4ac9606b24a70c28ab47671bc3af0c0c5010164'),
    'macos': ('darius-v0.3.0-macos-arm64.zip', 'd32dcbf887aeab2924bde218affc0f4eab7fb4b7435eaa5b3398ac2ccd4ea3b7'),
}
# What the app needs from a runtime archive: libraries, Metal kernels and notices.
# The darius tools and C headers stay out.
RUNTIME_FILE = re.compile(r'.*\.(dll|dylib|metallib)|LICENSE.*|THIRD_PARTY_NOTICES\.md|NVIDIA-CUDA-EULA\.txt|BUILD-INFO\.json')


def run(*args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def output(*args, **kwargs):
    return subprocess.check_output([str(arg) for arg in args], text=True, **kwargs).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def version():
    found = set()
    for product in ('demo', 'embedded'):
        text = (JAM / product / 'config.h').read_text(encoding='utf-8')
        found.add(re.search(r'#define PLUG_VERSION_STR "([^"]+)"', text).group(1))
    if len(found) != 1:
        raise RuntimeError(f'the two products disagree on their version: {sorted(found)}')
    return found.pop()


def fetch(cache, key):
    """A pinned runtime archive, downloaded once into cache and checked every time."""
    name, digest = ARCHIVES[key]
    archive = cache / name
    if not archive.exists():
        cache.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix('.download')
        print(f'downloading {name}')
        with urlopen(RUNTIME_URL + name, timeout=120) as reply, partial.open('wb') as stream:
            shutil.copyfileobj(reply, stream, 1 << 20)
        partial.replace(archive)
    if sha256(archive) != digest:
        raise RuntimeError(f'{archive} does not match its pinned SHA-256')
    return archive


def extract_runtime(archives, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        with zipfile.ZipFile(archive) as contents:
            for member in contents.infolist():
                name = Path(member.filename).name
                if member.is_dir() or '/' in member.filename.strip('/') or not RUNTIME_FILE.fullmatch(name):
                    continue
                (destination / name).write_bytes(contents.read(member))
                mode = member.external_attr >> 16
                if mode:
                    os.chmod(destination / name, mode & 0o777 | 0o200)


def load_runtime(library):
    """Load a runtime library the way the app does and return its version."""
    class Api(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('abi_version', ctypes.c_uint32),
                    ('runtime_version', ctypes.CFUNCTYPE(ctypes.c_char_p))]
    loaded = ctypes.CDLL(str(library))
    get = loaded.mrt_get_api
    get.restype = ctypes.POINTER(Api)
    get.argtypes = [ctypes.c_uint32]
    api = get(1)
    if not api or api.contents.abi_version != 1:
        raise RuntimeError(f'{library} has no C ABI V1')
    return 'v' + api.contents.runtime_version().decode()


def check_runtime(library):
    # In a child process, so the library is not held open while the stage is
    # archived and deleted, and nothing from this process helps it load.
    found = output(sys.executable, '-I', __file__, '--load-runtime', library, cwd=library.parent.parent)
    if found != RUNTIME:
        raise RuntimeError(f'{library} is runtime {found}, expected {RUNTIME}')
    print(f'{library.name} {found} loads from {library.parent}')


def notices(stage, *extra):
    shutil.copy2(ROOT / 'LICENSE', stage / 'LICENSE.txt')
    shutil.copy2(ROOT / 'THIRD_PARTY_NOTICES.md', stage)
    shutil.copy2(JAM / 'vendor/iPlug2/LICENSE.txt', stage / 'LICENSE-iPlug2.txt')
    for source, name in extra:
        shutil.copy2(source, stage / name)


def readme(stage, text):
    (stage / 'README.txt').write_text(text.strip() + '\n\nhttps://github.com/betweentwomidnights/mrt.cpp/blob/main/docs/JAM.md\n',
                                      encoding='utf-8', newline='\r\n' if os.name == 'nt' else '\n')


DEMO_README = '''
MRTIPlug2Demo {version}

live MRT3 accompaniment through a darius server, such as the one gary4local
runs on port 8008. {vst3}
'''
EMBEDDED_README = '''
MRTIPlug2Embedded {version}

live MRT3 accompaniment that runs on this computer. click download in the app
to fetch the models (about 2.6 GB with Q4_K_M) from Hugging Face into
{models}. each file is checked against its pinned SHA-256.
'''


def zip_directory(stage, archive):
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as contents:
        for file in sorted(stage.rglob('*')):
            if file.is_file():
                contents.write(file, file.relative_to(stage).as_posix())


def package_windows(args, version, temp):
    out = args.build_dir / 'out'
    vst3 = out / 'MRTIPlug2Demo.vst3'
    for required in (out / 'MRTIPlug2Demo.exe', out / 'MRTIPlug2Embedded.exe', vst3):
        if not required.exists():
            raise RuntimeError(f'{required} was not built')
    archives = []

    stage = temp / 'MRTIPlug2Demo'
    stage.mkdir()
    shutil.copy2(out / 'MRTIPlug2Demo.exe', stage)
    shutil.copytree(vst3, stage / 'MRTIPlug2Demo.vst3')
    notices(stage, (JAM / 'vendor/iPlug2/Dependencies/IPlug/VST3_SDK/LICENSE.txt', 'LICENSE-VST3-SDK.txt'))
    readme(stage, DEMO_README.format(version=version, vst3='copy MRTIPlug2Demo.vst3 into C:\\Program Files\\Common Files\\VST3 for your DAW.'))
    archives.append((stage, f'MRTIPlug2Demo-{version}-windows-x64.zip'))

    for flavor, sources in (('vulkan', ['core', 'vulkan']), ('cuda', ['standalone'])):
        stage = temp / f'MRTIPlug2Embedded-{flavor}'
        stage.mkdir()
        shutil.copy2(out / 'MRTIPlug2Embedded.exe', stage)
        runtime = stage / 'runtime'
        extract_runtime([fetch(args.runtime_cache, key) for key in sources], runtime)
        for name in ['mrt-runtime.dll', 'ggml-vulkan.dll'] + (['ggml-cuda.dll', 'cudart64_12.dll'] if flavor == 'cuda' else []):
            if not (runtime / name).is_file():
                raise RuntimeError(f'the {flavor} runtime has no {name}')
        check_runtime(runtime / 'mrt-runtime.dll')
        notices(stage)
        readme(stage, EMBEDDED_README.format(version=version, models='%LOCALAPPDATA%\\MRTIPlug2Embedded\\models'))
        archives.append((stage, f'MRTIPlug2Embedded-{version}-windows-x64-{flavor}.zip'))
    return archives, 'windows'


def sign(target, identity, entitlements=None):
    """Sign one bundle or library; ad hoc when there is no identity."""
    if identity:
        command = ['codesign', '--force', '--options', 'runtime', '--timestamp', '--sign', identity]
        if entitlements:
            command += ['--entitlements', entitlements]
    else:
        command = ['codesign', '--force', '--sign', '-']
    run(*command, target)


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
            subprocess.run(['xcrun', 'notarytool', 'log', result['id'], '--key', key, '--key-id', key_id, '--issuer', issuer])
        raise RuntimeError('notarization was not accepted')


def package_macos(args, version, temp):
    out = args.build_dir / 'out'
    bundles = {name: out / name for name in ('MRTIPlug2Demo.app', 'MRTIPlug2Demo.vst3', 'MRTIPlug2Embedded.app')}
    for bundle in bundles.values():
        if not bundle.is_dir():
            raise RuntimeError(f'{bundle} was not built')
    identity = os.environ.get('MRT_SIGN_IDENTITY', '')
    notary = [os.environ.get(name, '') for name in ('MRT_NOTARY_KEY', 'MRT_NOTARY_KEY_ID', 'MRT_NOTARY_ISSUER')]
    entitlements = JAM / 'MRTIPlug2.entitlements'

    demo = temp / 'MRTIPlug2Demo'
    demo.mkdir()
    for name in ('MRTIPlug2Demo.app', 'MRTIPlug2Demo.vst3'):
        run('ditto', bundles[name], demo / name)
    notices(demo, (JAM / 'vendor/iPlug2/Dependencies/IPlug/VST3_SDK/LICENSE.txt', 'LICENSE-VST3-SDK.txt'))
    readme(demo, DEMO_README.format(version=version, vst3='copy MRTIPlug2Demo.vst3 into ~/Library/Audio/Plug-Ins/VST3 for your DAW.'))

    embedded = temp / 'MRTIPlug2Embedded'
    embedded.mkdir()
    app = embedded / 'MRTIPlug2Embedded.app'
    run('ditto', bundles['MRTIPlug2Embedded.app'], app)
    runtime = temp / 'runtime'
    extract_runtime([fetch(args.runtime_cache, 'macos')], runtime)
    # The dylibs import each other through @loader_path, so they share
    # Contents/Frameworks. GGML finds its Metal kernels in the app's Resources.
    frameworks = app / 'Contents/Frameworks'
    resources = app / 'Contents/Resources'
    frameworks.mkdir(exist_ok=True)
    (resources / 'runtime').mkdir(parents=True, exist_ok=True)
    libraries = []
    for file in sorted(runtime.iterdir()):
        if file.suffix == '.dylib':
            shutil.copy2(file, frameworks)
            libraries.append(frameworks / file.name)
        elif file.suffix == '.metallib':
            shutil.copy2(file, resources)
        else:
            shutil.copy2(file, resources / 'runtime')
    if not (frameworks / 'libmrt-runtime.dylib').is_file() or not (resources / 'default.metallib').is_file():
        raise RuntimeError('the macOS runtime archive is missing libmrt-runtime.dylib or default.metallib')
    notices(embedded)
    readme(embedded, EMBEDDED_README.format(version=version, models='~/Library/Application Support/MRTIPlug2Embedded/models'))

    # Inside out: libraries, then each bundle.
    for library in libraries:
        sign(library, identity)
    sign(app, identity, entitlements)
    sign(demo / 'MRTIPlug2Demo.vst3', identity)
    sign(demo / 'MRTIPlug2Demo.app', identity, entitlements)
    for bundle in (app, demo / 'MRTIPlug2Demo.vst3', demo / 'MRTIPlug2Demo.app'):
        run('codesign', '--verify', '--deep', '--strict', '--verbose=2', bundle)
    check_runtime(frameworks / 'libmrt-runtime.dylib')

    if identity and all(notary):
        # Notarize both products in one submission, staple the tickets into
        # the bundles, then archive the stapled bundles.
        submission = temp / 'notarize.zip'
        together = temp / 'notarize' / 'MRTIPlug2'
        together.mkdir(parents=True)
        for bundle in (demo / 'MRTIPlug2Demo.app', demo / 'MRTIPlug2Demo.vst3', app):
            run('ditto', bundle, together / bundle.name)
        run('ditto', '-c', '-k', '--keepParent', '--norsrc', together, submission)
        notarize(submission, *notary)
        for bundle in (app, demo / 'MRTIPlug2Demo.app', demo / 'MRTIPlug2Demo.vst3'):
            run('xcrun', 'stapler', 'staple', bundle)
            run('xcrun', 'stapler', 'validate', bundle)
        for bundle in (app, demo / 'MRTIPlug2Demo.app'):
            run('spctl', '--assess', '--type', 'execute', '--verbose=2', bundle)
    return [(demo, f'MRTIPlug2Demo-{version}-macos-arm64.zip'),
            (embedded, f'MRTIPlug2Embedded-{version}-macos-arm64.zip')], 'macos'


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--load-runtime':
        print(load_runtime(Path(sys.argv[2])))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--runtime-cache', type=Path, help='where the pinned runtime archives are kept between runs')
    parser.add_argument('--tag', help=f'a release tag, {TAG_PREFIX}<version>')
    parser.add_argument('--require-signing', action='store_true')
    args = parser.parse_args()
    args.build_dir = args.build_dir.resolve()
    args.runtime_cache = (args.runtime_cache or args.build_dir / 'runtime-archives').resolve()

    mac = sys.platform == 'darwin'
    if not mac and os.name != 'nt':
        parser.error('package on Windows or macOS')
    if mac and platform.machine() != 'arm64':
        parser.error('package on Apple Silicon: the runtime has no Intel build')
    identity = os.environ.get('MRT_SIGN_IDENTITY', '')
    notary = [os.environ.get(name, '') for name in ('MRT_NOTARY_KEY', 'MRT_NOTARY_KEY_ID', 'MRT_NOTARY_ISSUER')]
    if mac and args.require_signing and not (identity and all(notary)):
        parser.error('--require-signing: MRT_SIGN_IDENTITY and the MRT_NOTARY_* variables must all be set')
    if mac and all(notary) and not Path(notary[0]).is_file():
        parser.error(f'MRT_NOTARY_KEY {notary[0]} does not exist')

    found = version()
    dirty = bool(output('git', '-C', ROOT, 'status', '--porcelain', '--', 'jam', 'ci', 'include'))
    if args.tag and (args.tag != TAG_PREFIX + found or dirty):
        parser.error(f'tag {args.tag} needs a clean tree and products at version {found}')
    label = found if args.tag else found + '-dev'
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='mrtiplug2-') as holder:
        temp = Path(holder)
        archives, name = (package_macos if mac else package_windows)(args, label, temp)
        platform_name = 'macos-arm64' if mac else 'windows-x64'
        sums = destination / f'SHA256SUMS-mrtiplug2-{name}'
        if sums.exists() or any((destination / archive).exists() for _, archive in archives):
            raise FileExistsError('use a fresh package output directory')
        lines = []
        for stage, archive in archives:
            target = destination / archive
            if mac:
                # ditto keeps the signatures, modes and symlinks in the bundles.
                run('ditto', '-c', '-k', '--norsrc', stage, target)
            else:
                zip_directory(stage, target)
            lines.append(f'{sha256(target)}  {archive}')
            print(f'{archive}  {target.stat().st_size // (1 << 20)} MB  {platform_name}')
        sums.write_text('\n'.join(lines) + '\n', encoding='ascii', newline='\n')


if __name__ == '__main__':
    main()
