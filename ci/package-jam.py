"""Package MRTIPlug2Demo, MRTIPlug2Embedded and MRT2Keys from a jam/ build.

MRTIPlug2Demo is the app and VST3 that connect to a darius server, such as
gary4local's. MRTIPlug2Embedded is the app and VST3 that run MRT3 themselves,
and MRT2Keys the ones that play MRT2 from MIDI, so both ship the darius C ABI
runtime; they download their models themselves. A plug-in shares the host's
process with every other plug-in, so the runtime they ship is built from this
checkout with MRT_PRIVATE_GGML: its GGML libraries are named
mrt-<ggml commit>-ggml*, never plain ggml*. Build it first with ci/package-windows.ps1 or ci/package-macos.py --private-ggml and
pass that output folder as --runtime-dir. Archives, one per host format and
GPU backend, as sa3.cpp's iPlug2 demo ships them:

  Windows  MRTIPlug2Demo-<version>-win-vst3.zip
           MRTIPlug2Demo-<version>-win-standalone.zip
           MRTIPlug2Embedded-<version>-win-vulkan-vst3.zip        (any Vulkan GPU)
           MRTIPlug2Embedded-<version>-win-vulkan-standalone.zip
           MRTIPlug2Embedded-<version>-win-cuda-vst3.zip          (NVIDIA; CUDA runtime and Vulkan included)
           MRTIPlug2Embedded-<version>-win-cuda-standalone.zip
           MRT2Keys-<version>-win-...                             (the same four)
  macOS    MRTIPlug2Demo-<version>-macos-arm64.zip                (app and VST3)
           MRTIPlug2Embedded-<version>-macos-arm64.zip            (app and VST3)
           MRT2Keys-<version>-macos-arm64.zip                     (app and VST3)

with SHA256SUMS-mrtiplug2-<platform>. Each archive holds the one thing to
install or run, a README.txt and a licenses folder. A VST3 is self-contained:
on Windows its runtime is in Contents/x86_64-win/runtime, on macOS in
Contents/Resources/runtime, beside the module that loads it.

On macOS, MRT_SIGN_IDENTITY (a Developer ID Application identity) signs every
bundle with the hardened runtime, and MRT_NOTARY_KEY (a .p8 path),
MRT_NOTARY_KEY_ID and MRT_NOTARY_ISSUER notarize and staple them.
--require-signing refuses to run without all four. Without an identity the
bundles are signed ad hoc, which runs only on the building Mac or after
clearing quarantine.

Usage: python3 ci/package-jam.py --build-dir build-jam --runtime-dir dist-plugin-runtime --output-dir dist-jam
                                 [--tag mrtiplug2-v0.8.0]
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


ROOT = Path(__file__).resolve().parents[1]
JAM = ROOT / 'jam'
TAG_PREFIX = 'mrtiplug2-v'
# What the bundles need from a runtime archive: libraries, Metal kernels and
# notices. The darius tools and C headers stay out.
RUNTIME_FILE = re.compile(r'.*\.(dll|dylib|metallib)|LICENSE.*|THIRD_PARTY_NOTICES\.md|NVIDIA-CUDA-EULA\.txt|BUILD-INFO\.json')
VST3_LICENSE = (JAM / 'vendor/iPlug2/Dependencies/IPlug/VST3_SDK/LICENSE.txt', 'LICENSE-VST3-SDK.txt')
WINDOWS_VST3 = r'C:\Program Files\Common Files\VST3'
MAC_VST3 = '~/Library/Audio/Plug-Ins/VST3'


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
    for product in ('demo', 'embedded', 'keys'):
        text = (JAM / product / 'config.h').read_text(encoding='utf-8')
        found.add(re.search(r'#define PLUG_VERSION_STR "([^"]+)"', text).group(1))
    if len(found) != 1:
        raise RuntimeError(f'the products disagree on their version: {sorted(found)}')
    return found.pop()


def runtime_version():
    """The darius version this checkout builds, which the bundled runtime must report."""
    text = (ROOT / 'CMakeLists.txt').read_text(encoding='utf-8')
    return 'v' + re.search(r'project\(mrt_cpp VERSION (\d+\.\d+\.\d+)', text).group(1)


def runtime_archives(directory, pattern):
    """The plug-in runtime archives in directory, checked against its SHA256SUMS."""
    sums = {}
    for name in ('SHA256SUMS', 'SHA256SUMS-macos'):
        if (directory / name).is_file():
            for line in (directory / name).read_text(encoding='ascii').splitlines():
                digest, archive = line.split(maxsplit=1)
                sums[archive.lstrip('*')] = digest
    found = {}
    for archive in sorted(directory.glob('darius-*.zip')):
        match = re.fullmatch(pattern, archive.name)
        if not match:
            continue
        if sums.get(archive.name) != sha256(archive):
            raise RuntimeError(f'{archive} does not match the SHA256SUMS beside it')
        if match.group('kind') in found:
            raise RuntimeError(f'{directory} holds more than one {match.group("kind")} runtime archive')
        found[match.group('kind')] = archive
    return found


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


def check_build_info(runtime, tag):
    """The runtime must come from this checkout and name its GGML libraries privately."""
    info = json.loads((runtime / 'BUILD-INFO.json').read_text(encoding='utf-8-sig'))
    prefix = info.get('ggml_library_prefix', '')
    head = output('git', '-C', ROOT, 'rev-parse', 'HEAD')
    if info.get('commit') != head:
        raise RuntimeError(f'the runtime was built from {info.get("commit")}, not this checkout ({head})')
    if info.get('version') != runtime_version():
        raise RuntimeError(f'the runtime is {info.get("version")}, but this checkout builds {runtime_version()}')
    if not re.fullmatch(r'mrt-[0-9a-f]{8}-', prefix or ''):
        raise RuntimeError(f'the runtime GGML prefix is {prefix!r}; build it with MRT_PRIVATE_GGML on a clean ggml')
    if tag and info.get('dirty'):
        raise RuntimeError('a release needs a runtime built from a clean tree')
    for file in runtime.iterdir():
        if re.match(r'(lib)?ggml', file.name):
            raise RuntimeError(f'{file.name} has a plain GGML name, which another plug-in could share')
    return prefix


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


def check_build_paths(files, *folders):
    """Refuse a package that names a folder of the build machine: a home folder can name its owner."""
    folders = [os.fsencode(folder) + b'/' for folder in (ROOT, Path.home(), *folders)]
    for file in files:
        if file.is_file():
            content = file.read_bytes()
            if any(folder in content for folder in folders):
                raise RuntimeError(f'{file.name} contains this machine\'s folder paths')


def check_runtime(library):
    # In a child process, so the library is not held open while the stage is
    # archived and deleted, and nothing from this process helps it load.
    found = output(sys.executable, '-I', __file__, '--load-runtime', library, cwd=library.parent.parent)
    if found != runtime_version():
        raise RuntimeError(f'{library} is runtime {found}, expected {runtime_version()}')
    print(f'{library.name} {found} loads from {library.parent}')


def notices(stage, *extra):
    licenses = stage / 'licenses'
    licenses.mkdir()
    shutil.copy2(ROOT / 'LICENSE', licenses / 'LICENSE.txt')
    shutil.copy2(ROOT / 'THIRD_PARTY_NOTICES.md', licenses)
    shutil.copy2(JAM / 'vendor/iPlug2/LICENSE.txt', licenses / 'LICENSE-iPlug2.txt')
    for source, name in extra:
        shutil.copy2(source, licenses / name)


def readme(stage, title, *paragraphs):
    text = '\n\n'.join([title, *paragraphs, 'https://github.com/betweentwomidnights/mrt.cpp/blob/main/docs/JAM.md'])
    (stage / 'README.txt').write_text(text + '\n', encoding='utf-8', newline='\r\n' if os.name == 'nt' else '\n')


DEMO = 'live MRT3 accompaniment through a darius server, such as the one gary4local runs on port 8008.'
# The products that run a model themselves, and what their READMEs say.
EMBEDDED = {
    'MRTIPlug2Embedded': {
        'about': 'live MRT3 accompaniment that runs on this computer.',
        'model': 'MRT3',
        'download': '2.6 GB with Q4_K_M',
        'mac': 'a MacBook Air is too slow to play in real time; Magenta lists the Pro and Max chips that can.',
    },
    'MRT2Keys': {
        'about': 'an instrument that plays Magenta RealTime 2 from MIDI, on this computer. in a DAW, put it on a MIDI track.',
        'model': 'MRT2',
        'download': '3.5 GB with base Q8_0, 1.1 GB with small',
        'mac': 'if the missed output blocks count climbs, switch the model to small.',
    },
}
MODELS = ('click download to fetch the models (about {download}) from Hugging Face into {models}. '
          'each file is checked against its pinned SHA-256. the app and the plug-in share them.')
ONE_INSTANCE = 'use one instance at a time: each loads its own copy of {model} onto the GPU.'
FLAVORS = {
    'vulkan': 'this build uses Vulkan, for any recent NVIDIA, AMD or Intel GPU.',
    'cuda': 'this build uses CUDA for NVIDIA GPUs, and Vulkan for others. it carries the NVIDIA CUDA runtime.',
}


def zip_directory(stage, archive):
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as contents:
        for file in sorted(stage.rglob('*')):
            if file.is_file():
                contents.write(file, file.relative_to(stage).as_posix())


def package_windows(args, version, temp):
    out = args.build_dir / 'out'
    built = {f'{product}{kind}': out / f'{product}{kind}'
             for product in ('MRTIPlug2Demo', *EMBEDDED) for kind in ('.exe', '.vst3')}
    for path in built.values():
        if not path.exists():
            raise RuntimeError(f'{path} was not built')
    runtimes = runtime_archives(args.runtime_dir, r'darius-v[\d.]+-windows-x64-plugin(-dev)?-(?P<kind>core|vulkan|standalone)\.zip')
    if sorted(runtimes) != ['core', 'standalone', 'vulkan']:
        raise RuntimeError(f'{args.runtime_dir} needs the plug-in core, vulkan and standalone runtime archives')
    archives = []

    stage = temp / 'demo-vst3'
    stage.mkdir()
    shutil.copytree(built['MRTIPlug2Demo.vst3'], stage / 'MRTIPlug2Demo.vst3')
    notices(stage, VST3_LICENSE)
    readme(stage, f'MRTIPlug2Demo {version} VST3', DEMO,
           f'copy MRTIPlug2Demo.vst3 into {WINDOWS_VST3}, rescan plug-ins in your DAW and run it at 48 kHz.')
    archives.append((stage, f'MRTIPlug2Demo-{version}-win-vst3.zip'))

    stage = temp / 'demo-standalone'
    stage.mkdir()
    shutil.copy2(built['MRTIPlug2Demo.exe'], stage)
    notices(stage)
    readme(stage, f'MRTIPlug2Demo {version}', DEMO,
           'run MRTIPlug2Demo.exe, then choose your audio device at 48 kHz in File > Preferences.')
    archives.append((stage, f'MRTIPlug2Demo-{version}-win-standalone.zip'))

    for flavor, sources in (('vulkan', ['core', 'vulkan']), ('cuda', ['standalone'])):
        runtime = temp / f'runtime-{flavor}'
        extract_runtime([runtimes[key] for key in sources], runtime)
        prefix = check_build_info(runtime, args.tag)
        needed = ['mrt-runtime.dll', f'{prefix}ggml-vulkan.dll']
        needed += [f'{prefix}ggml-cuda.dll', 'cudart64_12.dll'] if flavor == 'cuda' else []
        for name in needed:
            if not (runtime / name).is_file():
                raise RuntimeError(f'the {flavor} runtime has no {name}')
        if flavor == 'vulkan' and any(runtime.glob('*ggml-cuda.dll')):
            raise RuntimeError('the vulkan runtime carries ggml-cuda')

        for product, text in EMBEDDED.items():
            models = MODELS.format(download=text['download'], models=rf'%LOCALAPPDATA%\{product}\models')
            stage = temp / f'{product}-{flavor}-vst3'
            stage.mkdir()
            vst3 = stage / f'{product}.vst3'
            shutil.copytree(built[f'{product}.vst3'], vst3)
            shutil.copytree(runtime, vst3 / 'Contents/x86_64-win/runtime')
            check_runtime(vst3 / 'Contents/x86_64-win/runtime/mrt-runtime.dll')
            notices(stage, VST3_LICENSE)
            readme(stage, f'{product} {version} VST3', text['about'], FLAVORS[flavor],
                   f'copy {product}.vst3 into {WINDOWS_VST3}, rescan plug-ins in your DAW and run it at 48 kHz.',
                   models, ONE_INSTANCE.format(model=text['model']))
            archives.append((stage, f'{product}-{version}-win-{flavor}-vst3.zip'))

            stage = temp / f'{product}-{flavor}-standalone'
            stage.mkdir()
            shutil.copy2(built[f'{product}.exe'], stage)
            shutil.copytree(runtime, stage / 'runtime')
            check_runtime(stage / 'runtime/mrt-runtime.dll')
            notices(stage)
            readme(stage, f'{product} {version}', text['about'], FLAVORS[flavor],
                   f'keep {product}.exe beside its runtime folder, run it, then choose your audio device '
                   'at 48 kHz in File > Preferences.', models)
            archives.append((stage, f'{product}-{version}-win-{flavor}-standalone.zip'))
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
    names = [f'{product}{kind}' for product in ('MRTIPlug2Demo', *EMBEDDED) for kind in ('.app', '.vst3')]
    for name in names:
        if not (out / name).is_dir():
            raise RuntimeError(f'{out / name} was not built')
    identity = os.environ.get('MRT_SIGN_IDENTITY', '')
    notary = [os.environ.get(name, '') for name in ('MRT_NOTARY_KEY', 'MRT_NOTARY_KEY_ID', 'MRT_NOTARY_ISSUER')]
    entitlements = JAM / 'MRTIPlug2.entitlements'
    runtimes = runtime_archives(args.runtime_dir, r'darius-v[\d.]+-macos-arm64-plugin(?P<kind>)(-dev)?\.zip')
    if list(runtimes) != ['']:
        raise RuntimeError(f'{args.runtime_dir} needs the plug-in macOS runtime archive')
    runtime = temp / 'runtime'
    extract_runtime([runtimes['']], runtime)
    check_build_info(runtime, args.tag)
    if not (runtime / 'libmrt-runtime.dylib').is_file() or not (runtime / 'default.metallib').is_file():
        raise RuntimeError('the macOS runtime archive is missing libmrt-runtime.dylib or default.metallib')

    demo = temp / 'MRTIPlug2Demo'
    demo.mkdir()
    for name in ('MRTIPlug2Demo.app', 'MRTIPlug2Demo.vst3'):
        run('ditto', out / name, demo / name)
    notices(demo, VST3_LICENSE)
    readme(demo, f'MRTIPlug2Demo {version}', DEMO,
           f'copy MRTIPlug2Demo.vst3 into {MAC_VST3} for your DAW and run it at 48 kHz, '
           'or open MRTIPlug2Demo.app.')

    stages, libraries = [demo], []
    for product, text in EMBEDDED.items():
        stage = temp / product
        stage.mkdir()
        stages.append(stage)
        for name in (f'{product}.app', f'{product}.vst3'):
            run('ditto', out / name, stage / name)
            # The dylibs import each other through @loader_path, and GGML finds its
            # Metal kernels beside its own dylib, so the whole runtime shares one
            # folder. In Resources, because codesign takes everything in
            # Contents/Frameworks or Contents/MacOS for code, and a .metallib isn't.
            target = stage / name / 'Contents/Resources/runtime'
            shutil.copytree(runtime, target)
            libraries += sorted(target.glob('*.dylib'))
        notices(stage, VST3_LICENSE)
        readme(stage, f'{product} {version}', text['about'],
               'it uses Metal and needs an Apple Silicon Mac with macOS 14 or later. ' + text['mac'],
               f'copy {product}.vst3 into {MAC_VST3} for your DAW and run it at 48 kHz, or open {product}.app.',
               MODELS.format(download=text['download'], models=f'~/Library/Application Support/{product}/models'),
               ONE_INSTANCE.format(model=text['model']))

    for stage in stages:
        check_build_paths(stage.rglob('*'), args.build_dir)

    # Inside out: libraries, then each bundle.
    for library in libraries:
        sign(library, identity)
    apps = [stage / f'{stage.name}.app' for stage in stages]
    plugins = [stage / f'{stage.name}.vst3' for stage in stages]
    for bundle in apps:
        sign(bundle, identity, entitlements)
    for bundle in plugins:
        sign(bundle, identity)
    for bundle in apps + plugins:
        run('codesign', '--verify', '--deep', '--strict', '--verbose=2', bundle)
    for stage in stages[1:]:
        for kind in ('.app', '.vst3'):
            check_runtime(stage / f'{stage.name}{kind}' / 'Contents/Resources/runtime/libmrt-runtime.dylib')

    if identity and all(notary):
        # Notarize every bundle in one submission, staple the tickets into
        # them, then archive the stapled bundles.
        submission = temp / 'notarize.zip'
        together = temp / 'notarize' / 'MRTIPlug2'
        together.mkdir(parents=True)
        for bundle in apps + plugins:
            run('ditto', bundle, together / bundle.name)
        run('ditto', '-c', '-k', '--keepParent', '--norsrc', together, submission)
        notarize(submission, *notary)
        for bundle in apps + plugins:
            run('xcrun', 'stapler', 'staple', bundle)
            run('xcrun', 'stapler', 'validate', bundle)
        for bundle in apps:
            run('spctl', '--assess', '--type', 'execute', '--verbose=2', bundle)
    return [(stage, f'{stage.name}-{version}-macos-arm64.zip') for stage in stages], 'macos'


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--load-runtime':
        print(load_runtime(Path(sys.argv[2])))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build-dir', required=True, type=Path)
    parser.add_argument('--runtime-dir', required=True, type=Path,
                        help='the plug-in runtime archives and SHA256SUMS, built from this checkout')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--tag', help=f'a release tag, {TAG_PREFIX}<version>')
    parser.add_argument('--require-signing', action='store_true')
    args = parser.parse_args()
    args.build_dir = args.build_dir.resolve()
    args.runtime_dir = args.runtime_dir.resolve()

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
