#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Make the standalone Apache-2.0 copy of LK-R v2 (plan §0.14 / D17, 2026-12-19). RawLens stays the source; run again to refresh.

  export_repo.py OUT_DIR [--models DIR] [--no-build] [--parity BURST ...]

OUT_DIR may be the git repo of an earlier export: only the exported files are replaced, .git and everything else stay.

Copies v2 (tools/merge/lkr-v2, python/lkr/v2), the Apache-2.0 parts of LK-R Lite's front end it runs on, the DNG reader (sr-pipeline
srp_dng / srp_context) and TinyDNG (MIT), adds the files of export/repo (README, run.sh, tests, CMakeLists ...), then checks:
  1. every copied source carries an Apache-2.0 (or, vendored, MIT) licence; GPL text or a private path fails the export;
  2. the copy builds (cmake, its own tree);
  3. --parity BURST ...: the copy's CLI output equals RawLens's lkrv2_apache output bit for bit, 1x and 2x, on a crop of each BURST.
Publishing is not part of this script (owner's go only)."""
import argparse, os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent                                    # tools/merge/lkr-v2
MERGE = V2.parent                                   # tools/merge
REPO = MERGE.parent.parent                          # RawLens
LITE = MERGE / 'lkr-lite/src/main/cpp'
LITE_HOST = MERGE / 'lkr-lite/host'
SRP = MERGE / 'sr-pipeline/src/main/cpp'
TINYDNG = REPO / 'app/src/main/cpp/deps/tinydng'
PY = REPO / 'python/lkr/v2'
MODELS = REPO / 'app/src/main/assets/models'   # lkr_v2.* (2x), lkr_v2_1x.* (1x)

V2_HOST_SKIP = {'v2_demosaic.cpp', 'v2_adjoint_check.cpp', 'v2_tile.cpp'}   # not part of the merge
V2_CMAKE = ['shaders.cmake', 'params.cmake', 'sources.cmake']
LITE_SRC = ['lkrl_gpu', 'lkrl_host', 'lkrl_mhc', 'lkrl_image', 'lkrl_finish', 'lkrl_full', 'lkrl_lfc', 'lkrl_blocksearch', 'lkrl_patchseed',
            'lkrl_gpulk', 'lkrl_phase']
LITE_SHADERS = ['lkfit', 'phase_fft', 'phase_cross', 'unet_conv', 'le_tensor', 'le_blur', 'le_apply', 'dln_apply', 'axn_apply', 'gcf_apply',
                'finelk']
SRP_FILES = ['srp_dng.cpp', 'srp_dng.h', 'srp_pixel_colour.h', 'srp_context.cpp', 'srp_context.h', 'srp_pipeline.h', 'srp_dispatch.h']
PY_FILES = ['burst.py', 'preview.py', 'ops_v2.py', 'hqs_v2.py', 'steps_v2.py', 'steps_parity.py']   # the method; training and research stay in RawLens
TEMPLATE = HERE / 'repo'
OWN = ['vulkan', 'python', 'models', 'assets', 'README.md', 'LICENSE', 'NOTICE', 'run.sh', '.gitignore']   # what an export writes
PRIVATE = re.compile(r'/Users/|/home/|RawLens-prior|\.opencode')
GPL = re.compile(r'GPL-[0-9]|GNU General Public', re.I)
OK_LIC = re.compile(r'SPDX-License-Identifier:\s*(Apache-2\.0|MIT)')


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def lite_headers(sources):
    """The front end's headers these files include, directly or not (but the GPL one only the other build uses)."""
    todo, seen = list(sources), set()
    while todo:
        for h in re.findall(r'#include "(lkrl_\w+\.h)"', todo.pop().read_text()):
            if h not in seen and h != 'lkrl_unet.h':
                seen.add(h)
                todo.append(LITE / h)
    return sorted(seen)


def export(out):
    if out.exists() and any(out.iterdir()):
        if not (out / 'vulkan/host/v2_pipeline.cpp').exists():
            raise SystemExit(f'export: {out} is not empty and not an earlier export')
        for n in OWN:
            p = out / n
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    files = []
    v = out / 'vulkan'
    for f in sorted((V2 / 'host').rglob('*')):
        if f.suffix in ('.cpp', '.h') and f.name not in V2_HOST_SKIP:
            files.append(copy(f, v / f.relative_to(V2)))
    for f in sorted((V2 / 'shaders').iterdir()):
        files.append(copy(f, v / 'shaders' / f.name))
    for f in LITE_SRC:
        files.append(copy(LITE / f'{f}.cpp', v / 'lite' / f'{f}.cpp'))
    for f in lite_headers([LITE / f'{n}.cpp' for n in LITE_SRC] + [LITE_HOST / 'lkrl_full_run.cpp'] + files):
        files.append(copy(LITE / f, v / 'lite' / f))
    for s in LITE_SHADERS:
        files.append(copy(LITE / 'shaders' / f'{s}.comp', v / 'lite/shaders' / f'{s}.comp'))
    files.append(copy(LITE / 'shaders/lite_common.glsl', v / 'lite/shaders/lite_common.glsl'))
    files.append(copy(LITE_HOST / 'lkrl_full_run.cpp', v / 'cli/lkrv2_run.cpp'))
    for f in SRP_FILES:
        files.append(copy(SRP / f, v / 'srp' / f))
    files.append(copy(SRP / 'shaders/align.comp', v / 'srp/shaders/align.comp'))
    for f in TINYDNG.iterdir():
        if f.is_file():
            copy(f, v / 'deps/tinydng' / f.name)   # MIT, vendored: licence file kept, not scanned per file
    for f in PY_FILES:
        files.append(copy(PY / f, out / 'python' / f))
    for f in sorted(TEMPLATE.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.name != '.DS_Store':
            to = {'CMakeLists.txt': 'vulkan/CMakeLists.txt', 'gitignore': '.gitignore'}.get(f.name, f.relative_to(TEMPLATE))
            copy(f, out / to)
            if f.suffix in ('.py', '.sh'):
                files.append(out / to)
    return files


def check_licences(files):
    bad = []
    for f in files:
        t = f.read_text(errors='replace')
        head = t[:2000]
        if GPL.search(head) or not OK_LIC.search(head):
            bad.append(f'{f}: licence')
        if PRIVATE.search(t):
            bad.append(f'{f}: private path {PRIVATE.search(t)[0]}')
    return bad


def build(out, glslc=None):
    b = out / 'vulkan/build'
    extra = [f'-DGLSLC={glslc}'] if glslc else []
    subprocess.run(['cmake', '-S', str(out / 'vulkan'), '-B', str(b), '-DCMAKE_BUILD_TYPE=Release'] + extra, check=True, stdout=subprocess.DEVNULL)
    r = subprocess.run(['nice', '-n', '15', 'cmake', '--build', str(b), '-j', '2'], capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout[-4000:] + r.stderr[-2000:])
        raise SystemExit('export: the copy does not build')
    return b / 'lkrv2_run'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--models', default=str(MODELS), help='folder with lkr_v2.* / lkr_v2_1x.* to copy into models/ (default: the app\'s)')
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--parity', nargs='+', help='burst folders for the bit-exact check against RawLens lkrv2_apache')
    ap.add_argument('--glslc', help='shader compiler (parity: the one RawLens build/current used; another glslc gives other SPIR-V)')
    a = ap.parse_args()
    out = Path(a.out).resolve()
    files = export(out)
    for f in V2_CMAKE:
        copy(V2 / f, out / 'vulkan' / f)
    if a.models:
        for f in sorted(Path(a.models).iterdir()):
            if re.match(r'lkr_v2(_1x)?\.(txt|hgf\.bin)$', f.name):
                copy(f, out / 'models' / f.name)
    bad = check_licences(files)
    if bad:
        raise SystemExit('export: not fit to leave RawLens:\n  ' + '\n  '.join(bad))
    print(f'export: {len(files)} files, all Apache-2.0 / MIT')
    if a.no_build:
        return
    if a.parity and not a.glslc:   # same compiler as the RawLens build, else the SPIR-V (and the last bits) differ
        m = re.search(r'^V2_GLSLC:FILEPATH=(.*)$', (V2 / 'build/current/CMakeCache.txt').read_text(), re.M)
        a.glslc = m and m.group(1)
    exe = build(out, a.glslc)
    print('export: built', exe)
    if a.parity:
        ref = V2 / 'build/current/lkrv2_apache'
        if not a.models or not ref.exists():
            raise SystemExit('export: --parity needs --models and RawLens build/current/lkrv2_apache')
        bad = 0
        for burst in a.parity:
            for s in (1, 2):
                raw = []
                for e, o in ((exe, out / 'parity_copy.dng'), (ref, out / 'parity_rawlens.dng')):   # each with its own model files
                    r = subprocess.run([str(e), burst, str(o), '--s', str(s), '--crop', '640', '640', '--frames', '8'], capture_output=True, text=True)
                    if r.returncode:
                        raise SystemExit(f'export: {e.name} failed on {burst}\n{r.stderr[-800:]}')
                    raw.append((o.read_bytes(), Path(str(o) + '.f32').read_bytes()))
                    o.unlink(); Path(str(o) + '.f32').unlink()
                same = raw[0] == raw[1] and len(raw[0][1]) > 0
                bad += not same
                print(f'export: parity {Path(burst).name} {s}x', 'bit-identical' if same else 'DIFFERENT', flush=True)
        if bad:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
