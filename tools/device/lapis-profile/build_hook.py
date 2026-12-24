#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the owned metadata wrapper, never a modified vendor-library payload."""
import argparse
import pathlib
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument('--llvm-bin', type=pathlib.Path, required=True)
p.add_argument("--video-dsg", action="store_true")
p.add_argument("--video-hs", action="store_true", help="1920x1080 RAW, 4.17 ms (modes 14/3)")
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[3]
symbols = {'entry_count': 0xaf920, 'log_print': 0xaf420, 'original_body': 0x87244,
           'entry_for': 0xaf490, 'push_int': 0xaf3e0, 'push_long': 0xaf3f0,
           'update': 0xaf410, 'destroy': 0xaf450}
with tempfile.TemporaryDirectory() as work:
    elf = pathlib.Path(work) / 'hook.elf'
    subprocess.run([str(a.llvm_bin / 'aarch64-linux-android35-clang'), '-nostdlib',
                    *(['-DVIDEO_DSG=1'] if a.video_dsg else []), *(['-DVIDEO_HS=1'] if a.video_hs else []), '-no-pie', '-Wl,-Ttext=0x509a0', '-Wl,-e,hook',
                    *[f'-Wl,--defsym={k}={v:#x}' for k, v in symbols.items()],
                    str(root / 'tools/device/lapis-profile/metadata-hook.S'), '-o', str(elf)], check=True)
    subprocess.run([str(a.llvm_bin / 'llvm-objcopy'), '-O', 'binary', '--only-section=.text',
                    str(elf), str(root / 'app/src/github/assets/device-profiles' / ('lapis-hs-video-hook.bin' if a.video_hs else 'lapis-dsg-video-hook.bin' if a.video_dsg else 'lapis-50mp-hook.bin'))], check=True)
