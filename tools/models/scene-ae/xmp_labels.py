# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the user's darktable exposure choice from .dng.xmp sidecars.

The darktable exposure module works on normalised camera RAW (after
rawprepare), the same domain as RawLens' correction EV, so its effective EV
(exposure, minus the camera exposure bias when "compensate" is on) is a
direct taste label. Prints one line per sidecar: path, ev, edited flag,
history length, tone modules in use.
"""
import base64
import re
import struct
import sys
import zlib


def params(hexstr):
    if hexstr.startswith("gz"):
        raw = zlib.decompress(base64.b64decode(hexstr[4:]))
    else:
        raw = bytes.fromhex(hexstr)
    return raw


def parse(path):
    s = open(path, encoding="utf-8", errors="replace").read()
    end = re.search(r'darktable:history_end="(\d+)"', s)
    end = int(end.group(1)) if end else 10 ** 9
    items = re.findall(r"<rdf:li\b(.*?)/>", s, re.S)
    hist = []
    for it in items:
        op = re.search(r'darktable:operation="([^"]+)"', it)
        if not op:
            continue
        num = re.search(r'darktable:num="(\d+)"', it)
        en = re.search(r'darktable:enabled="(\d)"', it)
        pa = re.search(r'darktable:params="([^"]+)"', it)
        ver = re.search(r'darktable:modversion="(\d+)"', it)
        mi = re.search(r'darktable:multi_priority="(\d+)"', it)
        hist.append(dict(op=op.group(1), num=int(num.group(1)) if num else len(hist),
                         en=en and en.group(1) == "1", p=pa.group(1) if pa else "",
                         v=int(ver.group(1)) if ver else 0, mi=int(mi.group(1)) if mi else 0))
    hist = [h for h in hist if h["num"] < end]
    # last state per (op, instance)
    state = {}
    for h in hist:
        state[(h["op"], h["mi"])] = h
    ev = 0.0
    n_exp = 0
    for (op, mi), h in state.items():
        if op != "exposure" or not h["en"]:
            continue
        try:
            raw = params(h["p"])
            mode, black, exposure = struct.unpack_from("<iff", raw, 0)
            comp = struct.unpack_from("<i", raw, 20)[0] if len(raw) >= 24 else 0
        except Exception:  # noqa: BLE001
            return None
        ev += exposure
        n_exp += 1
        bias = re.search(r'exif:ExposureBiasValue="([^"]+)"', s)
        if comp and bias:
            num, _, den = bias.group(1).partition("/")
            ev -= float(num) / float(den or 1)
    tones = sorted({op for (op, _), h in state.items() if h["en"] and op in (
        "filmicrgb", "sigmoid", "agx", "basecurve", "toneequal", "tonecurve", "rgbcurve", "shadhi", "rgblevels", "levels")})
    exp_hist = [h for h in hist if h["op"] == "exposure"]
    edited = len(exp_hist) > 1 or (n_exp and abs(ev - 0.7) > 1e-3) or n_exp > 1
    return ev, bool(edited), len(hist), tones


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = parse(p)
        if r is None:
            print(f"{p}\tERR")
        else:
            print(f"{p}\t{r[0]:+.3f}\t{int(r[1])}\t{r[2]}\t{','.join(r[3])}")
