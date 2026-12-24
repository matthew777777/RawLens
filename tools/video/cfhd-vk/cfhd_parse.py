#!/usr/bin/env python3
"""Parse a CFHD sample: tags, lowpass bands and entropy-decoded highpass bands.
Codes come from cfhd_tables.h (dumped from the CineForm SDK, codeset cs17).
Usage: cfhd_parse.py sample.cfhd [out.npz]"""
import re, struct, sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

def load_codes():
    t = open(os.path.join(HERE, 'cfhd_tables.h')).read()
    end_code = int(re.search(r'BAND_END_CODE (0x[0-9a-f]+)', t).group(1), 16)
    end_size = int(re.search(r'BAND_END_SIZE (\d+)', t).group(1))
    vals = [int(x, 16) for x in re.findall(r'0x[0-9a-f]+', re.search(r'kCfhdValue\[\d+\] = \{(.*?)\};', t, re.S).group(1))]
    runs = re.findall(r'\{(\d+),(\d+),(0x[0-9a-f]+)\}', re.search(r'kCfhdRun\[\d+\] = \{(.*?)\};', t, re.S).group(1))
    mags = re.findall(r'\{(\d+),(0x[0-9a-f]+)\}', re.search(r'kCfhdMag\[\d+\] = \{(.*?)\};', t, re.S).group(1))
    codes = {}
    for m, (s, c) in enumerate(mags):   # magnitude code + sign bit (0 = +, 1 = -)
        s, c = int(s), int(c, 16)
        if m and s:
            codes[(s + 1, c << 1)] = ('v', m); codes[(s + 1, (c << 1) | 1)] = ('v', -m)
    # value -> companded magnitude, through the encoder value book
    inv = {k: v[1] for k, v in codes.items()}
    global COMPAND
    COMPAND = np.zeros(2048, np.int32)
    for i, e in enumerate(vals):
        if i: COMPAND[i] = inv[(e >> 27, e & 0x7ffffff)]
    for s, n, c in runs:
        s, n, c = int(s), int(n), int(c, 16)
        if s: codes.setdefault((s, c), ('r', n))
    codes[(end_size, end_code)] = ('end', 0)
    return codes

CODES = None
COMPAND = None  # index v & 2047 -> signed companded magnitude

def decode_band(data, count):
    global CODES
    CODES = CODES or load_codes()
    bits = ''.join(f'{b:08b}' for b in data)
    out = []; p = 0
    while True:
        for s in range(1, 33):
            k = CODES.get((s, int(bits[p:p + s], 2)))
            if k: break
        else:
            raise ValueError(f'bad code at bit {p}')
        p += s
        if k[0] == 'end': break
        if k[0] == 'r': out.extend([0] * k[1])
        else: out.append(k[1])
    if len(out) != count: print(f'  warn: decoded {len(out)} of {count}', file=sys.stderr)
    return np.array(out[:count], np.int32), p

def parse(path, verbose=False):
    d = open(path, 'rb').read(); i = 0
    st = {}; res = {}; ch = 0; pending_lowpass = False
    while i + 4 <= len(d):
        t, v = struct.unpack('>hH', d[i:i + 4]); a = abs(t)
        if 0x2000 <= a < 0x4000:
            n = (v + ((a & 0xff) << 16)) * 4
            if (a & 0xff00) == 0x2000:
                body = d[i + 4:i + 4 + n]
                if pending_lowpass:
                    w, h = st[27], st[28]
                    lp = np.frombuffer(body[4:4 + 2 * w * h], '>i2').reshape(h, w)
                    res[f'c{ch}_lowpass'] = lp.astype(np.int32); pending_lowpass = False
                else:
                    w, h, sb = st[49], st[50], st[51]
                    arr, used = decode_band(body[4:], w * h)
                    res[f'c{ch}_sb{sb}'] = arr.reshape(h, w)
                    res[f'c{ch}_sb{sb}_q'] = np.int32(st[53])
                    if verbose: print(f'ch{ch} sb{sb} {w}x{h} q{st[53]} bits {used} chunk {n}')
                i += 4 + n; continue
            i += 4; continue
        if a >= 0x4000: i += 4 + v * 4; continue
        st[a] = v
        if a == 62: ch = v
        if a == 35: pending_lowpass = True   # PIXEL_DEPTH precedes the lowpass chunk
        i += 4
    return res

if __name__ == '__main__':
    r = parse(sys.argv[1], verbose=True)
    if len(sys.argv) > 2: np.savez(sys.argv[2], **r)
