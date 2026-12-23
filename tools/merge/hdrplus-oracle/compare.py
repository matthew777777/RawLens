# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""compare.py <input-dir> <oracle.f32 (raw units)> <ours.f32 (normalized)> [label] [ref]: difference in DN."""
import sys
import numpy as np
d, o, u = sys.argv[1:4]
rows = [l.split() for l in open(d + "/meta.txt")]
w, h, n = map(int, rows[0])
ref = int(sys.argv[5]) if len(sys.argv) > 5 else n // 2
m = [float(v) for v in rows[1 + ref]]
b = np.tile(np.array(m[:4], np.float64).reshape(2, 2), (h // 2, w // 2))
white = m[4]
O = np.fromfile(o, "<f4").reshape(h, w).astype(np.float64)
U = np.fromfile(u, "<f4").reshape(h, w) * np.maximum(1.0, white - b) + b
e = np.abs(O - U)
print("%-26s PSNR %6.1f dB  max %9.4f DN  mean %.5f  >0.5DN %.4f%%  >1DN %.4f%%  bias %+.5f" % (
    sys.argv[4] if len(sys.argv) > 4 else "", 10 * np.log10(white ** 2 / max((e ** 2).mean(), 1e-30)), e.max(), e.mean(),
    (e > .5).mean() * 100, (e > 1).mean() * 100, (U - O).mean()))
