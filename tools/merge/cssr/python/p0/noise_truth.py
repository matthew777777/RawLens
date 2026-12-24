# SPDX-License-Identifier: Apache-2.0
"""MFSRv2 burst noise fit (pipeline.estimate_noise) vs the generator's true (a, b), per channel."""
import sys
import numpy as np
from common import noise_model, normalised, scene_burst
for sc in sys.argv[1].split(","):
    for nz in sys.argv[2].split(","):
        for amp in map(float, sys.argv[3].split(",")):
            z = scene_burst(sc, nz, 1, amp, 3.0); J = normalised(z["raw"]); m = noise_model(J, z["raw"]); a, b = z["noise"]
            A, B = np.asarray(m.a, float).ravel(), np.asarray(m.b, float).ravel()
            # variance at mid-grey 0.18 and at 0.02 (shadows), estimate / truth
            r = lambda y: (A * y + B) / (a * y + b)
            print(f"{sc:8s} {nz:5s} amp {amp:.1f}  true a {a:.2e} b {b:.2e} | fit a {np.array2string(A, precision=2)} b {np.array2string(B, precision=2)}"
                  f" | var ratio @0.18 {np.array2string(r(0.18), precision=2)} @0.02 {np.array2string(r(0.02), precision=2)}", flush=True)
