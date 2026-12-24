# SPDX-License-Identifier: Apache-2.0
"""Writes noise_d121.json: today's Python noise fit (D121: never below zero in the dark) on every fixture's own noise area. The fixtures keep the
values their merge arrays were made with; check_nodes.py compares the native fit with these."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from mfsrv2 import cfa, noise, pipeline  # noqa: E402

out = {}
for key, e in json.load(open(os.path.join(HERE, "manifest.json")))["fixtures"].items():
    z = np.load(os.path.join(HERE, "data", key + ".npz"))
    n = [cfa.normalize(r, e["black"], e["white"]) for r in z["raw_noise_area" if "raw_noise_area" in z.files else "raw"]]
    m = pipeline.estimate_noise([x[0] for x in n], [~(x[1] | x[2]) for x in n], noise.quantisation_floor(e["white"], e["black"]))
    a, b = m.a, m.b
    if np.ptp(z["noise_a"]) == 0 and np.ptp(z["noise_b"]) == 0:             # pure mode: one model for the mosaic
        a, b = (np.full(3, v) for v in m.mosaic())
    out[key] = {"noise_a": a.tolist(), "noise_b": b.tolist()}
    print(key, "stored", z["noise_a"], z["noise_b"], "now", a, b, flush=True)
json.dump(out, open(os.path.join(HERE, "noise_d121.json"), "w"), indent=1)
