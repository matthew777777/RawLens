# SPDX-License-Identifier: Apache-2.0
"""M1.10: the fixture replay stays in step with pipeline.merge_burst; stored fixtures match their manifest."""
import json
import os

import numpy as np

from fixtures import make_fixtures as F
from gen import honest
from mfsrv2 import noise, pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(os.path.dirname(HERE), "fixtures")


def test_replay_equals_pipeline_in_both_modes():
    hr = honest.chart("noise_texture", 400, 400, seed=5)
    b = honest.make_burst(hr, 96, 96, 4, 5, K=2, s=2, noise="lapis_day", S=2, roll_deg=0.3)
    J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
    M = [(r > 64) & (r < 1023) for r in b["raw"]]
    model = pipeline.estimate_noise(J, M, noise.quantisation_floor(1023, 64))
    for opt in (pipeline.pure(s=2), pipeline.Options(s=2)):
        d = F.replay(J, model, opt)
        ref, _ = pipeline.merge_burst(J, model, opt)
        assert np.array_equal(ref, d["rgb"])
        assert d["flow"].shape[0] == len(J) - 1 and d["r_mean"].shape == (len(J) - 1,)


def test_stored_fixtures_match_the_manifest():
    path = os.path.join(FIX, "manifest.json")
    if not os.path.exists(path):
        return
    man = json.load(open(path))
    for key, entry in man["fixtures"].items():
        f = os.path.join(FIX, "data", key + ".npz")
        if not os.path.exists(f):
            continue                                       # data is git-ignored; regenerate with make_fixtures.py
        z = np.load(f)
        assert set(z.files) == set(entry["arrays"]), key
        for k in ("rgb", "flow", "noise_a"):
            assert F.sha(z[k]) == entry["arrays"][k]["sha256"], (key, k)
