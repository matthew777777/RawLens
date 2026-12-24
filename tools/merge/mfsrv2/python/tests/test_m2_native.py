# SPDX-License-Identifier: Apache-2.0
"""M2: native constants that copy the draft's values, and (when built) the native nodes against the fixtures."""
import os
import re
import subprocess
import sys

from mfsrv2 import noise

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _cpp_const(name):
    s = open(os.path.join(ROOT, "src/main/cpp/cpu/noisefit.hpp")).read()
    return [float(x) for x in re.search(name + r"\[3\] = \{([^}]*)\}", s).group(1).split(",")]


def test_noise_fit_constants_equal_the_drafts():
    assert _cpp_const("kSpatial") == list(noise._noise_tau_stats())
    assert _cpp_const("kPair") == list(noise._pair_tau_stats())


def test_native_noise_fit_and_alignment_match_when_built():
    exe = os.path.join(ROOT, "host/build/mfsrv2_nodes")
    if not os.path.exists(exe):
        print("  (host build missing: skipped)")
        return
    r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "python/native/check_nodes.py"), "--backends", "noisefit,align64",
                        "--only", "_mfsrv2"], capture_output=True, text=True,
                       env={**os.environ, "MFSRV2_CONS_GATE": "0", "MFSRV2_NO_GRAIN_PRIOR": "1",
                            "MFSRV2_NO_LOCAL_PRIOR": "1"})   # the golden flows predate D98-D102
    assert r.returncode == 0 and "all within tolerance" in r.stdout, r.stdout[-2000:]
