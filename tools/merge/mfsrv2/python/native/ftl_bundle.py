# SPDX-License-Identifier: Apache-2.0
"""Packs the Android node binary, its shaders and every fixture (as check_nodes exports them) into one tar for a phone
(android/run.sh unpacks it). Run host/build_android.sh first.

  python native/ftl_bundle.py OUT.tar
"""
import json
import os
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_nodes  # noqa: E402


def main(out):
    man = json.load(open(os.path.join(check_nodes.ROOT, "fixtures/manifest.json")))["fixtures"]
    build = check_nodes.BUILD + "-android"
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(out, "w") as tar:
        tar.add(os.path.join(build, "mfsrv2_nodes"), "mfsrv2_nodes")
        tar.add(os.path.join(build, "spv"), "spv")
        for key, entry in man.items():
            z = np.load(os.path.join(check_nodes.ROOT, "fixtures/data", key + ".npz"))
            d = os.path.join(tmp, key)
            os.makedirs(d)
            check_nodes.export({k: z[k] for k in z.files}, entry, d)
            tar.add(d, f"fx/{key}")
    print(out, os.path.getsize(out) // 2 ** 20, "MiB")


if __name__ == "__main__":
    main(sys.argv[1])
