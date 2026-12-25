# SPDX-License-Identifier: Apache-2.0
"""The start-up check of the graphics chip (vk_context.hpp, missingFor) asks for exactly what the shaders use."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHADERS = ROOT / "shaders"


def _source(path, seen=()):
    def include(m):
        for d in (path.parent, SHADERS, SHADERS / "nodes"):
            p = d / m.group(1)
            if p.exists() and p not in seen:
                return _source(p, seen + (p,))
        return ""
    return re.sub(r'#include\s+"([^"]+)"', include, path.read_text())


def test_limits_cover_every_shader():
    src = [re.sub(r"//.*", "", _source(p)) for p in SHADERS.rglob("*.comp")]
    assert len(src) > 50
    images = max(len(re.findall(r"uniform\s+(?:\w+\s+)*[iu]?image2D\w*\s+\w+", s)) for s in src)
    buffers = max(len(re.findall(r"layout\([^)]*binding[^)]*\)\s*(?:\w+\s+)*buffer\b", s)) for s in src)
    want = re.search(r"kNeedStorageImages = (\d+), kNeedStorageBuffers = (\d+)",
                     (ROOT / "src/main/cpp/framework/vk_context.hpp").read_text())
    assert (images, buffers) == tuple(map(int, want.groups()))
