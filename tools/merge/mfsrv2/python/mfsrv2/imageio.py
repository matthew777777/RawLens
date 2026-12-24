# SPDX-License-Identifier: Apache-2.0
"""Output files of the draft: 16-bit linear TIFF and an 8-bit preview. No third-party TIFF dependency."""
import struct

import numpy as np

XYZ_FROM_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]])


def write_tiff16(path, rgb):
    """Uncompressed little-endian RGB TIFF, 16 bit per channel, value 1.0 = 65535 (clipped to [0, 1])."""
    a = np.round(np.clip(rgb, 0.0, 1.0) * 65535.0).astype("<u2")
    h, w, c = a.shape
    if c != 3 or a.nbytes >= 2 ** 32 - 1024:
        raise ValueError(f"cannot write {a.shape} as a classic RGB TIFF")
    tags = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 3, None), (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, None),
            (277, 3, 1, 3), (278, 4, 1, h), (279, 4, 1, a.nbytes), (284, 3, 1, 1)]
    bits_at = 8 + 2 + 12 * len(tags) + 4
    data_at = bits_at + 6
    out = bytearray(struct.pack("<2sHI", b"II", 42, 8) + struct.pack("<H", len(tags)))
    for tag, typ, n, v in tags:
        v = bits_at if tag == 258 else data_at if tag == 273 else v
        out += struct.pack("<HHI", tag, typ, n) + (struct.pack("<HH", v, 0) if typ == 3 and n == 1 else struct.pack("<I", v))
    out += struct.pack("<I", 0) + struct.pack("<3H", 16, 16, 16)
    with open(path, "wb") as fh:
        fh.write(out)
        fh.write(a.tobytes())


def camera_to_srgb(cam_from_xyz):
    """Linear white-balanced camera RGB -> linear sRGB, white preserved (rows of the inverse normalised)."""
    m = np.asarray(cam_from_xyz, dtype=np.float64)[:3] @ XYZ_FROM_SRGB
    return np.linalg.inv(m / m.sum(axis=1, keepdims=True))


def _balanced(rgb, wb, cam_from_xyz):
    v = np.asarray(rgb, dtype=np.float64)
    if wb is not None:
        wb = np.asarray(wb, dtype=np.float64)[:3]
        v = np.minimum(v * (wb / wb.min()), 1.0)
    if cam_from_xyz is not None and np.any(cam_from_xyz):
        v = v @ camera_to_srgb(cam_from_xyz).T
    return v


def preview_exposure(rgb, wb=None, cam_from_xyz=None):
    return 0.95 / max(float(np.quantile(_balanced(rgb, wb, cam_from_xyz).max(axis=-1), 0.995)), 1e-6)


def rotate(v, flip):
    return np.rot90(v, {0: 0, 3: 2, 5: 1, 6: 3}.get(flip, 0))


def preview(rgb, wb=None, cam_from_xyz=None, flip=0, exposure=None):
    """uint8 sRGB preview: white balance, highlight clip, colour matrix, exposure, sRGB curve. For looking only."""
    v = _balanced(rgb, wb, cam_from_xyz)
    g = exposure if exposure is not None else 0.95 / max(float(np.quantile(v.max(axis=-1), 0.995)), 1e-6)
    v = np.clip(v * g, 0.0, 1.0)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.round(rotate(v, flip) * 255).astype(np.uint8)
