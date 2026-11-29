# SPDX-License-Identifier: Apache-2.0
"""Estimate and export layered motion from an LKRL_TRACE_PREFIX tile.

Example: python layered_alignment.py /tmp/run_tile_0_0 /tmp/motion.bin
Replay with LKRL_DENSE_FIELD=/tmp/motion.bin on the same single-tile burst.
Requires NumPy, SciPy, and OpenCV. The trace must use an unbracketed burst.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def spatial_labels(costs, image):
    """One pass of alpha expansion over an edge-weighted Potts model."""
    n, h, w = costs.shape
    count = h * w
    pixels = np.arange(count, dtype=np.int32).reshape(h, w)
    u = np.r_[pixels[:, :-1].ravel(), pixels[:-1].ravel()]
    v = np.r_[pixels[:, 1:].ravel(), pixels[1:].ravel()]
    guide = image.ravel()
    weight = .004 / (1.0 + np.abs(guide[u] - guide[v]) / .015)
    costs = costs.reshape(n, count)
    ids = pixels.ravel()
    labels = costs.argmin(axis=0)
    source, sink = count, count + 1
    rows = np.r_[np.full(count, source), ids, u, v]
    cols = np.r_[ids, np.full(count, sink), v, u]
    for label in range(n):
        old = (labels[u] != labels[v]) * weight
        switch_u = (label != labels[v]) * weight
        switch_v = (labels[u] != label) * weight
        pair = (switch_u + switch_v - old) * .5
        delta = (costs[label] - costs[labels, ids]).astype(np.float64)
        np.add.at(delta, u, switch_u - old - pair)
        np.add.at(delta, v, switch_v - old - pair)
        capacities = np.r_[np.maximum(delta, 0), np.maximum(-delta, 0), pair, pair]
        graph = csr_matrix((np.rint(capacities * 1e7).astype(np.int64), (rows, cols)),
                           shape=(count + 2, count + 2))
        residual = graph - maximum_flow(graph, source, sink).flow
        residual.eliminate_zeros()
        reachable = breadth_first_order(residual, source, return_predecessors=False)
        switched = np.ones(count + 2, dtype=bool)
        switched[reachable] = False
        labels[switched[:count]] = label
    return labels.reshape(h, w)


def prepare(quad):
    gray = cv2.GaussianBlur(quad.mean(axis=-1), (0, 0), .65)
    color = cv2.GaussianBlur(quad, (0, 0), .7)
    return gray, color


def estimate(moving, reference, windows, x, y):
    """Find moving-to-reference offsets in Bayer-cell pixels."""
    moving_gray, moving_color = moving
    reference_gray, reference_color = reference
    h, w = moving_gray.shape
    candidates = []
    for size, stride, hann in windows:
        for row in range(0, h - size + 1, stride):
            for col in range(0, w - size + 1, stride):
                region = np.s_[row:row + size, col:col + size]
                a, b = moving_gray[region], reference_gray[region]
                if min(a.std(), b.std()) < .003:
                    continue
                shift, response = cv2.phaseCorrelate(a.copy(), b.copy(), hann)
                if response > .14 and np.hypot(*shift) < 16:
                    candidates.append((response * (size / min(h, w)) ** .3, shift))

    shifts = []
    for _, shift in sorted(candidates, key=lambda item: -item[0]):
        if all(np.hypot(shift[0] - dx, shift[1] - dy) > .48 for dx, dy in shifts):
            shifts.append(shift)
        if len(shifts) == 7:
            break
    if len(shifts) <= 1:
        shift = np.asarray(shifts[0] if shifts else (0., 0.), dtype=np.float32)
        return np.broadcast_to(shift, (h, w, 2))

    # Compare colour channels on the Bayer-cell grid, with an edge cost to
    # propagate a coherent label through patches with weak local structure.
    costs = []
    for dx, dy in shifts:
        predicted = cv2.remap(reference_color, x + dx, y + dy, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
        residual = np.sqrt((predicted - moving_color) ** 2 + 1e-5).mean(axis=-1)
        costs.append(cv2.GaussianBlur(residual, (0, 0), 2.) + .0001 * np.hypot(dx, dy))
    costs = np.stack(costs)
    gh, gw = (h + 3) // 4, (w + 3) // 4
    coarse_cost = np.stack([cv2.resize(cost, (gw, gh), interpolation=cv2.INTER_AREA)
                            for cost in costs])
    coarse_guide = cv2.resize(moving_color.mean(axis=-1), (gw, gh), interpolation=cv2.INTER_AREA)
    coarse = spatial_labels(coarse_cost, coarse_guide)
    labels = cv2.resize(coarse.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(int)
    best = costs.mean(axis=(1, 2)).argmin()
    chosen = np.take_along_axis(costs, labels[None], axis=0)[0]
    if np.mean(costs[best] - chosen > .003) < .035:
        labels.fill(best)
    return np.asarray(shifts, dtype=np.float32)[labels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="tile trace prefix")
    parser.add_argument("output", type=Path, help="dense field file")
    args = parser.parse_args()
    read = lambda tag: Path(f"{args.trace}-{tag}")
    meta = json.loads(read("meta.json").read_text())
    k, h, w = (meta[key] for key in ("K", "h", "w"))
    if min(h, w) < 32 or (h | w) & 1:
        parser.error("tile dimensions must be even and at least 32")
    if read("exposure.f32").exists():
        parser.error("dense replay currently requires a trace without exposure normalization")
    raw = np.fromfile(read("raw.f32"), "<f4").reshape(k, h, w)
    # Sensor pixel centres map to Bayer-cell coordinates (u / 2 - .5).
    quads = raw.reshape(k, h // 2, 2, w // 2, 2).transpose(0, 1, 3, 2, 4).reshape(k, h // 2, w // 2, 4)
    cv2.setNumThreads(2)
    start = time.perf_counter()
    extent = min(h, w) // 2
    windows = [(n, stride, cv2.createHanningWindow((n, n), cv2.CV_32F))
               for n, stride in dict(((32, 16), (56, 24), (extent, extent))).items() if n <= extent]
    ref = prepare(quads[0])
    y, x = np.mgrid[:h // 2, :w // 2].astype(np.float32)
    with args.output.open("wb") as f:
        np.asarray((k, h, w), dtype="<i4").tofile(f)
        np.zeros((h, w, 2), dtype="<f4").tofile(f)
        for frame in quads[1:]:
            flow = estimate(prepare(frame), ref, windows, x, y)
            # Use sensor-pixel units for both displacement components.
            dense = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * 2
            dense.astype("<f4", copy=False).tofile(f)
    print(f"{k} frames, {w}x{h}: {(time.perf_counter() - start) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
