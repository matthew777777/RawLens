# SPDX-License-Identifier: Apache-2.0
"""Offline subpixel refinement of a reference-to-moving Bayer-cell field.

Input NPZ arrays: reference and moving (H,W,4) normalized CFA quads, initial
(H,W,2) reference-to-moving displacements in Bayer-cell pixels.
The output NPY preserves the input field convention.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def features(quads):
    gray = np.sqrt(np.maximum(quads.mean(axis=-1), 0) + .006)
    blur = cv2.GaussianBlur(gray, (5, 5), .85)
    dx = cv2.Sobel(blur, -1, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(blur, -1, 0, 1, ksize=3, scale=.125)
    return np.stack((blur, 1.6 * dx, 1.6 * dy), axis=-1)


def residual_step(reference, moving, flow, x, y, radius):
    h, w = flow.shape[:2]
    map_x, map_y = x + flow[..., 0], y + flow[..., 1]
    scores = []
    for dy in (-radius, 0, radius):
        for dx in (-radius, 0, radius):
            warped = cv2.remap(moving, map_x + dx, map_y + dy, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
            error = reference - warped
            cost = (np.sqrt(error * error + .00003) - np.sqrt(.00003)).sum(axis=-1)
            # Aggregate the broad spatial support on a quarter-resolution grid.
            low = cv2.resize(cost, ((w + 3) // 4, (h + 3) // 4), interpolation=cv2.INTER_AREA)
            low = cv2.GaussianBlur(low, (0, 0), 3.5)
            scores.append(cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR))
    cost = np.stack(scores).reshape(3, 3, h, w)
    center = cost[1, 1]
    gx = (cost[1, 2] - cost[1, 0]) * .5 / radius
    gy = (cost[2, 1] - cost[0, 1]) * .5 / radius
    xx = np.maximum(0, cost[1, 2] + cost[1, 0] - 2 * center) / radius**2 + .012
    yy = np.maximum(0, cost[2, 1] + cost[0, 1] - 2 * center) / radius**2 + .012
    xy = (cost[2, 2] + cost[0, 0] - cost[2, 0] - cost[0, 2]) * .25 / radius**2
    limit = .8 * np.sqrt(xx * yy)
    xy = np.clip(xy, -limit, limit)
    determinant = xx * yy - xy * xy
    delta = np.stack(((xy * gy - yy * gx) / determinant,
                      (xy * gx - xx * gy) / determinant), axis=-1)
    return (flow + np.clip(delta, -radius, radius) * .6).astype(np.float32, copy=False)


def smooth(flow):
    h, w = flow.shape[:2]
    radius = 8
    pad = np.pad(flow, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    numerator = np.zeros_like(flow)
    denominator = np.ones_like(flow[..., :1])
    for dy in (-radius, 0, radius):
        for dx in (-radius, 0, radius):
            if dx == dy == 0:
                continue
            delta = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w] - flow
            weight = np.exp(-np.sum(delta * delta, axis=-1, keepdims=True) / .045)
            numerator += weight * delta
            denominator += weight
    return flow + numerator / denominator


def refine(reference, moving, initial):
    reference, moving, initial = (np.asarray(a, dtype=np.float32)
                                  for a in (reference, moving, initial))
    if (reference.ndim != 3 or reference.shape[-1] != 4 or moving.shape != reference.shape
            or initial.shape != (*reference.shape[:2], 2) or min(reference.shape[:2]) < 16):
        raise ValueError("expected two matching H×W×4 Bayer quad arrays and an H×W×2 initial field")
    if not all(np.isfinite(a).all() for a in (reference, moving, initial)):
        raise ValueError("input images and motion must be finite")

    ref_gray, mov_gray = (cv2.GaussianBlur(a.mean(axis=-1), (0, 0), .65)
                          for a in (reference, moving))
    scale = 230 / max(.05, float(np.quantile(ref_gray, .998)))
    ref8, mov8 = (np.clip(a * scale, 0, 255).astype(np.uint8) for a in (ref_gray, mov_gray))
    variational = cv2.VariationalRefinement_create()
    variational.setAlpha(45)
    variational.setGamma(18)
    variational.setFixedPointIterations(5)
    variational.setSorIterations(6)
    flow = variational.calc(ref8, mov8, np.ascontiguousarray(initial).copy())
    a, b = features(reference), features(moving)
    h, w = flow.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    for radius in (.35, .225):
        flow = residual_step(a, b, flow, x, y, radius)
    return smooth(flow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with np.load(args.input) as data:
        result = refine(data["reference"], data["moving"], data["initial"])
    np.save(args.output, result)


if __name__ == "__main__":
    main()
