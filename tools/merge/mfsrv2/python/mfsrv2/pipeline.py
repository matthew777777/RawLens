# SPDX-License-Identifier: Apache-2.0
"""Composed draft (M1.7, CLI follows at M1.8): normalised RGGB burst -> linear RGB at 1x or 2x."""
from dataclasses import dataclass, field, replace

import numpy as np

from . import align, gather1, grey, kernel, merge, noise, robust, single


THIN = (0.72, 1.3)    # D78: k_detail, k_denoise factors


@dataclass
class Options:
    s: int = 1
    grey: str = "fir"                 # alignment grey (D6/D28)
    exposure: bool = True             # D34, D38; also scales frame n before merging
    dual: bool = True                 # D35
    edge: str = "mask"                # D29
    noise_gate: bool = True           # D47: block matching leaves its prediction only beyond the noise
    consensus: bool = True            # D43: unobservable motion directions from the neighbouring tiles
    camera_prior: bool = True         # D45: global camera motion decides period jumps (blurred check)
    local_prior: bool = False         # D98: ... and the motion the neighbouring tiles agree on
    grain_prior: bool = False         # D101: ... and grain decides next to moving things
    consensus_gate: float = 0.0       # D102: px; neighbours that contradict a tile do not pull it
    texture: bool = False             # D111: natural grain and texture after the colour steps
    luma: bool = False                # D108: brightness noise after the merge (DCT), judged on the merged image
    alias_sigma: bool = False         # D99: detail the robustness guide misses (aliased mesh) excuses a difference
    cross_check: bool = True          # D44: robustness near a tile border also checked with the tile across it
    per_channel: bool = True          # D24: per-channel noise model in the GAT and the robustness tables
    law: str = "threshold"            # D2
    paper_units: bool = False         # D3 toggle: raw-grey tensor with the paper's own D_th / D_tr
    k: dict = field(default_factory=dict)      # overrides of kernel parameters (experiments)
    fine_motion: bool = False         # D57: 4 px blocks choose among the neighbouring tiles' vectors and refine
    flow_median: bool = False         # D58: 3x3 median of the block vectors
    edge_reject: bool = False         # D59: rejection by the shift across the local edge, and the smaller local variance of both frames
    thin_kernels: bool = False        # D78
    burst_snr: bool = False           # D73: schedule from reference SNR x sqrt(frames)
    exposure_weight: bool = False     # D72: weight frames of other exposure by their noise
    small_tiles: bool = False         # D69: 16 px tiles at every light level
    unblock: bool = False             # D68: reference-only aliasing cap
    chroma: bool = False              # D66: colour noise after the merge, guided by green, limited to noise size
    colour_diff: bool = False         # D64: merge wb R - G and wb B - G instead of R and B
    colour_diff_merged: bool = False  # D64b: the green of those differences comes from a first merge of the burst
    chroma_kernel: int = 0            # D77: red / blue kernel exponent x (1 - 0.125 code); GPU default 4 (per channel)
    diff_lowpass: bool = False        # D81: low-pass wR - G, wB - G of the merge where colour is smooth (one pass, replaces D64b)
    demosaic: bool = False            # D60, D61: demosaic of the reference where the burst is rejected, blended softly
    scene_gate: bool = False          # D92: learned scene-change gate (pattern excess over the single-frame image), needs demosaic
    scene_gate_weights: str = ""      # D92 weights npz ("" = scene_gate.WEIGHTS); one with `pool` uses the D92b layout
    kernel_width: str = ""            # D93: learned k_denoise factor weights npz ("" = law rule); experiment, off
    scene_gate_post: bool = True      # D92: gate after the colour steps (default; before them: grass 0.0136-0.0139 vs 0.0087)
    scene_gate_single_tail: str = "difflp"   # D92 post: colour steps on the single-frame image: full | difflp (default, = full) | none
    robustness: bool = True
    prior: bool = True
    s3: bool = False                  # D39
    rob_opening: tuple | None = None  # (max, min) windows replacing the 5x5 robustness minimum (sr rob_open experiment)
    rc_rule: bool = True              # D8
    rmax_scaled: bool = True          # D40
    gather_order: int = 0             # B7 experiment: 1 = local linear fit instead of the weighted mean
    guide_resample: str = "approximating"   # D88: robustness guide resampling; MFSRv2 = "bicubic"
    kappa: float = 0.1                # B7 slope ridge
    mc: dict = field(default_factory=lambda: {"L": 500, "trials": 4000})


def pure(s=1, grey="fft"):
    """Paper/IPOL defaults, every MFSRv2 choice that changes the algorithm off (--analytic-wronski)."""
    return Options(s=s, grey=grey, exposure=False, dual=False, noise_gate=False, consensus=False, camera_prior=False, cross_check=False, edge="zero", per_channel=False, rmax_scaled=False)


MOVE_SPAN = (0.4, 1.2)            # D106: spread of the neighbouring tile motions, raw px


def mfsrv2(s=1, **kw):
    """Current MFSRv2 mode: the frozen M2 defaults plus the M2a corrections (D56-D61)."""
    d = dict(law=kernel.CONTEXT, fine_motion=True, flow_median=True, edge_reject=True, demosaic=True, chroma=True, small_tiles=True, burst_snr=True,
             thin_kernels=True, diff_lowpass=True, chroma_kernel=4, exposure_weight=True, guide_resample="bicubic", scene_gate=True, local_prior=True, grain_prior=True, luma=False, texture=True,
             consensus_gate=align.CONSENSUS_GATE, alias_sigma=True)
    return Options(s=s, **{**d, **kw})


def merge_burst(J, model, opt=None, tile=None, flows=None, **kw):
    o = replace(opt or Options(), **kw)
    if o.kernel_width:                                                    # D93: one factor map from the reference for every frame
        from . import kernel_width
        a1 = float(np.asarray(model.a).ravel()[min(1, np.size(model.a) - 1)]); b1 = float(np.asarray(model.b).ravel()[min(1, np.size(model.b) - 1)])
        kernel.KW_MAP = kernel_width.factor_map(np.asarray(J[0], np.float64), a1, b1, len(J), o.kernel_width)
        try:
            return merge_burst(J, model, replace(o, kernel_width=""), tile, flows)
        finally:
            kernel.KW_MAP = None
    if not o.colour_diff_merged:
        return _merge_burst(J, model, o, tile, flows)
    first, info = _merge_burst(J, model, replace(o, colour_diff_merged=False), tile, flows)   # D64b pass 1: plain merge, its green
    second, info2 = _merge_burst(J, model, o, tile, flows, green=first[..., 1])     # the same alignment again (deterministic)
    w = single.colour_edge_weight(first, o.s)                         # D64b: plain merge at strong colour edges
    return first + w[..., None] * (second - first), info2


def _merge_burst(J, model, opt=None, tile=None, flows=None, green=None, **kw):
    """J: list of normalised RGGB mosaics, J[0] = reference; model: noise.NoiseModel. Returns (rgb, info).

    flows: optional list of TileFlow to use instead of registering (ground-truth flow, shared-flow tests).
    """
    opt = replace(opt or Options(), **kw)
    merge.CHROMA_SCALE = 1.0 - 0.125 * opt.chroma_kernel if opt.per_channel else 1.0     # D77
    a, b = model.mosaic()
    if not opt.per_channel:
        model = noise.NoiseModel([a] * 3, [b] * 3, floor=model.floor)
    snr, _ = noise.snr(J[0], noise.monte_carlo(a, b, floor=model.floor, **opt.mc))
    p = {**noise.schedule(snr * (np.sqrt(len(J)) if opt.burst_snr else 1.0), noise.SCHEDULE_PAPER_RAW if opt.paper_units else None), **opt.k}
    if opt.thin_kernels:                                            # D78: thinner kernels than IPOL (1x mush)
        p["k_detail"], p["k_denoise"] = p["k_detail"] * THIN[0], p["k_denoise"] * THIN[1]
    T = tile or (16 if opt.small_tiles else p["T"])
    tables = noise.monte_carlo_guide(model, green_two_samples=opt.per_channel, **opt.mc)
    G1, step = grey.grey(J[0], opt.grey)
    rp, ref = align.pyramid(G1), robust.reference_stats(J[0], model if opt.alias_sigma else None)
    loss = robust.variance_loss(J[0], model) if opt.s3 else None
    acc = merge.Accumulator.empty(J[0].shape, opt.s)
    mm = gather1.Moments(J[0].shape, opt.s) if opt.gather_order == 1 else None
    nv = grey.noise_var(G1, model, opt.grey)
    pn = align.pyramid_noise(nv, lambda z: grey.grey(z, opt.grey)[0], opt.grey) if opt.noise_gate and opt.grey != "sqrt_quad" else None
    hess = align.tile_hessian(G1, align.grey_tile(T, step), nv) if (opt.consensus or opt.camera_prior) else None
    wb = single.white_balance(J[0]) if (opt.colour_diff or green is not None) else None
    info = {"snr": snr, "T": T, "params": p, "flows": [], "tile_flows": [], "r": [], "r_mean": []}
    mixed = False                                                   # D114: a frame of another exposure (1x only, no gain at 2x)
    if opt.exposure_weight and opt.exposure and opt.s == 1:
        mixed = any(abs((flows[k].gain if flows is not None else align.exposure_gain(G1, grey.grey(Jn, opt.grey)[0], max(align.grey_tile(T, step), 16))) - 1.0) > 0.05 for k, Jn in enumerate(J[1:]))
    for k, Jn in enumerate(J[1:]):
        tf = flows[k] if flows is not None else align.register(G1, grey.grey(Jn, opt.grey)[0], align.grey_tile(T, step), step, ref_pyr=rp,
                            edge=opt.edge, exposure=opt.exposure, dual=opt.dual, noise=pn)
        if flows is None and (opt.consensus or opt.camera_prior):
            f = tf.flow / step
            if opt.camera_prior:
                Gn = grey.grey(Jn, opt.grey)[0] / tf.gain
                f, took = align.camera_prior(G1, Gn, align.grey_tile(T, step), f, align.precision(hess, float(nv.mean())), local=opt.local_prior, grain=opt.grain_prior)
                info.setdefault("camera_prior", []).append(took)
            if opt.consensus:
                f = align.consensus(f, hess, float(nv.mean()), gate=opt.consensus_gate)
            tf = replace(tf, flow=f * step)
        span = robust.flow_span(tf.flow)                   # motion prior: always from the tiles
        info["tile_flows"].append(tf.flow)
        if opt.fine_motion or opt.edge_reject:
            Gn = grey.grey(Jn, opt.grey)[0] / tf.gain
        if opt.fine_motion:
            tf, span = align.fine_motion(tf, span, G1, Gn, float(nv.mean()))
            if opt.flow_median:
                tf = align.flow_median(tf)
        if opt.robustness:
            rob = lambda t, sp: robust.robustness(ref, Jn, t, tables, gain=tf.gain, prior=opt.prior, s3=loss, span=sp, kind=opt.guide_resample,
                                                  opening=opt.rob_opening,
                                                  sigma_from="both" if opt.edge_reject else "ref").r
            r = rob(tf, span)
            if opt.cross_check:
                r = robust.cross_tile(r, tf, span, rob)
            if opt.edge_reject:
                y, x = np.mgrid[:G1.shape[0], :G1.shape[1]].astype(np.float64)
                v = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
                moving = robust.at_tiles(span, x, y, tf.tile, tf.grey_step) > robust.EDGE_SPAN
                e = robust.edge_shift(G1, align.sample(Gn, y + v[..., 1], x + v[..., 0]), nv)
                r = r * robust.edge_weight(np.where(moving, e, np.maximum(e - robust.EDGE_STILL, 0.0)))   # D67: large shifts everywhere
        else:
            r = np.ones(J[0].shape)
        om = kernel.kernel_map(Jn, model, p, opt.law, opt.per_channel, not opt.paper_units, mixed=mixed)
        if opt.exposure_weight and abs(tf.gain - 1.0) > 0.05:     # D72: a longer / shorter frame counts by its noise, not as one frame
            a1, b1 = float(np.asarray(model.a).ravel()[1 if np.size(model.a) > 1 else 0]), float(np.asarray(model.b).ravel()[1 if np.size(model.b) > 1 else 0])
            from scipy.ndimage import uniform_filter                # level of the 3x3 window at the reference exposure (GPU: kernel window)
            y = np.clip(uniform_filter(Jn / tf.gain, 3, mode="mirror"), 0.0, None)
            g = tf.gain; e = np.clip((a1 * y + b1) * g ** 2 / np.maximum(a1 * g * y + b1, 1e-12), min(g, g * g), max(g, g * g))   # g .. g^2 (b < 0 fits)
            if opt.fine_motion or opt.edge_reject:                  # D106: where things move, a g times longer frame is smeared g times more
                yy, xx = np.mgrid[:Jn.shape[0], :Jn.shape[1]].astype(np.float64)
                m = np.clip((robust.at_tiles(span, xx, yy, tf.tile, tf.grey_step) - MOVE_SPAN[0]) / (MOVE_SPAN[1] - MOVE_SPAN[0]), 0.0, 1.0)
                e = e + m * m * (3.0 - 2.0 * m) * (np.minimum(e, 1.0 / g) - e)
            r = r * (e + np.clip((y * tf.gain - 0.8) / 0.1, 0.0, 1.0) * (1.0 - e))   # back to one frame near clipping (0.8 -> 0.9 white)
        if green is not None:
            yy, xx = np.mgrid[:Jn.shape[0], :Jn.shape[1]].astype(np.float64)
            Jm = single.to_differences_merged(Jn / tf.gain, wb, green, opt.s, robust.at_tiles(tf.flow, xx, yy, tf.tile, tf.grey_step))
        else:
            Jm = single.to_differences(Jn / tf.gain, wb) if opt.colour_diff else Jn / tf.gain
        merge.accumulate(acc, Jm, tf, om, r)
        if mm is not None:
            gather1.accumulate(mm, Jn / tf.gain, tf, om, r)
        info["flows"].append(tf)
        if opt.unblock:                                             # D68: cap r where the reference aliases and the motion varies
            ub = robust.unblock_score(J[0], model) if "ub" not in info else info["ub"]
            info["ub"] = ub
            y_, x_ = np.mgrid[:J[0].shape[0], :J[0].shape[1]].astype(np.float64)
            r = np.where(robust.at_tiles(robust.flow_span(tf.flow) if tf.tile > 4 else np.zeros((1, 1)), x_, y_, tf.tile, tf.grey_step) > 1e-4, np.minimum(r, 1.0 - ub), r) if tf.tile > 4 else np.minimum(r, 1.0 - ub)
        info["r"].append(r.astype(np.float32))
        info["r_mean"].append(float(r.mean()))
    om1 = kernel.kernel_map(J[0], model, p, opt.law, opt.per_channel, not opt.paper_units, mixed=mixed)
    rmax = merge.r_max(len(J), opt.rmax_scaled) if opt.rc_rule else None
    info["fallback"] = merge.accumulate_reference(acc, (single.to_differences_merged(J[0], wb, green, opt.s, np.zeros(J[0].shape + (2,))) if green is not None else single.to_differences(J[0], wb) if opt.colour_diff else J[0]), om1, None if opt.demosaic else rmax)
    info["Rc"], info["den"] = acc.Rc, acc.den
    out = merge.divide(acc)
    if opt.colour_diff or green is not None:
        out = single.from_differences(out, wb)
    if mm is not None:
        gather1.accumulate_reference(mm, J[0], om1)
        out, info["order1_share"] = gather1.solve(mm, out, info["fallback"], opt.kappa)
    one = None
    if opt.demosaic and rmax:
        share = single.burst_share(acc.Rc, rmax, opt.s, single.green_snr(J[0], a, b))
        info["fallback"] = share == 0.0
        one = single.reconstruct(J[0], om1, a, b, opt.s)
        out = out + (1.0 - share)[..., None] * (one - out)
        info["pre_merge"], info["pre_single"] = out, one                 # D92 inputs (before the colour steps)
    gate = opt.scene_gate and one is not None and opt.s == 1               # D92 (1x only: the carriers are the Bayer frequencies)

    def run_gate(o, f):
        from . import scene_gate
        wfile = opt.scene_gate_weights or scene_gate.WEIGHTS
        use_b = "pool" in np.load(wfile).files
        return (scene_gate.apply_b if use_b else scene_gate.apply)(J, o, f, info["r"], float(model.a[1]), float(model.b[1]), weights=wfile)

    def tail(o, chroma=True):
        before = o
        if opt.diff_lowpass:
            o = single.diff_lowpass(o, single.white_balance(J[0]), opt.s)
        if opt.chroma and chroma:
            o = single.chroma_denoise(o, model, 1.0 + np.repeat(np.repeat(acc.Rc, opt.s, 0), opt.s, 1), opt.s, single.white_balance(J[0]))
            if opt.texture and info["tile_flows"]:
                wr, wb = single.white_balance(J[0])
                o = single.natural_texture(o, before, acc.Rc, float(model.a[1]), float(model.b[1]), (wr, 1.0, wb), opt.s)
        if opt.luma and chroma and info["tile_flows"]:                    # one frame: nothing merged, as on the GPU
            sigma = p["k_detail"] * max(p["k_denoise"] * kernel.DENOISE_FLAT, 1.0)
            o = single.luma_dct(o, model, np.repeat(np.repeat(acc.Rc, opt.s, 0), opt.s, 1), opt.s, sigma,
                                single.noise_from_motion(info["tile_flows"], sigma, opt.s), single.white_balance(J[0]))
        return o

    if gate and not opt.scene_gate_post:
        out, info["scene_gate"] = run_gate(out, one)
    out = tail(out)
    if gate and opt.scene_gate_post:
        st = opt.scene_gate_single_tail
        out, info["scene_gate"] = run_gate(out, one if st == "none" else tail(one, st == "full"))
    return out, info


def estimate_noise(J, masks, floor, max_frames=6, tile=32, tols=(1 / 16, 1 / 8, 1 / 4, 1 / 2), learned=None, spread=None):
    """Burst fit (below), then the learned per-device prior if given: learned=(a_green, b_green[, samples]) (D90)."""
    burst = _estimate_burst(J, masks, floor, max_frames, tile, tols)
    if learned is None:
        return burst
    lm = noise.from_green(learned[0], learned[1], burst, learned[2] if len(learned) > 2 else 1.0)
    return noise.resolve(lm, burst, spread=spread or noise.LEARNED_SPREAD)


def _estimate_burst(J, masks, floor, max_frames, tile, tols):
    """Two-stage burst fit (D22, D30): spatial fit, then frame differences along the estimated motion.

    Stage 2 starts with frame pairs within 1/16 plane px of a whole-pixel shift and accepts looser pairs only
    when there are too few (D42). Scene texture can only raise either estimate, so of the two the one with
    the lower variance at the burst's median brightness is kept. File metadata is never used (plan section 8).
    """
    J, masks = J[:max_frames], masks[:max_frames]
    first = noise.fit_burst(J, masks=masks, floor=floor)
    if len(J) < 2:
        return first
    G = [grey.fir_lowpass(j) for j in J]
    rp = align.pyramid(G[0])
    flows = [align.register(G[0], g, tile, 1, ref_pyr=rp) for g in G[1:]]
    mu = float(np.median(J[0]))
    level = lambda m: float(np.mean([m.var(mu, c) for c in range(3)]))
    for tol in tols:
        try:
            second = noise.fit_burst_temporal(J[0], J[1:], flows, masks=masks[1:], ref_mask=masks[0], floor=floor, tol=tol)
        except ValueError:
            continue
        second.source = f"burst-fit (temporal, pairs within {tol:g} px)"
        return second if tol == tols[0] or level(second) < level(first) else first
    return first
