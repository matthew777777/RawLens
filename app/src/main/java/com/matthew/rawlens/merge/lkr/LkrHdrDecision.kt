// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteOrder
import kotlin.math.pow

/**
 * LK-R HDR capture plan (Lecouat et al. 2022 on Lite): which forward frames to add to the ZSL 0 EV
 * frames, decided from the press-moment frame itself. Total frame count stays what the user set, so
 * the merge costs the same: the bracket frames replace the oldest ZSL frames.
 *
 * No fixed thresholds (memory: auto decisions derive from measurements):
 *  - Short frames whenever the frame has a real saturation plateau: samples piled up exactly at the
 *    frame's own maximum (the clip), more of them than the noise-wide band just below it holds (an
 *    unclipped tail thins out towards its maximum; a clip is a spike). Lamps and windows count: on
 *    synthetic bursts (research/lkr_synth_burst.py --lamp, 2026-12-03) swapping two 0 EV frames for
 *    short ones did not lower midtone PSNR, while the lamp went from 54 % to 99 % within 1/2 EV.
 *  - The short frames are [SHORT_EVS] = -3 and -6 EV: the old -2/-2 capped recovery at 4x clip, so a
 *    bulb (5-8 EV over a room exposure) stayed a white blob; -3/-6 was best or tied on every synthetic
 *    scene (lamp 4/6/8 stops, large lamp, sky-like HDR, mains flicker, 4x noise) against -2/-5, -2/-6,
 *    -4/-4, -5/-5 and -2/-4/-6.
 *  - A long frame when the shadows are read-noise limited (measured noise model of this frame:
 *    b > a * level at the 10th percentile), where a longer exposure gains more than one more frame,
 *    and the long frame keeps more than half the scene unclipped (median x 2^[LONG_EV] < clip).
 */
object LkrHdrDecision {
    /** Bracket steps (EV, shutter only), as the debug bracket (LKR_HDR_DEBUG_EVS). */
    val SHORT_EVS = floatArrayOf(-3f, -6f)
    const val LONG_EV = 1.5f

    data class Stats(
        /** Fraction of samples on the saturation plateau. */
        val clippedFraction: Double,
        /** Median and 10th percentile, black-subtracted, as a fraction of the clip (0..1). */
        val median: Double,
        val p10: Double,
        /** Measured noise of this frame, normalised units (variance = a x + b); null = unknown. */
        val noise: RawNoiseEstimate?
    )

    data class Plan(val evs: FloatArray) {
        val any: Boolean get() = evs.isNotEmpty()
        override fun equals(other: Any?) = other is Plan && evs.contentEquals(other.evs)
        override fun hashCode() = evs.contentHashCode()
        override fun toString() = "Plan(${evs.joinToString()})"
    }

    /**
     * [tileFraction] = one merge tile's share of the frame area (logged only, no longer gates). [longFits] = the long shutter stays
     * within the hand-shake cap.
     */
    fun decide(mode: LkrHdrMode, stats: Stats?, tileFraction: Double, longFits: Boolean, totalFrames: Int): Plan {
        if (mode == LkrHdrMode.OFF || totalFrames < 3) return Plan(FloatArray(0))
        val shorts: Boolean
        val long: Boolean
        if (mode == LkrHdrMode.ON) {
            shorts = true
            long = longFits
        } else {
            if (stats == null) return Plan(FloatArray(0))
            shorts = stats.clippedFraction > 0.0
            val n = stats.noise
            long = longFits && n != null && n.b > n.a * stats.p10 &&
                stats.median * 2.0.pow(LONG_EV.toDouble()) < 1.0
        }
        // Keep at least two 0 EV frames (reference + one) for the motion test.
        val room = totalFrames - 2
        val s = if (shorts) minOf(SHORT_EVS.size, room) else 0
        val l = if (long && room - s >= 1) 1 else 0
        return Plan(SHORT_EVS.copyOf(s) + FloatArray(l) { LONG_EV })
    }

    /**
     * Measures one RAW16 frame on a sparse grid (every [step]th 2x2 cell, all four CFA phases).
     * [black] in Camera2 reading order; [white] = white level. Null for unusable input.
     */
    internal fun measure(view: RawImageView, black: FloatArray, white: Float, step: Int = 8): Stats? {
        val buf = view.buffer ?: return null
        if (view.pixelStride != 2 || view.rowStride < view.width * 2 || black.size != 4) return null
        val sh = buf.duplicate().order(ByteOrder.nativeOrder()).asShortBuffer()
        val rs = view.rowStride / 2
        val w = view.width and 1.inv()
        val h = view.height and 1.inv()
        val n = ((w / 2 + step - 1) / step) * ((h / 2 + step - 1) / step) * 4
        val v = IntArray(n)
        var k = 0
        var max = 0
        for (y in 0 until h step 2 * step) for (x in 0 until w step 2 * step) for (p in 0..3) {
            val i = (y + p / 2) * rs + x + (p and 1)
            if (i >= sh.limit()) continue
            val s = sh.get(i).toInt() and 0xffff
            v[k++] = s
            if (s > max) max = s
        }
        if (k < 64) return null
        var plateau = 0
        for (i in 0 until k) if (v[i] >= max) plateau++
        val sorted = v.copyOf(k).also { it.sort() }
        val bl = black.average().toFloat()
        val range = (maxOf(max.toFloat(), white) - bl).coerceAtLeast(1f)
        fun level(q: Double) = ((sorted[((k - 1) * q).toInt()] - bl) / range).toDouble().coerceAtLeast(0.0)
        val noise = if (view.rowStride == view.width * 2) RawSceneNoise.sample(
            buf.duplicate().also { it.rewind() }, view.width, view.height, black, white
        )?.let { RawSceneNoise.fit(listOf(it)) } else null
        // A frame whose maximum is a single outlier is not clipped: the plateau must be its clip, a
        // spike above the band one noise sigma (at the top level) below it. Without a noise model, only
        // the plateau count is checked.
        val band = noise?.let { n ->
            val sigma = n.sigma(1.0) * range
            val lo = max - maxOf(1.0, sigma)
            (0 until k).count { v[it] < max && v[it] >= lo }
        } ?: 0
        val clipped = if (plateau >= 2 && plateau > band) plateau.toDouble() / k else 0.0
        return Stats(clipped, level(0.5), level(0.1), noise)
    }
}
