// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.log2
import kotlin.math.pow

/**
 * Short frames for clipped highlights in a merge burst taken after the press. Using the light meter's own
 * reading as the trigger, and its limits below, follow RawLUX's Auto Highlight (koboltzz/RawLUX R2.0,
 * GPL-3.0-or-later). How short the frames are is decided by [LkrHdrDecision], as for ZSL.
 */
internal object HighlightFrames {
    class Meter(val generation: Int, val cameraId: String?, val timeMs: Long, val iso: Int, val nanos: Long, val clipped: Float) {
        /** Recent, same lens, and within half a stop of the exposure the photo will have. */
        fun fits(generation: Int, cameraId: String?, nowMs: Long, photo: SensorExposure): Boolean =
            generation == this.generation && cameraId == this.cameraId && nowMs - timeMs in 0L..MAX_AGE_MS &&
                iso > 0 && nanos > 0 && photo.iso > 0 && photo.exposureNanos > 0 &&
                abs(log2(photo.iso.toDouble() * photo.exposureNanos / (iso.toDouble() * nanos))) <= 0.5
    }

    /** Largest clipped share of the four RAW channels; a few single samples are hot pixels, not a highlight. */
    fun clipped(saturated: IntArray, totals: IntArray): Float = saturated.indices.maxOfOrNull { c ->
        val n = totals.getOrElse(c) { 0 }
        if (n > 0 && saturated[c] >= MIN_SAMPLES) saturated[c].toFloat() / n else 0f
    } ?: 0f

    /** The same from full-frame histograms, for spot and centre metering, where the counts above cover only a part. */
    fun clipped(bins: Array<IntArray>): Float = clipped(
        IntArray(bins.size) { c -> bins[c].takeLast(TOP_BINS).sum() }, IntArray(bins.size) { c -> bins[c].sum() })

    /** [base] darkened by [ev] (negative) with the shutter; ISO only takes what the shutter cannot. */
    fun shorten(base: SensorExposure, ev: Float, minNanos: Long?, minIso: Int?): SensorExposure {
        val wanted = (base.exposureNanos * 2.0.pow(ev.toDouble())).toLong().coerceAtLeast(1L)
        val nanos = wanted.coerceAtLeast(minNanos ?: wanted).coerceAtMost(base.exposureNanos)
        val iso = if (nanos == wanted) base.iso else
            (base.iso.toDouble() * wanted / nanos).toInt().coerceIn(minOf(minIso ?: 1, base.iso), base.iso)
        return SensorExposure(iso, nanos)
    }

    /** Normal frames first, short ones last, each in capture order; second = how many are short. */
    fun <T> shortLast(frames: List<T>, exposure: (T) -> Double): Pair<List<T>, Int> {
        val longest = frames.maxOfOrNull(exposure) ?: return frames to 0
        val (normal, short) = frames.partition { exposure(it) > longest * 0.6 }
        return (normal + short) to short.size
    }

    private const val MAX_AGE_MS = 900L
    private const val MIN_SAMPLES = 4
    private const val TOP_BINS = 3
}
