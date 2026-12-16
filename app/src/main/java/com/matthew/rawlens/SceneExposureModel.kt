// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Learned scene-referred exposure placement (v2, 2026-12-08).
 *
 * A small MLP maps meter features of the camera-linear frame (log histogram,
 * 8x6 zone grid, percentiles, clip fraction, absolute scene level from the
 * capture's EV100, optional focus point) to the scene-linear correction EV
 * applied before the display transform. It is trained in tools/models/scene-ae on
 * synthetic, physically scaled scenes whose labels come from an incident-light
 * oracle (grey card under the key illuminant -> middle grey, night keeps a
 * darker key, broad highlights keep gradation); see docs/refactor/scene-ae-v2.md.
 *
 * [features] MUST stay in step with tools/models/scene-ae/features.py: the parity
 * test feeds both the same samples.
 */
object SceneExposureModel {
    const val LOG_FLOOR = -14.0
    const val HIST_BINS = 48
    private const val HIST_LO = -14.0
    private const val HIST_HI = 4.0
    const val GRID_X = 8
    const val GRID_Y = 6
    private val PERCENTILES = doubleArrayOf(0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999)
    private const val CLIP_FRACTION_OF_CEILING = 0.97
    /** Normalised RAW level of an 18 % card at the ISO-"correct" exposure (~0.5 EV headroom). */
    const val GREY_AT_CORRECT = 0.127
    private const val FOCUS_RADIUS = 0.15
    /** Default of the "sky protection" slider; the model input is log2(default / value). */
    const val SKY_PROTECTION_DEFAULT = 0.85
    val N_FEATURES = HIST_BINS + GRID_X * GRID_Y + 2 + PERCENTILES.size + 2 + 2 + 4 + 1
    const val EV_MIN = -5.0
    const val EV_MAX = 6.0
    private const val LN_2 = 0.6931471805599453
    private val FLOOR_LINEAR = Math.pow(2.0, LOG_FLOOR)

    /** Summary statistics the callers log; filled by [features]. */
    class Stats {
        var logMean = 0.0
        var geoMeanLog2 = 0.0
        var p999Linear = 0.0
        var sceneEv100: Double = Double.NaN
    }

    private fun log2(v: Double) = ln(v) / LN_2

    /**
     * @param values normalised camera-linear samples (any sign; NaN/inf skipped by caller)
     * @param xs region-normalised sample positions in [0,1)
     * @param ev100 capture EV100 of the sampled data's exposure, null when unknown
     * @param focus region-normalised focus point, null for none
     * @param skyProtection the user's sky-protection bias (0.6..1.0; lower protects broad highlights more)
     */
    fun features(
        values: FloatArray, xs: FloatArray, ys: FloatArray, count: Int,
        ev100: Double?, focus: Pair<Float, Float>?, stats: Stats? = null,
        logScratch: DoubleArray = DoubleArray(count),
        skyProtection: Double = SKY_PROTECTION_DEFAULT
    ): DoubleArray {
        require(count > 0 && logScratch.size >= count)
        val out = DoubleArray(N_FEATURES)
        val sums = DoubleArray(GRID_X * GRID_Y)
        val cnts = IntArray(GRID_X * GRID_Y)
        val binWidth = (HIST_HI - HIST_LO) / HIST_BINS
        var posSum = 0.0
        var logSum = 0.0
        var maxV = Double.NEGATIVE_INFINITY
        for (i in 0 until count) {
            val v = values[i].toDouble()
            val pos = max(v, 0.0)
            posSum += pos
            if (v > maxV) maxV = v
            val lg = log2(max(v, FLOOR_LINEAR))
            logScratch[i] = lg
            logSum += lg
            val bin = floor((lg - HIST_LO) / binWidth).toInt().coerceIn(0, HIST_BINS - 1)
            out[bin] += 1.0
            val cx = min((xs[i] * GRID_X).toInt(), GRID_X - 1)
            val cy = min((ys[i] * GRID_Y).toInt(), GRID_Y - 1)
            val cell = cy * GRID_X + cx
            sums[cell] += pos
            cnts[cell]++
        }
        for (b in 0 until HIST_BINS) out[b] /= count.toDouble()
        var o = HIST_BINS
        val mean = posSum / count
        val lmean = log2(max(mean, FLOOR_LINEAR))
        for (c in 0 until GRID_X * GRID_Y) {
            if (cnts[c] > 0) {
                val m = sums[c] / cnts[c]
                out[o + c] = (log2(max(m, FLOOR_LINEAR)) - lmean).coerceIn(-8.0, 8.0)
            }
        }
        o += GRID_X * GRID_Y
        val geo = logSum / count
        out[o] = lmean
        out[o + 1] = geo
        o += 2
        java.util.Arrays.sort(logScratch, 0, count)
        for (p in PERCENTILES) {
            out[o++] = logScratch[((count - 1) * p).toInt().coerceIn(0, count - 1)]
        }
        val ceiling = max(1.0, maxV)
        var clipped = 0
        val clipAt = CLIP_FRACTION_OF_CEILING * ceiling
        for (i in 0 until count) if (values[i] >= clipAt) clipped++
        out[o] = clipped.toDouble() / count
        out[o + 1] = log2(ceiling)
        o += 2
        if (ev100 != null && ev100.isFinite()) {
            out[o] = (ev100 + geo - log2(GREY_AT_CORRECT)) / 8.0
            out[o + 1] = 1.0
        }
        o += 2
        if (focus != null) {
            val fx = focus.first
            val fy = focus.second
            out[o] = 1.0
            out[o + 1] = fx.toDouble()
            out[o + 2] = fy.toDouble()
            var s = 0.0
            var n = 0
            for (i in 0 until count) {
                if (kotlin.math.abs(xs[i] - fx) < FOCUS_RADIUS && kotlin.math.abs(ys[i] - fy) < FOCUS_RADIUS) {
                    s += max(values[i].toDouble(), 0.0)
                    n++
                }
            }
            if (n > 0) out[o + 3] = (log2(max(s / n, FLOOR_LINEAR)) - lmean).coerceIn(-8.0, 8.0)
        }
        o += 4
        out[o++] = log2(SKY_PROTECTION_DEFAULT / skyProtection)
        check(o == N_FEATURES)
        stats?.let {
            it.logMean = lmean
            it.geoMeanLog2 = geo
            it.p999Linear = Math.pow(2.0, out[HIST_BINS + GRID_X * GRID_Y + 2 + PERCENTILES.size - 1])
            it.sceneEv100 = if (ev100 != null && ev100.isFinite()) ev100 + geo - log2(GREY_AT_CORRECT) else Double.NaN
        }
        return out
    }

    private class Layer(val rows: Int, val cols: Int, val w: FloatArray, val b: FloatArray)

    private val layers: List<Layer> by lazy { parse(Base64.getDecoder().decode(SceneExposureWeights.DATA)) }

    private fun parse(bytes: ByteArray): List<Layer> {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { buf.get(it) }
        require(String(magic, Charsets.US_ASCII) == "SAE2") { "scene AE weights: bad magic" }
        val nIn = buf.int
        require(nIn == N_FEATURES) { "scene AE weights expect $nIn features, meter makes $N_FEATURES" }
        val n = buf.int
        var prev = nIn
        return List(n) {
            val rows = buf.int
            val cols = buf.int
            require(cols == prev)
            prev = rows
            val w = FloatArray(rows * cols) { buf.float }
            val b = FloatArray(rows) { buf.float }
            Layer(rows, cols, w, b)
        }.also { require(prev == 1 && !buf.hasRemaining()) }
    }

    /** Index of the frame's geometric-mean log2 in [features]. */
    private val GEO_INDEX = HIST_BINS + GRID_X * GRID_Y + 1
    private const val MIDDLE_GREY_LOG2 = -2.473931188332412

    /** Night depth the weights were trained with (tools/models/scene-ae camera.NIGHT_DEPTH). */
    const val NIGHT_DEPTH = 0.75

    /**
     * Night key offset the oracle adds (camera.night_offset): 0 at scene
     * EV100 >= 8, -NIGHT_DEPTH at <= -2, smoothstep between. Additive, so
     * [AdaptiveExposureTuning.nightLook] can rescale it after prediction.
     */
    fun nightOffset(sceneEv100: Double): Double {
        val t = ((8.0 - sceneEv100) / 10.0).coerceIn(0.0, 1.0)
        return -NIGHT_DEPTH * t * t * (3 - 2 * t)
    }

    /** The net's starting point without the net: frame geometric mean to middle grey. */
    fun baseline(features: DoubleArray): Double {
        val ev = MIDDLE_GREY_LOG2 - features[GEO_INDEX]
        return if (ev.isFinite()) ev.coerceIn(EV_MIN, EV_MAX) else 0.0
    }

    /**
     * Correction EV (clamped to [EV_MIN, EV_MAX]) for one feature vector.
     * The net predicts a residual on "geometric mean to middle grey", so the
     * exposure-follows-level part is exact and the net only adds the
     * scene-dependent offset.
     */
    fun predict(features: DoubleArray): Double {
        val baseline = MIDDLE_GREY_LOG2 - features[GEO_INDEX]
        var x = features
        for ((index, layer) in layers.withIndex()) {
            val y = DoubleArray(layer.rows)
            for (r in 0 until layer.rows) {
                var acc = layer.b[r].toDouble()
                val base = r * layer.cols
                for (c in 0 until layer.cols) acc += layer.w[base + c] * x[c]
                y[r] = if (index < layers.size - 1) acc / (1.0 + exp(-acc)) else acc
            }
            x = y
        }
        val ev = x[0] + baseline
        return if (ev.isFinite()) ev.coerceIn(EV_MIN, EV_MAX) else 0.0
    }
}
