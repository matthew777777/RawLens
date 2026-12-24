// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/** The tone curve we ask the ISP for: log-like, so 8 bits keep both the shadows and the highlights. */
internal object IspCurve {
    private const val K = 100f
    private val L = ln(1f + K)

    fun encode(x: Float): Float = ln(1f + K * x.coerceIn(0f, 1f)) / L
    fun decode(e: Float): Float = (exp(e.coerceIn(0f, 1f) * L) - 1f) / K

    /** (in, out) pairs for TONEMAP_CURVE, denser in the shadows where the curve bends. */
    fun points(max: Int): FloatArray = sampled(max) { encode(it) }

    /** Any curve sampled at the same places; [out] must be monotone. Ends pinned to x = 0 and 1. */
    fun sampled(max: Int, out: (Float) -> Float): FloatArray {
        val n = max.coerceIn(2, 128)
        return FloatArray(2 * n).also { p ->
            var last = 0f
            for (i in 0 until n) {
                val x = if (i == 0) 0f else if (i == n - 1) 1f else decode(i / (n - 1f))
                val y = out(x)
                last = max(last, if (y.isFinite()) y.coerceIn(0f, 1f) else last)
                p[2 * i] = x
                p[2 * i + 1] = last
            }
        }
    }
}

/**
 * ISP picture -> our scene-linear colour, learned from a few thousand points seen by both.
 *
 * We set the ISP's curve, so its output undone by [IspCurve.decode] is linear sRGB up to what the
 * vendor adds. Two small unknowns are left: a 3x3 matrix (vendor matrix and gain vs our calibrated
 * colour) and a smooth correction of the curve, for ISPs that bend it. The real tone LUT runs after
 * that, so every mapper, slider and photo LUT looks as it does in the RAW viewfinder.
 * Edges and moving things do not line up exactly: flat points count most and outliers are dropped.
 */
internal class IspLookFit(private val prior: FloatArray) {
    /** Row-major, ISP linear -> scene. */
    var matrix = prior.copyOf()
        private set
    /** log2 correction of the decoded value at knots over the encoded value. */
    private var correction = FloatArray(KNOTS)
    var fits = 0
        private set
    /** Median error of the last fit in EV; NaN before the first. */
    var errorEv = Float.NaN
        private set

    fun inverse(e: Float): Float = IspCurve.decode(e) * exp2(at(correction, e))

    /** [inverse] as a table over 0..1. */
    fun table(size: Int): FloatArray = FloatArray(size) { inverse(it / (size - 1f)) }

    /**
     * [enc] and [scene]: planar RGB of n points, [weight] >= 0 each. False when too little is usable;
     * the last fit then stays.
     */
    fun update(enc: FloatArray, scene: FloatArray, weight: FloatArray): Boolean {
        val n = weight.size
        require(enc.size == 3 * n && scene.size == 3 * n)
        var usable = 0
        for (w in weight) if (w > MIN_WEIGHT) usable++
        if (usable < MIN_POINTS) return false
        var m = matrix
        var corr = correction
        val lin = FloatArray(3 * n)
        val base = FloatArray(n)
        for (i in 0 until n) {
            // Relative errors: a shadow point counts as much as a bright one.
            val level = max(0f, scene[i]) + max(0f, scene[n + i]) + max(0f, scene[2 * n + i])
            base[i] = weight[i] / ((level + FLOOR) * (level + FLOOR))
        }
        repeat(ROUNDS) { round ->
            for (i in 0 until 3 * n) lin[i] = IspCurve.decode(enc[i]) * exp2(at(corr, enc[i]))
            repeat(2) { pass -> m = solveMatrix(lin, scene, base, n, if (round == 0 && pass == 0 && fits == 0) null else m) ?: return false }
            corr = solveCurve(enc, scene, weight, n, m, corr) ?: corr
        }
        for (i in 0 until 3 * n) lin[i] = IspCurve.decode(enc[i]) * exp2(at(corr, enc[i]))
        m = solveMatrix(lin, scene, base, n, m) ?: return false
        errorEv = medianError(lin, scene, weight, n, m)
        var change = 0f
        var size = 0f
        for (i in 0..8) { change += abs(m[i] - matrix[i]); size += abs(m[i]) }
        // Glide over noise, but follow a new white balance or ISP gain at once.
        val t = if (fits == 0 || change > JUMP * size) 1f else EASE
        matrix = FloatArray(9) { matrix[it] + (m[it] - matrix[it]) * t }
        correction = FloatArray(KNOTS) { correction[it] + (corr[it] - correction[it]) * t }
        fits++
        return true
    }

    /** Weighted least squares, pulled to [prior] (times the fitted brightness) where the scene has no colour to tell. */
    private fun solveMatrix(lin: FloatArray, scene: FloatArray, base: FloatArray, n: Int, robustFrom: FloatArray?): FloatArray? {
        val a = DoubleArray(9)
        val b = DoubleArray(9)
        var pp = 0.0
        var ps = 0.0
        val x = FloatArray(3)
        for (i in 0 until n) {
            if (base[i] <= 0f) continue
            for (c in 0..2) x[c] = lin[c * n + i]
            var w = base[i].toDouble()
            if (robustFrom != null) {
                var e = 0f
                var s = FLOOR
                for (r in 0..2) {
                    val y = scene[r * n + i]
                    e += abs(robustFrom[3 * r] * x[0] + robustFrom[3 * r + 1] * x[1] + robustFrom[3 * r + 2] * x[2] - y)
                    s += max(y, 0f)
                }
                val q = e / s / OUTLIER
                w /= 1.0 + q * q
            }
            for (r in 0..2) {
                for (c in 0..2) {
                    a[3 * r + c] += w * x[r] * x[c]
                    b[3 * r + c] += w * scene[r * n + i] * x[c]
                }
                val p = prior[3 * r] * x[0] + prior[3 * r + 1] * x[1] + prior[3 * r + 2] * x[2]
                pp += w * p * p
                ps += w * p * scene[r * n + i]
            }
        }
        if (pp <= 0.0 || ps <= 0.0) return null
        val gain = ps / pp
        val ridge = RIDGE * (a[0] + a[4] + a[8]) / 3
        if (ridge <= 0.0) return null
        for (d in 0..2) a[4 * d] += ridge
        val out = FloatArray(9)
        for (r in 0..2) {
            val rhs = DoubleArray(3) { b[3 * r + it] + ridge * gain * prior[3 * r + it] }
            val s = solve(a.copyOf(), rhs, 3) ?: return null
            for (c in 0..2) out[3 * r + c] = s[c].toFloat()
        }
        return out.takeIf { o -> o.all { it.isFinite() } }
    }

    /** Smooth log2 correction shared by the channels; its mean is zero, the brightness belongs to the matrix. */
    private fun solveCurve(enc: FloatArray, scene: FloatArray, weight: FloatArray, n: Int, m: FloatArray, from: FloatArray): FloatArray? {
        val inv = invert(m) ?: return null
        val a = DoubleArray(KNOTS * KNOTS)
        val b = DoubleArray(KNOTS)
        var total = 0.0
        var mean = 0.0
        for (i in 0 until n) {
            if (weight[i] <= MIN_WEIGHT) continue
            for (c in 0..2) {
                val e = enc[c * n + i]
                if (e < CURVE_LO || e > CURVE_HI) continue
                val t = inv[3 * c] * scene[i] + inv[3 * c + 1] * scene[n + i] + inv[3 * c + 2] * scene[2 * n + i]
                if (t <= 1e-5f) continue
                val d = ln(t / IspCurve.decode(e)) / LN2
                val q = (d - at(from, e)) / CURVE_OUTLIER
                val w = weight[i].toDouble() / (1.0 + q * q)
                val p = e * (KNOTS - 1)
                val k = min(p.toInt(), KNOTS - 2)
                val f = (p - k).toDouble()
                a[k * KNOTS + k] += w * (1 - f) * (1 - f)
                a[k * KNOTS + k + 1] += w * f * (1 - f)
                a[(k + 1) * KNOTS + k] += w * f * (1 - f)
                a[(k + 1) * KNOTS + k + 1] += w * f * f
                b[k] += w * (1 - f) * d
                b[k + 1] += w * f * d
                total += w
                mean += w * d
            }
        }
        if (total <= 0.0) return null
        mean /= total
        // Remove the brightness before the pull to zero, or that pull would fight the matrix.
        for (r in 0 until KNOTS) {
            var row = 0.0
            for (c in 0 until KNOTS) row += a[r * KNOTS + c]
            b[r] -= mean * row
        }
        val smooth = CURVE_SMOOTH * total
        for (k in 1 until KNOTS - 1) {
            val v = doubleArrayOf(1.0, -2.0, 1.0)
            for (r in 0..2) for (c in 0..2) a[(k - 1 + r) * KNOTS + k - 1 + c] += smooth * v[r] * v[c]
        }
        for (k in 0 until KNOTS) a[k * KNOTS + k] += CURVE_RIDGE * total
        val s = solve(a, b, KNOTS) ?: return null
        return FloatArray(KNOTS) { s[it].toFloat().coerceIn(-3f, 3f) }
    }

    private fun medianError(lin: FloatArray, scene: FloatArray, weight: FloatArray, n: Int, m: FloatArray): Float {
        val errors = ArrayList<Float>(n)
        for (i in 0 until n) {
            if (weight[i] <= MIN_WEIGHT) continue
            var e = 0f
            var s = FLOOR
            for (r in 0..2) {
                val y = scene[r * n + i]
                e += abs(m[3 * r] * lin[i] + m[3 * r + 1] * lin[n + i] + m[3 * r + 2] * lin[2 * n + i] - y)
                s += max(y, 0f)
            }
            errors += ln(1f + e / s) / LN2
        }
        if (errors.isEmpty()) return Float.NaN
        errors.sort()
        return errors[errors.size / 2]
    }

    companion object {
        /** Linear sRGB -> ACEScg (D65 -> D60, Bradford), row-major. */
        val SRGB_TO_ACESCG = floatArrayOf(
            0.6130974f, 0.3395231f, 0.0473795f,
            0.0701937f, 0.9163539f, 0.0134524f,
            0.0206156f, 0.1095698f, 0.8698146f
        )
        val IDENTITY = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

        const val KNOTS = 17
        const val MIN_POINTS = 200
        private const val MIN_WEIGHT = 0.05f
        private const val ROUNDS = 4
        private const val FLOOR = 0.003f
        private const val OUTLIER = 0.15f
        private const val CURVE_OUTLIER = 0.4f
        private const val CURVE_LO = 0.06f
        private const val CURVE_HI = 0.97f
        private const val CURVE_SMOOTH = 0.05
        private const val CURVE_RIDGE = 0.001
        private const val RIDGE = 0.002
        private const val EASE = 0.35f
        private const val JUMP = 0.25f
        private val LN2 = ln(2f)

        private fun exp2(v: Float): Float = exp(v * LN2)

        private fun at(knots: FloatArray, e: Float): Float {
            val p = e.coerceIn(0f, 1f) * (KNOTS - 1)
            val k = min(p.toInt(), KNOTS - 2)
            return knots[k] + (knots[k + 1] - knots[k]) * (p - k)
        }

        /**
         * How far each point can be trusted: 0 where either side clips, low on edges.
         * [quad]: RAW point planes (R, Gr, Gb, B) 0..1, [enc]: ISP planes, both [w] x [h].
         */
        fun weights(quad: FloatArray, enc: FloatArray, w: Int, h: Int): FloatArray {
            val n = w * h
            return FloatArray(n) { i ->
                val rawMax = max(max(quad[i], quad[n + i]), max(quad[2 * n + i], quad[3 * n + i]))
                val ispMax = max(enc[i], max(enc[n + i], enc[2 * n + i]))
                if (rawMax > 0.68f || ispMax > 0.985f || ispMax < 0.02f) 0f
                else {
                    val x = i % w
                    val y = i / w
                    var range = 0f
                    for (c in 0..2) {
                        val o = c * n
                        val v = enc[o + i]
                        if (x > 0) range = max(range, abs(enc[o + i - 1] - v))
                        if (x < w - 1) range = max(range, abs(enc[o + i + 1] - v))
                        if (y > 0) range = max(range, abs(enc[o + i - w] - v))
                        if (y < h - 1) range = max(range, abs(enc[o + i + w] - v))
                    }
                    val q = range / 0.06f
                    1f / (1f + q * q)
                }
            }
        }

        fun invert(m: FloatArray): FloatArray? {
            val c0 = m[4] * m[8] - m[5] * m[7]
            val c1 = m[5] * m[6] - m[3] * m[8]
            val c2 = m[3] * m[7] - m[4] * m[6]
            val det = m[0] * c0 + m[1] * c1 + m[2] * c2
            if (!det.isFinite() || abs(det) < 1e-9f) return null
            return floatArrayOf(
                c0 / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
                c1 / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
                c2 / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det
            )
        }

        /** Gaussian elimination with pivoting; destroys its inputs. */
        private fun solve(a: DoubleArray, b: DoubleArray, n: Int): DoubleArray? {
            for (k in 0 until n) {
                var p = k
                for (r in k + 1 until n) if (abs(a[r * n + k]) > abs(a[p * n + k])) p = r
                if (abs(a[p * n + k]) < 1e-14) return null
                if (p != k) {
                    for (c in 0 until n) { val t = a[k * n + c]; a[k * n + c] = a[p * n + c]; a[p * n + c] = t }
                    val t = b[k]; b[k] = b[p]; b[p] = t
                }
                for (r in k + 1 until n) {
                    val f = a[r * n + k] / a[k * n + k]
                    if (f == 0.0) continue
                    for (c in k until n) a[r * n + c] -= f * a[k * n + c]
                    b[r] -= f * b[k]
                }
            }
            for (k in n - 1 downTo 0) {
                var s = b[k]
                for (c in k + 1 until n) s -= a[k * n + c] * b[c]
                b[k] = s / a[k * n + k]
            }
            return b
        }
    }
}
