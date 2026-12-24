// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Night Sight motion metering (Liba et al. 2019, Sec. 2.2-2.4): exposure time
 * t = B / v_min (Eq. 6) from the motion in the viewfinder before the press.
 *
 * Paper parity:
 *  - flow between successive viewfinder (preview RAW) frames, ~15 Hz here
 *    ([INTERVAL_NANOS]), history of the last N = 10 pairs (Table 2);
 *  - output on a 16 x 12 grid of bins; noise mask ||g|| >= K sigma with
 *    K = 2.5 (Eq. 3), sigma estimated from the frame pair itself;
 *  - one speed per pair = centre-weighted average of the bin speeds, face
 *    bins weighted higher (here: faces and the rest of the frame weigh half
 *    each);
 *  - future motion: a three-cluster 1-D Gaussian mixture fitted by EM to the
 *    history, v_min from 1 - (1 - F(v))^K >= P_conf (Eq. 4-5), K = the merge's
 *    reference candidates ([BurstSharpness.REFERENCE_CANDIDATES]).
 *
 * Upgrades over the paper (it keeps what is better):
 *  - per-bin block matching with sub-cell refinement instead of Bounded Flow:
 *    no small-motion linearisation, so it still measures several pixels of
 *    motion per frame; each bin's Cramer-Rao noise (sqrt(2 sigma^2 / sum g^2))
 *    times K is subtracted, so noise alone reads as zero motion;
 *  - the gyro (mean rate since the last pair, bias band zeroed, halved with
 *    OIS) covers hand tremor faster than the frame rate: v = max(flow, gyro).
 * Speeds are angular (rad/s) so one blur budget B serves every lens
 * ([RawEttrMeter.BASE_BLUR_ALLOWANCE_RADIANS], 24 mm basis; the paper does not
 * publish B or P_conf).
 */
internal class NightMotionMeter {
    class Grid(val w: Int, val h: Int, val cellPx: Double, val v: FloatArray, val timestampNanos: Long)

    /** Normalised face rectangle (0..1 of the frame). */
    data class Face(val left: Double, val top: Double, val right: Double, val bottom: Double)

    class Flow(val bins: Int, val weightedCells: Double, val sigma: Double, val spread: Double = 0.0, val crb: Double = 0.0, val cameraCells: Double = 0.0)

    /** Last grid: touched only by [measure] (the metering thread, one sample at a time). */
    @Volatile private var last: Grid? = null
    private val speeds = ArrayDeque<Double>()
    private val times = ArrayDeque<Long>()

    @Volatile var lastFlowRad = 0.0
        private set
    @Volatile var lastGyroRad = 0.0
        private set

    /** Metering thread: [grid] opens a new pair (PROGRAM measures pairs with pauses between them). */
    fun open(grid: Grid?) { last = grid }

    /**
     * Metering thread: flow of [grid] against the previous grid (rad/s), NaN when
     * there is no pair (first frame, packed RAW, stalled preview).
     */
    fun measure(grid: Grid?, focalPx: Double, faces: List<Face> = emptyList()): Double {
        val prev = last
        last = grid
        if (grid == null || prev == null || focalPx <= 0) return Double.NaN
        val dt = grid.timestampNanos - prev.timestampNanos
        if (dt !in 1..MAX_PAIR_NANOS || grid.w != prev.w || grid.h != prev.h) return Double.NaN
        return flow(prev, grid, faces)?.let { it.weightedCells * grid.cellPx / (dt / 1e9) / focalPx } ?: Double.NaN
    }

    /**
     * Camera thread: one viewfinder measurement. [flowRad] from [measure] (NaN:
     * gyro only); [gyroRadPerSec] is the mean gyro rate since the previous one.
     */
    fun record(nowNanos: Long, flowRad: Double, gyroRadPerSec: Float, ois: Boolean) {
        val gyro = if (!gyroRadPerSec.isFinite() || gyroRadPerSec <= RawEttrMeter.MOTION_DEADBAND_RPS) 0.0
            else gyroRadPerSec / (if (ois) RawEttrMeter.OIS_BLUR_RELAXATION.toDouble() else 1.0)
        lastGyroRad = gyro
        lastFlowRad = if (flowRad.isNaN()) 0.0 else flowRad
        // A pair without flow (first frame, packed RAW) still carries the gyro.
        speeds.addLast(if (flowRad.isNaN()) gyro else max(flowRad, gyro))
        times.addLast(nowNanos)
        while (speeds.size > HISTORY_PAIRS) { speeds.removeFirst(); times.removeFirst() }
    }

    /** [measure] + [record] in one call (tests, single-threaded use). */
    fun onFrame(nowNanos: Long, grid: Grid?, gyroRadPerSec: Float, ois: Boolean, focalPx: Double,
                faces: List<Face> = emptyList()) =
        record(nowNanos, measure(grid, focalPx, faces), gyroRadPerSec, ois)

    /** Predicted v_min (rad/s) for a press at [nowNanos], or null without recent history. */
    fun predictedRadPerSec(nowNanos: Long): Double? {
        val recent = speeds.filterIndexed { i, _ -> nowNanos - times[i] in 0..STALE_NANOS }
        if (recent.isEmpty()) return null
        return futureMinSpeed(recent)
    }

    /** Motion cap t = B / v (nanos); Long.MAX_VALUE when nothing moves, null without history. */
    fun capNanos(nowNanos: Long, focalScale: Double): Long? {
        val v = predictedRadPerSec(nowNanos) ?: return null
        val budget = RawEttrMeter.BASE_BLUR_ALLOWANCE_RADIANS * focalScale.coerceIn(0.25, 2.0)
        if (v <= 0.0) return Long.MAX_VALUE
        return (budget / v * 1e9).toLong().coerceAtLeast(1L)
    }

    fun reset() {
        last = null
        speeds.clear()
        times.clear()
        lastFlowRad = 0.0
        lastGyroRad = 0.0
    }

    companion object {
        /** Grid cells along the long side (the short side follows the aspect). */
        const val GRID = 128
        const val BINS_X = 16
        const val BINS_Y = 12
        /** Search radius in cells between successive ~15 Hz frames (~2000 px/s on 4000 px). */
        const val SEARCH = 4
        /** Green quads sampled per cell side. */
        const val SITES = 4
        /** Eq. 3 noise-mask multiplier ("We use K=2.5"). */
        const val NOISE_K = 2.5
        /** Eq. 5 P_conf; the paper does not publish its value. */
        const val CONFIDENCE = 0.9
        /** N pairs of history (paper Table 2: N = 10). */
        const val HISTORY_PAIRS = 10
        /** Viewfinder flow cadence (the metering thread samples a frame this often in NIGHT). */
        const val INTERVAL_NANOS = 66_000_000L
        /** PROGRAM: pause between two pairs; the history then spans about the last 3 s. */
        const val PROGRAM_PAUSE_NANOS = 200_000_000L
        /** Pairs further apart than this (stalled preview) are not compared. */
        const val MAX_PAIR_NANOS = 1_000_000_000L
        /** History older than this at the press is ignored (preview stopped). */
        const val STALE_NANOS = 2_000_000_000L
        /** Centre weighting: Gaussian of this sigma in frame units (the centre-weighted zone half size). */
        const val CENTRE_SIGMA = 0.35
        const val GMM_COMPONENTS = 3
        /**
         * Noise of the SAD + parabola estimator over its Cramer-Rao bound: measured
         * 1.5-3 on static noisy texture pairs (NightMotionMeterTest), the middle used.
         */
        const val SAD_EFFICIENCY = 2.0
        /** Fewest unmasked bins whose median outvotes one false match. */
        const val MIN_BINS = 3

        fun referenceQuantile(k: Int = BurstSharpness.REFERENCE_CANDIDATES): Double =
            1.0 - (1.0 - CONFIDENCE).pow(1.0 / k.coerceAtLeast(1))

        fun quantile(values: List<Double>, q: Double): Double {
            val s = values.sorted()
            val pos = q.coerceIn(0.0, 1.0) * (s.size - 1)
            val lo = pos.toInt()
            val hi = min(lo + 1, s.size - 1)
            return s[lo] + (s[hi] - s[lo]) * (pos - lo)
        }

        /** 1-D Gaussian mixture (weights, means, sigmas). */
        class Mixture(val w: DoubleArray, val mu: DoubleArray, val sd: DoubleArray) {
            fun cdf(v: Double): Double {
                var s = 0.0
                for (k in w.indices) s += w[k] * phi((v - mu[k]) / sd[k])
                return s
            }
        }

        private fun phi(z: Double): Double {
            // Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7
            val x = abs(z) / sqrt(2.0)
            val t = 1.0 / (1.0 + 0.3275911 * x)
            val erf = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x)
            return 0.5 * (1 + if (z >= 0) erf else -erf)
        }

        /**
         * Paper's future-motion model: three Gaussians fitted by EM (initialised
         * at the 1/6, 1/2, 5/6 quantiles). Each sigma is floored at the spread a
         * single cluster of the data would have over [values].size points, so
         * repeated identical speeds cannot collapse a cluster to zero width.
         */
        fun fitMixture(values: List<Double>, iterations: Int = 50): Mixture {
            val n = values.size
            val k = GMM_COMPONENTS
            val mean = values.average()
            val spread = sqrt(values.sumOf { (it - mean) * (it - mean) } / n)
            val floor = max(spread / n, max(abs(mean), 1e-6) * 1e-3)
            val w = DoubleArray(k) { 1.0 / k }
            val mu = DoubleArray(k) { quantile(values, (2.0 * it + 1) / (2.0 * k)) }
            val sd = DoubleArray(k) { max(spread / k, floor) }
            val r = Array(n) { DoubleArray(k) }
            repeat(iterations) {
                for (i in 0 until n) {
                    var s = 0.0
                    for (j in 0 until k) {
                        val z = (values[i] - mu[j]) / sd[j]
                        r[i][j] = w[j] * exp(-0.5 * z * z) / (sd[j] * sqrt(2 * PI))
                        s += r[i][j]
                    }
                    for (j in 0 until k) r[i][j] = if (s > 0) r[i][j] / s else 1.0 / k
                }
                for (j in 0 until k) {
                    val nj = (0 until n).sumOf { r[it][j] }
                    if (nj < 1e-9) { w[j] = 0.0; continue }
                    w[j] = nj / n
                    mu[j] = (0 until n).sumOf { r[it][j] * values[it] } / nj
                    sd[j] = max(sqrt((0 until n).sumOf { r[it][j] * (values[it] - mu[j]).pow(2) } / nj), floor)
                }
            }
            return Mixture(w, mu, sd)
        }

        /** v_min with 1 - (1 - F(v))^K >= P_conf under the fitted mixture (bisection). */
        fun futureMinSpeed(values: List<Double>): Double {
            if (values.all { it <= 0.0 }) return 0.0
            val q = referenceQuantile()
            val m = fitMixture(values)
            var lo = 0.0
            var hi = values.max() * 2 + 1e-9
            if (m.cdf(lo) >= q) return 0.0
            repeat(60) {
                val mid = 0.5 * (lo + hi)
                if (m.cdf(mid) >= q) hi = mid else lo = mid
            }
            return hi
        }

        /**
         * Green grid of a RAW16 plane (Camera2 CFA code), square-rooted so the
         * shot noise is about even across levels. Null for other layouts.
         */
        fun grid(buffer: ByteBuffer, rowStride: Int, pixelStride: Int, width: Int, height: Int,
                 cfa: Int, black: Float, timestampNanos: Long): Grid? {
            if (pixelStride != 2 || cfa !in 0..3 || width < GRID * 2 || height < GRID) return null
            val cellPx = max(width, height).toDouble() / GRID
            val gw = (width / cellPx).toInt()
            val gh = (height / cellPx).toInt()
            if (gw < BINS_X + 2 * SEARCH || gh < BINS_Y + 2 * SEARCH) return null
            // Green sites: RGGB/BGGR at (1,0)+(0,1) of each quad, GRBG/GBRG at (0,0)+(1,1).
            val diag = cfa == 1 || cfa == 2
            val quadsPerCell = (cellPx / 2).toInt().coerceAtLeast(1)
            val step = max(1, quadsPerCell / SITES)
            val limit = buffer.limit()
            val out = FloatArray(gw * gh)
            for (cy in 0 until gh) for (cx in 0 until gw) {
                val y0 = ((cy * cellPx).toInt()) and 1.inv()
                val x0 = ((cx * cellPx).toInt()) and 1.inv()
                var sum = 0.0
                var n = 0
                var qy = 0
                while (qy < quadsPerCell) {
                    var qx = 0
                    while (qx < quadsPerCell) {
                        val y = y0 + qy * 2
                        val x = x0 + qx * 2
                        if (y + 1 < height && x + 1 < width) {
                            val a = if (diag) y * rowStride + x * 2 else y * rowStride + (x + 1) * 2
                            val b = if (diag) (y + 1) * rowStride + (x + 1) * 2 else (y + 1) * rowStride + x * 2
                            if (a + 1 < limit && b + 1 < limit) {
                                sum += (buffer.getShort(a).toInt() and 0xffff) + (buffer.getShort(b).toInt() and 0xffff) - 2 * black
                                n += 2
                            }
                        }
                        qx += step
                    }
                    qy += step
                }
                out[cy * gw + cx] = if (n > 0) sqrt(max(0.0, sum / n)).toFloat() else 0f
            }
            return Grid(gw, gh, cellPx, out, timestampNanos)
        }

        /**
         * Flow of [b] against [a] on the 16 x 12 bins inside a [SEARCH]-cell
         * margin (every candidate shift stays in the frame). Per bin: zero-mean
         * SAD block match with parabolic sub-cell refinement, masked unless its
         * mean gradient clears K sigma (Eq. 3).
         *
         * The bin speeds are combined so that noise cancels instead of adding up
         * (rectified noise is what a dark, high-ISO viewfinder otherwise reads as
         * motion):
         *  - camera motion = the median vector of all bins; its noise falls as
         *    1 / sqrt(bins), and K times that is subtracted from its length;
         *  - subject motion = each bin's departure from that vector, less K times
         *    the noise of one bin: the robust spread (MAD) of all departures, i.e.
         *    the estimator's measured noise on this very pair, floored at
         *    [SAD_EFFICIENCY] x its Cramer-Rao bound;
         *  - a bin's subject part counts only as far as a neighbouring bin
         *    confirms it (subjects span bins; a lone false match does not);
         *  - speed = camera motion + the centre- and face-weighted mean of the
         *    subject parts (the paper's weighted average of bin motion).
         * Fewer than [MIN_BINS] unmasked bins: null (the gyro alone decides).
         */
        fun flow(a: Grid, b: Grid, faces: List<Face> = emptyList()): Flow? {
            val tile = min((a.w - 2 * SEARCH) / BINS_X, (a.h - 2 * SEARCH) / BINS_Y)
            if (tile < 2) return null
            val ox = (a.w - tile * BINS_X) / 2
            val oy = (a.h - tile * BINS_Y) / 2
            // Pixel noise of one grid frame: the temporal difference of two frames
            // is noise x sqrt(2) where nothing moves; the median is robust to the rest.
            val diffs = FloatArray(a.v.size) { abs(b.v[it] - a.v[it]) }
            diffs.sort()
            val sigma = 1.4826 * diffs[diffs.size / 2] / sqrt(2.0)
            val side = 2 * SEARCH + 1
            val sad = DoubleArray(side * side)
            val cells = tile * tile
            val tileB = FloatArray(cells)
            val maxBins = BINS_X * BINS_Y
            val vxs = DoubleArray(maxBins); val vys = DoubleArray(maxBins)
            val crbs = DoubleArray(maxBins); val weights = DoubleArray(maxBins)
            val faceBin = BooleanArray(maxBins)
            val binIndex = IntArray(maxBins)
            var bins = 0
            for (j in 0 until BINS_Y) for (i in 0 until BINS_X) {
                val x0 = ox + i * tile
                val y0 = oy + j * tile
                var meanA = 0.0
                var g2 = 0.0
                var gSum = 0.0
                for (y in 0 until tile) for (x in 0 until tile) {
                    val p = (y0 + y) * a.w + x0 + x
                    meanA += a.v[p]
                    val gx = 0.5 * ((a.v[p + 1] + b.v[p + 1]) - (a.v[p - 1] + b.v[p - 1])) / 2
                    val gy = 0.5 * ((a.v[p + a.w] + b.v[p + a.w]) - (a.v[p - a.w] + b.v[p - a.w])) / 2
                    g2 += gx * gx + gy * gy
                    gSum += sqrt(gx * gx + gy * gy)
                }
                meanA /= cells
                if (gSum / cells < NOISE_K * sigma || g2 <= 0.0) continue
                // Zero-mean tile of a once; each candidate only sums b.
                for (y in 0 until tile) for (x in 0 until tile) tileB[y * tile + x] = (a.v[(y0 + y) * a.w + x0 + x] - meanA).toFloat()
                var best = Double.MAX_VALUE
                var bi = -1
                for (dy in -SEARCH..SEARCH) for (dx in -SEARCH..SEARCH) {
                    var meanB = 0f
                    for (y in 0 until tile) {
                        val row = (y0 + dy + y) * b.w + x0 + dx
                        for (x in 0 until tile) meanB += b.v[row + x]
                    }
                    meanB /= cells
                    var s = 0f
                    for (y in 0 until tile) {
                        val row = (y0 + dy + y) * b.w + x0 + dx
                        for (x in 0 until tile) s += abs(tileB[y * tile + x] - (b.v[row + x] - meanB))
                    }
                    val k = (dy + SEARCH) * side + dx + SEARCH
                    sad[k] = s.toDouble()
                    if (s < best) { best = s.toDouble(); bi = k }
                }
                val by = bi / side - SEARCH
                val bx = bi % side - SEARCH
                fun at(dx: Int, dy: Int): Double {
                    val x = bx + dx; val y = by + dy
                    if (abs(x) > SEARCH || abs(y) > SEARCH) return Double.NaN
                    return sad[(y + SEARCH) * side + x + SEARCH]
                }
                fun sub(m: Double, c: Double, p: Double): Double {
                    if (m.isNaN() || p.isNaN()) return 0.0
                    val d = m - 2 * c + p
                    return if (d > 0) (0.5 * (m - p) / d).coerceIn(-0.5, 0.5) else 0.0
                }
                vxs[bins] = bx + sub(at(-1, 0), best, at(1, 0))
                vys[bins] = by + sub(at(0, -1), best, at(0, 1))
                crbs[bins] = sqrt(2 * sigma * sigma / g2)
                val cxn = (x0 + tile / 2.0) / a.w - 0.5
                val cyn = (y0 + tile / 2.0) / a.h - 0.5
                weights[bins] = exp(-(cxn * cxn + cyn * cyn) / (2 * CENTRE_SIGMA * CENTRE_SIGMA))
                val l = x0.toDouble() / a.w; val t = y0.toDouble() / a.h
                val r = (x0 + tile).toDouble() / a.w; val bt = (y0 + tile).toDouble() / a.h
                faceBin[bins] = faces.any { f -> f.left < r && f.right > l && f.top < bt && f.bottom > t }
                binIndex[bins] = j * BINS_X + i
                bins++
            }
            // A median needs three bins to outvote one false match; fewer: gyro only.
            if (bins < MIN_BINS) return null
            // Camera motion: the median vector (robust to a moving subject).
            val gx = median(vxs, bins)
            val gy = median(vys, bins)
            // Noise of one bin's vector from this pair: MAD of the departures, pooled over x and y.
            val dev = DoubleArray(2 * bins) { if (it < bins) abs(vxs[it] - gx) else abs(vys[it - bins] - gy) }
            val spread = 1.4826 * median(dev, dev.size)
            // One bin's noise: the pair's spread, but never below the matcher's own
            // floor (a spread from one or two bins is meaningless).
            val binNoise = DoubleArray(bins) { max(spread, SAD_EFFICIENCY * crbs[it]) }
            // Median of n Gaussian samples: sigma * sqrt(pi / 2) / sqrt(n).
            val globalNoise = median(binNoise, bins) * sqrt(PI / 2) / sqrt(bins.toDouble())
            val camera = max(0.0, hypot(gx, gy) - NOISE_K * globalNoise)
            var faceW = 0.0; var restW = 0.0
            for (i in 0 until bins) if (faceBin[i]) faceW += weights[i] else restW += weights[i]
            // Faces and the rest of the frame count half each (when both are present).
            val faceScale = if (faceW > 0 && restW > 0) restW / faceW else 1.0
            // Subject excess per bin; a moving subject covers more than one bin, so a
            // bin counts only as far as a 4-neighbour confirms it (a lone false match does not).
            val excess = DoubleArray(maxBins) { -1.0 }
            for (i in 0 until bins) excess[binIndex[i]] = max(0.0, hypot(vxs[i] - gx, vys[i] - gy) - NOISE_K * binNoise[i])
            var num = 0.0; var den = 0.0
            for (i in 0 until bins) {
                val idx = binIndex[i]
                val bx = idx % BINS_X; val by = idx / BINS_X
                var support = 0.0
                if (bx > 0) support = max(support, excess[idx - 1])
                if (bx < BINS_X - 1) support = max(support, excess[idx + 1])
                if (by > 0) support = max(support, excess[idx - BINS_X])
                if (by < BINS_Y - 1) support = max(support, excess[idx + BINS_X])
                val subject = min(excess[idx], support)
                val w = weights[i] * (if (faceBin[i]) faceScale else 1.0)
                num += w * subject; den += w
            }
            return Flow(bins, camera + num / den, sigma, spread, median(crbs, bins), camera)
        }

        private fun median(v: DoubleArray, n: Int): Double {
            val s = v.copyOf(n).also { it.sort() }
            return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
        }
    }
}
