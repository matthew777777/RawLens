// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Picture-measured image motion the gyro cannot explain: walking bob (camera
 * translation, which no gyro sees) and hidden OIS lens travel. Ported from
 * VidUltra's VisionOis (Pixelgamer4k/VidUltra, GPL-3.0), adapted to our
 * post-record planner.
 *
 * Per frame, three horizontal strips of a small luma image are
 * phase-correlated against the last good frame ([Meter], during the
 * calibration decode). Each strip was exposed at its own time (rolling
 * shutter), so the calibrated gyro track predicts how far pure rotation moved
 * each strip; measured minus predicted is the extra shift ([shake]). The
 * strips are combined centre-weighted and robust to one strip on another
 * depth. The shifts accumulate into a path P(t); the shake is P minus its
 * centred Gaussian smoothing (zero phase: the whole take is known), so slow
 * deliberate moves stay and fast bob goes.
 *
 * [StabPlanner.OrientationTrack] adds the shake as an extra camera rotation,
 * so the path solver removes it within the crop like any other shake.
 *
 * Zoom pulse (2026-12-20): walking moves the camera forward and back with
 * every step (~2 Hz), which no rotation can cancel; once the rotation shake
 * is gone that scale pulse reads as "focus breathing". Two side windows on
 * the middle row give the horizontal divergence, the top/bottom strips the
 * vertical one; their mean is the per-frame scale change, high-passed like
 * the shift ([Shake.oz]). The planner cancels it with a per-frame virtual
 * focal length. Offline on a walking take: step-band scale pulse -66 %.
 */
internal object StabVision {
    /** FFT window per strip (luma px). */
    const val FW = 512
    const val FH = 64
    /** Luma width the strips are cut from (encode width / step). */
    const val TARGET_W = 640
    /** Phase-correlation peak below this = no usable texture / heavy blur (VidUltra). */
    const val MIN_PEAK = 0.03
    /** Strips farther than this from the median residual are left out (luma px; parallax). */
    const val MAX_SPREAD_LUMA = 4.0
    /** Gaussian sigma of the path smoothing: motion slower than ~1/(2πσ) is kept. */
    const val SMOOTH_SIGMA_S = 0.2
    /** Plausible extra travel (OIS-range rotation equivalent). */
    const val MAX_SHIFT_RAD = 2.0 * PI / 180.0
    /** A reference older than this is dropped (scene change): that step's motion is lost. */
    const val MAX_REF_AGE_NS = 500_000_000L
    private val STRIP_WEIGHT = doubleArrayOf(0.25, 0.5, 0.25)
    /** Side window width (luma px) for horizontal scale. */
    const val SW = 256
    /** Side window centre offset from the image centre (luma px). */
    const val SIDE_OFF = 176
    /** Largest zoom correction (log scale, ±). */
    const val MAX_ZOOM = 0.02
    /** Per-pair scale change above this is a bad measurement (log scale). */
    const val MAX_PAIR_SCALE = 0.03

    /** One accepted frame pair: per-strip measured content shift of [frame] vs [ref] (encode px). */
    class StripPair(
        val frame: Int, val ref: Int, val dx: DoubleArray, val dy: DoubleArray,
        /** Left/right side-window content dx (encode px), or null without side windows. */
        val sideDx: DoubleArray? = null,
        /** Left/right side-window content dy (encode px): their difference is image roll. */
        val sideDy: DoubleArray? = null,
    )

    /** Measurements of a take. [stripRowsEnc] = strip centre rows in encode px. */
    class Strips(
        val stripRowsEnc: DoubleArray, val pairs: List<StripPair>, val rejected: Int, val lumaW: Int, val lumaH: Int,
        /** Left/right side-window centre columns (encode px), or null. */
        val sideColsEnc: DoubleArray? = null,
    )

    /** Shake displacement samples (encode px) at frame-centre times, plus the focal lengths it converts with. */
    class Shake(
        val t: LongArray, val ox: DoubleArray, val oy: DoubleArray, val fx: Double, val fy: Double,
        /** Zoom pulse, log scale (+ = content larger than its smooth path), or null. */
        val oz: DoubleArray? = null,
    ) {
        /** Zoom pulse at [time] (log scale), 0 without one. */
        fun zoomAt(time: Long): Double {
            val z = oz ?: return 0.0
            if (t.isEmpty()) return 0.0
            if (time <= t[0]) return z[0]
            val last = t.size - 1
            if (time >= t[last]) return z[last]
            var lo = 0
            var hi = last
            while (hi - lo > 1) {
                val mid = (lo + hi) ushr 1
                if (t[mid] <= time) lo = mid else hi = mid
            }
            val f = (time - t[lo]).toDouble() / max(1L, t[hi] - t[lo])
            return z[lo] + (z[hi] - z[lo]) * f
        }

        fun zoomRms(): Double {
            val z = oz ?: return 0.0
            if (z.isEmpty()) return 0.0
            var s = 0.0
            for (v in z) s += v * v
            return sqrt(s / z.size)
        }

        fun at(time: Long, out: DoubleArray) {
            out[0] = 0.0; out[1] = 0.0
            if (t.isEmpty()) return
            if (time <= t[0]) { out[0] = ox[0]; out[1] = oy[0]; return }
            val last = t.size - 1
            if (time >= t[last]) { out[0] = ox[last]; out[1] = oy[last]; return }
            var lo = 0
            var hi = last
            while (hi - lo > 1) {
                val mid = (lo + hi) ushr 1
                if (t[mid] <= time) lo = mid else hi = mid
            }
            val f = (time - t[lo]).toDouble() / max(1L, t[hi] - t[lo])
            out[0] = ox[lo] + (ox[hi] - ox[lo]) * f
            out[1] = oy[lo] + (oy[hi] - oy[lo]) * f
        }

        /**
         * Extra camera body rotation for a content shift (small angle), in the
         * planner's convention: content dx = −fx·rot_y, dy = +fy·rot_x
         * (the [StabCalib] model).
         */
        fun rotationAt(time: Long, tmp: DoubleArray): DoubleArray {
            at(time, tmp)
            return doubleArrayOf(tmp[1] / fy, -tmp[0] / fx, 0.0)
        }

        fun rms(): Double {
            if (t.isEmpty()) return 0.0
            var s = 0.0
            for (i in t.indices) s += ox[i] * ox[i] + oy[i] * oy[i]
            return sqrt(s / t.size)
        }
    }

    /** Strip phase correlation over consecutive decoded frames (one thread). */
    class Meter(val lumaW: Int, val lumaH: Int, private val encPerLuma: Double, private val frameTimeNs: (Int) -> Long) {
        val x0 = (lumaW - FW) / 2
        val stripTop = intArrayOf(lumaH / 6 - FH / 2, lumaH / 2 - FH / 2, 5 * lumaH / 6 - FH / 2)
        private val window = DoubleArray(FW * FH).also { win ->
            for (y in 0 until FH) {
                val wy = 0.5 - 0.5 * cos(2 * PI * y / (FH - 1))
                for (x in 0 until FW) win[y * FW + x] = wy * (0.5 - 0.5 * cos(2 * PI * x / (FW - 1)))
            }
        }
        /** Side windows (left, right) on the middle strip's rows, when the luma is wide enough. */
        val hasSides = lumaW >= 2 * SIDE_OFF + SW
        val sideX0 = intArrayOf(lumaW / 2 - SIDE_OFF - SW / 2, lumaW / 2 + SIDE_OFF - SW / 2)
        private val sideWindow = DoubleArray(SW * FH).also { win ->
            for (y in 0 until FH) {
                val wy = 0.5 - 0.5 * cos(2 * PI * y / (FH - 1))
                for (x in 0 until SW) win[y * SW + x] = wy * (0.5 - 0.5 * cos(2 * PI * x / (SW - 1)))
            }
        }
        private var prevSide: Array<Array<DoubleArray>>? = null
        private var prevSpec: Array<Array<DoubleArray>>? = null
        private var prevIdx = -1
        val pairs = ArrayList<StripPair>()
        var rejected = 0
            private set

        init {
            require(lumaW >= FW && lumaH >= 3 * FH) { "luma ${lumaW}x$lumaH too small for strips" }
        }

        /** Strip centre rows in encode px. */
        fun stripRowsEnc(): DoubleArray = DoubleArray(3) { (stripTop[it] + FH / 2.0) * encPerLuma }

        fun sideColsEnc(): DoubleArray? =
            if (!hasSides) null else DoubleArray(2) { (sideX0[it] + SW / 2.0) * encPerLuma }

        /**
         * [strips] = three FW×FH luma strips (row-major, top to bottom), frame
         * [idx] in decode order; [sides] = left/right SW×FH windows on the
         * middle strip's rows (null = no scale measurement).
         */
        fun offer(idx: Int, strips: Array<FloatArray>, sides: Array<FloatArray>? = null) {
            val sideSpec = if (!hasSides || sides == null) null else Array(2) { s ->
                val re = DoubleArray(SW * FH)
                val im = DoubleArray(SW * FH)
                val src = sides[s]
                for (i in re.indices) re[i] = src[i] * sideWindow[i]
                fft2(re, im, SW, FH, false)
                arrayOf(re, im)
            }
            val spec = Array(3) { s ->
                val re = DoubleArray(FW * FH)
                val im = DoubleArray(FW * FH)
                val src = strips[s]
                for (i in re.indices) re[i] = src[i] * window[i]
                fft2(re, im, FW, FH, false)
                arrayOf(re, im)
            }
            val p = prevSpec
            if (p != null && idx > prevIdx && frameTimeNs(idx) - frameTimeNs(prevIdx) <= MAX_REF_AGE_NS) {
                val dx = DoubleArray(3)
                val dy = DoubleArray(3)
                var ok = true
                for (s in 0 until 3) {
                    val d = phaseCorrelate(p[s], spec[s])
                    if (d[2] < MIN_PEAK) ok = false
                    dx[s] = d[0] * encPerLuma
                    dy[s] = d[1] * encPerLuma
                }
                if (!ok) { rejected++; return } // keep the last good frame as the reference
                val ps = prevSide
                var sideDx: DoubleArray? = null
                var sideDy: DoubleArray? = null
                if (ps != null && sideSpec != null) {
                    val l = phaseCorrelate(ps[0], sideSpec[0], SW, FH)
                    val r = phaseCorrelate(ps[1], sideSpec[1], SW, FH)
                    if (l[2] >= MIN_PEAK && r[2] >= MIN_PEAK) {
                        sideDx = doubleArrayOf(l[0] * encPerLuma, r[0] * encPerLuma)
                        sideDy = doubleArrayOf(l[1] * encPerLuma, r[1] * encPerLuma)
                    }
                }
                pairs.add(StripPair(idx, prevIdx, dx, dy, sideDx, sideDy))
            }
            prevSpec = spec
            prevSide = sideSpec
            prevIdx = idx
        }

        fun result(): Strips = Strips(stripRowsEnc(), pairs.toList(), rejected, lumaW, lumaH, sideColsEnc())
    }

    /**
     * Shake path from [strips] against the gyro track [cal] builds (the
     * calibrated one, without vision). Null when the take has too little to
     * measure.
     */
    fun shake(take: StabSidecar.Take, cal: StabPlanner.Calibration, strips: Strips, sigmaS: Double = SMOOTH_SIGMA_S,
              zoom: Boolean = true): Shake? {
        val h = take.header
        val n = take.frameTimestampsNs.size
        if (strips.pairs.size < MIN_PAIRS) return null
        val lens = StabPlanner.lensFor(take) ?: return null
        val fx = lens.fx * h.encodeW / h.cropW
        val fy = lens.fy * h.encodeH / h.cropH
        val track = StabPlanner.OrientationTrack.build(take.gyro, cal.copy(vision = null)) ?: return null
        val ex = take.extras
        fun rowTime(frame: Int, rowEnc: Double): Long {
            val e = ex?.exposureNs?.getOrNull(frame)?.takeIf { it > 0 } ?: 0L
            val s = if (cal.readoutNs > 0) cal.readoutNs
                else ex?.rollingShutterSkewNs?.getOrNull(frame)?.takeIf { it > 0 } ?: 0L
            return take.frameTimestampsNs[frame] + e / 2 + (s * (rowEnc / h.encodeH)).toLong()
        }
        val tol = MAX_SPREAD_LUMA * h.encodeW / strips.lumaW
        val rows = strips.stripRowsEnc
        val ts = ArrayList<Long>()
        val px = ArrayList<Double>()
        val py = ArrayList<Double>()
        var ox = 0.0
        var oy = 0.0
        val pz = ArrayList<Double>()
        var oz = 0.0
        var zoomPairs = 0
        val cols = strips.sideColsEnc
        val rx = DoubleArray(3)
        val ry = DoubleArray(3)
        for (pair in strips.pairs) {
            if (pair.frame !in 0 until n || pair.ref !in 0 until n) continue
            if (ts.isEmpty()) {
                ts.add(rowTime(pair.ref, 0.5 * h.encodeH)); px.add(0.0); py.add(0.0); pz.add(0.0)
            }
            for (s in 0 until 3) {
                val q0 = track.at(rowTime(pair.ref, rows[s]))
                val q1 = track.at(rowTime(pair.frame, rows[s]))
                val rv = StabPlanner.Quat.log(StabPlanner.Quat.mul(StabPlanner.Quat.conj(q0), q1))
                rx[s] = pair.dx[s] - (-fx * rv[1])
                ry[s] = pair.dy[s] - (fy * rv[0])
            }
            val mx = median3(rx)
            val my = median3(ry)
            var wx = 0.0
            var wy = 0.0
            var ws = 0.0
            for (s in 0 until 3) {
                if (abs(rx[s] - mx) > tol || abs(ry[s] - my) > tol) continue
                wx += STRIP_WEIGHT[s] * rx[s]
                wy += STRIP_WEIGHT[s] * ry[s]
                ws += STRIP_WEIGHT[s]
            }
            ox += if (ws > 0) wx / ws else mx
            oy += if (ws > 0) wy / ws else my
            // Scale change: content at offset d from the centre moves (s−1)·d.
            // Vertical from the outer strips' rotation residuals; horizontal
            // from the side windows (rotation moves both alike).
            val dv = (ry[2] - ry[0]) / (rows[2] - rows[0])
            val sd = pair.sideDx
            val ds = if (sd != null && cols != null) 0.5 * (dv + (sd[1] - sd[0]) / (cols[1] - cols[0])) else dv
            if (abs(ds) <= MAX_PAIR_SCALE) { oz += ds; zoomPairs++ }
            val t = rowTime(pair.frame, 0.5 * h.encodeH)
            if (t <= ts.last()) continue
            ts.add(t); px.add(ox); py.add(oy); pz.add(oz)
        }
        if (ts.size < MIN_PAIRS) return null
        val m = ts.size
        val sig = sigmaS * 1e9
        val half = 3 * sig
        val maxX = MAX_SHIFT_RAD * fx
        val maxY = MAX_SHIFT_RAD * fy
        val outX = DoubleArray(m)
        val outY = DoubleArray(m)
        val outZ = DoubleArray(m)
        var lo = 0
        for (k in 0 until m) {
            val tk = ts[k]
            while (tk - ts[lo] > half) lo++
            var sx = 0.0
            var sy = 0.0
            var sz = 0.0
            var sw = 0.0
            var j = lo
            while (j < m && ts[j] - tk <= half) {
                val d = (ts[j] - tk) / sig
                val w = exp(-0.5 * d * d)
                sx += w * px[j]; sy += w * py[j]; sz += w * pz[j]; sw += w
                j++
            }
            outX[k] = (px[k] - sx / sw).coerceIn(-maxX, maxX)
            outY[k] = (py[k] - sy / sw).coerceIn(-maxY, maxY)
            outZ[k] = (pz[k] - sz / sw).coerceIn(-MAX_ZOOM, MAX_ZOOM)
        }
        return Shake(ts.toLongArray(), outX, outY, fx, fy, if (zoom && zoomPairs >= MIN_PAIRS) outZ else null)
    }

    private const val MIN_PAIRS = 30

    private fun median3(v: DoubleArray): Double {
        val a = v[0]; val b = v[1]; val c = v[2]
        return max(min(a, b), min(max(a, b), c))
    }

    // ------------------------------------------------------------ phase correlation

    /** Content shift of b relative to a (px, b(x) = a(x − d)), and the correlation peak height. */
    internal fun phaseCorrelate(a: Array<DoubleArray>, b: Array<DoubleArray>, FW: Int = StabVision.FW, FH: Int = StabVision.FH): DoubleArray {
        val n = FW * FH
        val re = DoubleArray(n)
        val im = DoubleArray(n)
        val ar = a[0]; val ai = a[1]; val br = b[0]; val bi = b[1]
        for (i in 0 until n) {
            val r = br[i] * ar[i] + bi[i] * ai[i]
            val c = bi[i] * ar[i] - br[i] * ai[i]
            val mag = hypot(r, c) + 1e-9
            re[i] = r / mag
            im[i] = c / mag
        }
        fft2(re, im, FW, FH, true)
        var best = 0
        for (i in 1 until n) if (re[i] > re[best]) best = i
        val bx = best % FW
        val by = best / FW
        var fxp = bx + parabola(re[by * FW + (bx - 1 + FW) % FW], re[best], re[by * FW + (bx + 1) % FW])
        var fyp = by + parabola(re[((by - 1 + FH) % FH) * FW + bx], re[best], re[((by + 1) % FH) * FW + bx])
        if (fxp > FW / 2.0) fxp -= FW
        if (fyp > FH / 2.0) fyp -= FH
        return doubleArrayOf(fxp, fyp, re[best] / n)
    }

    /** Forward spectrum of one strip (windowed), for tests. */
    internal fun spectrum(strip: FloatArray): Array<DoubleArray> {
        val re = DoubleArray(FW * FH)
        val im = DoubleArray(FW * FH)
        for (y in 0 until FH) {
            val wy = 0.5 - 0.5 * cos(2 * PI * y / (FH - 1))
            for (x in 0 until FW) re[y * FW + x] = strip[y * FW + x] * wy * (0.5 - 0.5 * cos(2 * PI * x / (FW - 1)))
        }
        fft2(re, im, FW, FH, false)
        return arrayOf(re, im)
    }

    private fun parabola(l: Double, c: Double, r: Double): Double {
        val d = l - 2 * c + r
        return if (abs(d) < 1e-12) 0.0 else 0.5 * (l - r) / d
    }

    internal fun fft2(re: DoubleArray, im: DoubleArray, w: Int, h: Int, inverse: Boolean) {
        val rr = DoubleArray(max(w, h))
        val ii = DoubleArray(max(w, h))
        for (y in 0 until h) {
            System.arraycopy(re, y * w, rr, 0, w)
            System.arraycopy(im, y * w, ii, 0, w)
            fft(rr, ii, w, inverse)
            System.arraycopy(rr, 0, re, y * w, w)
            System.arraycopy(ii, 0, im, y * w, w)
        }
        for (x in 0 until w) {
            for (y in 0 until h) { rr[y] = re[y * w + x]; ii[y] = im[y * w + x] }
            fft(rr, ii, h, inverse)
            for (y in 0 until h) { re[y * w + x] = rr[y]; im[y * w + x] = ii[y] }
        }
    }

    private fun fft(re: DoubleArray, im: DoubleArray, n: Int, inverse: Boolean) {
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j xor bit
            if (i < j) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        var len = 2
        while (len <= n) {
            val ang = 2 * PI / len * (if (inverse) 1 else -1)
            val wr = cos(ang)
            val wi = sin(ang)
            var i = 0
            while (i < n) {
                var cr = 1.0
                var ci = 0.0
                for (k in 0 until len / 2) {
                    val u = i + k
                    val v = i + k + len / 2
                    val xr = re[v] * cr - im[v] * ci
                    val xi = re[v] * ci + im[v] * cr
                    re[v] = re[u] - xr; im[v] = im[u] - xi
                    re[u] += xr; im[u] += xi
                    val t = cr * wr - ci * wi
                    ci = cr * wi + ci * wr
                    cr = t
                }
                i += len
            }
            len = len shl 1
        }
    }
}
