// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Stabilization while recording: the virtual camera for frame i is planned
 * when frame i + [Config.lookahead] has arrived, so the take is written once,
 * already stable, up to a second behind the sensor.
 *
 * Camera path. The gyro gives the rotation inside and between frames; the
 * picture tracker (`stab_motion.h`) adds what the gyro cannot see (walking
 * bob, hidden OIS, forward surge). Both form one body-frame path per axis
 * (pitch, yaw, roll, log zoom), re-evaluated over the whole window for every
 * frame, so a late measurement still counts.
 *
 * Path planning. Receding horizon: over the window minimise
 *   Σ w1·|D1 s|² + w2·|D2 s|² + w3·|D3 s|² + λ(s − p)·|s − p|²,  s − p inside
 * the crop's box, with the last three emitted frames fixed as the past. Only
 * the first frame is used, then the window moves on. λ is almost nothing while
 * the correction is small against the box and grows as the crop runs out: the
 * view holds still as long as it can and follows only a camera that really
 * moves. A constant λ (the first version) passed all hand sway under 0.5 Hz
 * and swung 5 % past the end of every pan; with the shake gone, that slow
 * swing was the first thing seen. Quadratic per pass, so a few reweighted
 * solves replace the thousands of steps of the L1 [StabPathSolver].
 *
 * Output per frame is a mesh of source positions ([MESH] px cells) with
 * rolling shutter and lens distortion, for `vf_stablive.comp`. Every mesh is
 * checked against the frame border, so no edge is ever shown.
 *
 * Pure JVM. All public calls are synchronized (camera thread + tracker thread).
 */
internal class StabLive(private val c: Config) {
    data class Config(
        val encodeW: Int, val encodeH: Int,
        val sensorH: Int,
        val cropLeft: Double, val cropTop: Double, val cropW: Double, val cropH: Double,
        val lens: StabPlanner.Lens,
        /** Frames held back; the plan sees this far ahead. */
        val lookahead: Int,
        /** Crop per side, fraction of the frame. */
        val cropMargin: Double = CROP_MARGIN,
        /** Largest zoom correction (log), only spent with picture measurements. */
        val zoomRange: Double = 0.012,
        /** Gyro timestamp shift ([StabPlanner.Calibration.gyroOffsetNs]). */
        val gyroOffsetNs: Long = 0L,
        val borderPx: Double = 2.0,
        val rollShare: Double = 0.4,
        /** Follow the camera more in frames smeared by their own exposure (0 = off). */
        val blurRefPx: Double = 0.01 * encodeW,
    )

    /** Warp for one frame: [mesh] = source x,y (encode px) per node, row-major. */
    class Out(val seq: Long, val mesh: FloatArray, val correctionPx: Double, val pulled: Boolean)

    private class Frame(val seq: Long, val ts: Long, val exp: Long, val skew: Long) {
        /** Picture motion beyond the gyro since the previous frame: body rotation + log scale. */
        var extra: DoubleArray? = null
        var box: DoubleArray? = null
        var blur = 0.0
        val centre: Long get() = ts + exp / 2 + skew / 2
    }

    val meshW = (c.encodeW + MESH - 1) / MESH + 1
    val meshH = (c.encodeH + MESH - 1) / MESH + 1

    private val sx = c.encodeW / c.cropW
    private val sy = c.encodeH / c.cropH
    private val fxe = c.lens.fx * sx
    private val fye = c.lens.fy * sy
    private val fo = fxe / (1.0 - 2.0 * c.cropMargin)
    private val track = Track()
    private val frames = ArrayDeque<Frame>()
    /** Last three emitted frames, oldest first: camera and virtual orientation, zoom correction, zoom path. */
    private class Past(val frame: Frame, val cam: DoubleArray, val virt: DoubleArray, val camZ: Double, val virtZ: Double)
    private val past = ArrayDeque<Past>()
    @Volatile var offsetNs = c.gyroOffsetNs
        private set
    private var offsetTarget = c.gyroOffsetNs
    private val bands = Array(StabPlanner.BANDS) { DoubleArray(9) }
    private val rel = Array(StabPlanner.BANDS) { DoubleArray(9) }
    private val pt = DoubleArray(2)

    val pending: Int @Synchronized get() = frames.size

    /** Sidecar-frame gyro sample ([GyroCameraFrameMapper] axes), in time order. */
    @Synchronized fun addGyro(t: Long, x: Float, y: Float, z: Float) = track.add(t, x, y, z)

    @Synchronized fun addFrame(seq: Long, ts: Long, exposureNs: Long, skewNs: Long) {
        frames.addLast(Frame(seq, ts, max(0L, exposureNs), max(0L, skewNs)))
    }

    // Gyro clock sync from roll, the one axis walking and parallax do not
    // touch. With true offset T and roll rate w, the camera rolled
    // roll(t1-T) - roll(t0-T); at offset 0 the gyro says roll(t1) - roll(t0),
    // so the difference is -T*(w1-w0): a running least-squares slope.
    private var sxx = 0.0
    private var sxy = 0.0
    private var syy = 0.0
    private var sn = 0.0

    private fun sync(a: Frame, b: Frame, rollBody: Double) {
        fun rate(f: Frame) = StabPlanner.Quat.log(StabPlanner.Quat.mul(
            StabPlanner.Quat.conj(orient(f, f.centre - 2_000_000L)), orient(f, f.centre + 2_000_000L)))[2] / 4e6 // rad/ns
        val x = rate(b) - rate(a)
        val y = rollBody - offsetNs * x
        val keep = 1.0 - 1.0 / SYNC_FRAMES
        sxx = sxx * keep + x * x; sxy = sxy * keep + x * y; syy = syy * keep + y * y; sn = sn * keep + 1
        syncedOffsetNs()?.let { offsetTarget = it }
    }

    /** Measured offset once its standard error is below [SYNC_ERROR_NS], else null. */
    @Synchronized fun syncedOffsetNs(): Long? {
        if (sn < 40 || sxx <= 0) return null
        val t = -sxy / sxx
        return if (syncError() < SYNC_ERROR_NS && abs(t) < SYNC_MAX_NS) t.toLong() else null
    }

    private fun syncError() = sqrt(max(0.0, syy - sxy * sxy / sxx) / sn / sxx)

    @Synchronized fun syncText(): String =
        if (sxx <= 0) "none" else "%.2f±%.2fms".format(-sxy / sxx / 1e6, syncError() / 1e6)

    /**
     * Residual picture motion of [seq] against [ref], from the tracker: content
     * shift [tx],[ty] (encode px), roll (x' = x − roll·y) and log scale.
     * Convention of the small body rotation r: content dx = −fx·r_y,
     * dy = +fy·r_x, roll = −r_z (see StabLiveTest). False = refused: more than
     * a hand adds beyond the gyro between frames, so something passing by.
     */
    @Synchronized fun addVision(ref: Long, seq: Long, tx: Double, ty: Double, roll: Double, scale: Double): Boolean {
        if (hypot(tx, ty) > MAX_SHIFT * c.encodeW || abs(roll) > MAX_SHIFT || abs(scale) > MAX_SHIFT) return false
        val span = (seq - ref).coerceAtLeast(1)
        // A pair over a gap spreads its motion over the frames in between.
        for (f in frames) if (f.seq in ref + 1..seq) {
            f.extra = doubleArrayOf(ty / fye / span, -tx / fxe / span, -roll / span, scale / span)
        }
        val a = find(ref)
        val b = find(seq)
        if (span == 1L && a != null && b != null) sync(a, b, -roll)
        return true
    }

    /**
     * Content displacement (encode px) the gyro alone predicts from [ref] to
     * [seq] at the given points, x,y pairs: the tracker's starting positions.
     */
    @Synchronized fun predict(ref: Long, seq: Long, points: FloatArray): FloatArray? {
        val a = find(ref) ?: return null
        val b = find(seq) ?: return null
        val out = FloatArray(points.size)
        for (k in points.indices step 2) {
            val x = points[k].toDouble()
            val y = points[k + 1].toDouble()
            val nx = (x - (c.lens.cx - c.cropLeft) * sx) / fxe
            val ny = (y - (c.lens.cy - c.cropTop) * sy) / fye
            val q0 = orient(a, rowTime(a, y))
            var u = x
            var v = y
            repeat(2) { // the target row sets its own exposure time
                val m = StabPlanner.Quat.toMat(StabPlanner.Quat.mul(StabPlanner.Quat.conj(orient(b, rowTime(b, v))), q0))
                val rz = m[6] * nx + m[7] * ny + m[8]
                if (rz <= 1e-3) return null
                u = x + fxe * ((m[0] * nx + m[1] * ny + m[2]) / rz - nx)
                v = y + fye * ((m[3] * nx + m[4] * ny + m[5]) / rz - ny)
            }
            out[k] = (u - x).toFloat()
            out[k + 1] = (v - y).toFloat()
        }
        return out
    }

    private fun find(seq: Long): Frame? = frames.firstOrNull { it.seq == seq } ?: past.firstOrNull { it.frame.seq == seq }?.frame

    /** The next frame's warp once enough future is known ([flush] = the take ended: use what is there). */
    @Synchronized fun next(flush: Boolean = false): Out? {
        val n = min(frames.size, c.lookahead + 1)
        if (n == 0 || (!flush && frames.size <= c.lookahead)) return null
        // Offset changes glide: 0.1 ms per frame moves the picture by well under a pixel.
        offsetNs += (offsetTarget - offsetNs).coerceIn(-OFFSET_STEP_NS, OFFSET_STEP_NS)

        // Camera orientation of the window, continued from the last emitted frame.
        val cam = arrayOfNulls<DoubleArray>(n)
        val p = Array(AXES) { DoubleArray(n) }
        var prev = past.lastOrNull()?.frame
        var cur = past.lastOrNull()?.cam ?: orient(frames[0], frames[0].centre)
        val acc = DoubleArray(AXES)
        for (j in 0 until n) {
            val f = frames[j]
            val pf = prev
            if (pf != null) {
                var d = StabPlanner.Quat.mul(StabPlanner.Quat.conj(orient(pf, pf.centre)), orient(f, f.centre))
                f.extra?.let { e -> d = StabPlanner.Quat.mul(d, StabPlanner.Quat.exp(doubleArrayOf(e[0], e[1], e[2]))); acc[3] += e[3] }
                cur = StabPlanner.Quat.normalize(StabPlanner.Quat.mul(cur, d))
                val r = StabPlanner.Quat.log(d)
                for (a in 0 until 3) acc[a] += r[a]
            }
            cam[j] = cur
            for (a in 0 until AXES) p[a][j] = acc[a]
            if (f.box == null) measureBox(f)
            prev = f
        }

        // Past virtual path in the same coordinates (last emitted camera pose = 0).
        val s0 = Array(AXES) { a -> DoubleArray(3) { p[a][0] } }
        val last = past.lastOrNull()
        if (last != null) {
            val e = StabPlanner.Quat.log(StabPlanner.Quat.mul(StabPlanner.Quat.conj(last.cam), last.virt))
            val s = doubleArrayOf(e[0], e[1], e[2], last.virtZ - last.camZ)
            for (a in 0 until AXES) s0[a][2] = s[a]
            for (k in 1..2) {
                val i = past.size - 1 - k
                if (i >= 0) {
                    val r = StabPlanner.Quat.log(StabPlanner.Quat.mul(StabPlanner.Quat.conj(past[i].virt), past[i + 1].virt))
                    for (a in 0 until 3) s[a] -= r[a]
                    s[3] -= past[i + 1].virtZ - past[i].virtZ
                }
                for (a in 0 until AXES) s0[a][2 - k] = s[a]
            }
        }

        val lam = DoubleArray(n) { j ->
            if (c.blurRefPx <= 0) 1.0 else 1.0 + (frames[j].blur / c.blurRefPx).let { it * it }
        }
        val d = DoubleArray(AXES)
        for (a in 0 until AXES) {
            val box = DoubleArray(n) { j -> if (a < 3) frames[j].box!![a] else c.zoomRange }
            d[a] = solveFirst(p[a], box, s0[a], lam, c.lookahead) - p[a][0]
        }

        val f = frames.first()
        fillRel(f)
        var alpha = 1.0
        if (!fits(d, 1.0)) {
            var lo = 0.0
            var hi = 1.0
            repeat(10) { val m = 0.5 * (lo + hi); if (fits(d, m)) lo = m else hi = m }
            alpha = lo
            fits(d, alpha)
        }
        val focal = fo * exp(alpha * d[3])
        val mesh = FloatArray(meshW * meshH * 2)
        var i = 0
        for (gy in 0 until meshH) for (gx in 0 until meshW) {
            project(gx * MESH.toDouble(), gy * MESH.toDouble(), focal)
            mesh[i++] = pt[0].toFloat()
            mesh[i++] = pt[1].toFloat()
        }
        val virt = StabPlanner.Quat.normalize(StabPlanner.Quat.mul(cam[0]!!,
            StabPlanner.Quat.exp(DoubleArray(3) { alpha * d[it] })))
        val z = (last?.camZ ?: 0.0) + p[3][0]
        past.addLast(Past(f, cam[0]!!, virt, z, z + alpha * d[3]))
        while (past.size > 3) past.removeFirst()
        frames.removeFirst()
        track.trim(past.first().frame.ts - TRIM_NS)
        return Out(f.seq, mesh, hypot(d[0] * fye, d[1] * fxe) * alpha, alpha < 1.0)
    }

    // -------------------------------------------------------------- geometry

    private fun rowTime(f: Frame, yEnc: Double): Long =
        f.ts + f.exp / 2 + (f.skew * ((c.cropTop + yEnc / sy) / c.sensorH)).toLong()

    /** Gyro orientation at a sensor time. */
    @Suppress("UNUSED_PARAMETER")
    private fun orient(f: Frame, time: Long): DoubleArray = track.at(time - offsetNs)

    /** Per-band rotation: camera at the frame centre → camera at the band's time. */
    private fun fillRel(f: Frame) {
        val qc = orient(f, f.centre)
        val e = f.extra
        // Picture motion of this frame step, spread over its own readout.
        val step = past.lastOrNull()?.frame?.takeIf { it.seq < f.seq }?.let { (f.centre - it.centre).toDouble() }
        for (b in rel.indices) {
            val t = f.ts + f.exp / 2 + (f.skew * ((b + 0.5) / rel.size)).toLong()
            var q = StabPlanner.Quat.mul(StabPlanner.Quat.conj(qc), orient(f, t))
            if (e != null && step != null && step > 0) {
                val k = (t - f.centre) / step
                q = StabPlanner.Quat.mul(q, StabPlanner.Quat.exp(doubleArrayOf(k * e[0], k * e[1], k * e[2])))
            }
            // transpose: band camera ← centre camera
            val m = StabPlanner.Quat.toMat(q)
            for (r in 0 until 3) for (k in 0 until 3) rel[b][r * 3 + k] = m[k * 3 + r]
        }
    }

    /** Border test of correction [d]·[k] on the frame last given to [fillRel]; leaves [bands] set for it. */
    private fun fits(d: DoubleArray, k: Double, focal: Double = fo * exp(k * d[3])): Boolean {
        val v = StabPlanner.Quat.toMat(StabPlanner.Quat.exp(doubleArrayOf(k * d[0], k * d[1], k * d[2])))
        for (b in bands.indices) {
            val r = rel[b]
            val o = bands[b]
            for (i in 0 until 3) for (j in 0 until 3)
                o[i * 3 + j] = r[i * 3] * v[j] + r[i * 3 + 1] * v[3 + j] + r[i * 3 + 2] * v[6 + j]
        }
        val w = c.encodeW.toDouble()
        val h = c.encodeH.toDouble()
        for (side in 0 until 4) for (i in 0 until BORDER) {
            val t = i.toDouble() / BORDER
            val x = when (side) { 0 -> t * w; 1 -> w; 2 -> (1 - t) * w; else -> 0.0 }
            val y = when (side) { 0 -> 0.0; 1 -> t * h; 2 -> h; else -> (1 - t) * h }
            if (!project(x, y, focal)) return false
            if (pt[0] < c.borderPx || pt[0] > w - c.borderPx || pt[1] < c.borderPx || pt[1] > h - c.borderPx) return false
        }
        return true
    }

    private fun project(x: Double, y: Double, focal: Double): Boolean = StabPlanner.projectBands(
        bands, c.lens, focal, c.encodeW.toDouble(), c.encodeH.toDouble(),
        c.cropLeft, c.cropTop, sx, sy, c.sensorH, x, y, pt,
    )

    /** Correction room of a frame per axis (largest box whose corners all stay inside), and its motion smear. */
    private fun measureBox(f: Frame) {
        fillRel(f)
        val focal = fo * exp(-c.zoomRange)
        val lim = DoubleArray(3)
        val d = DoubleArray(4)
        for (a in 0 until 3) {
            var best = Double.MAX_VALUE
            for (sign in intArrayOf(1, -1)) {
                var lo = 0.0
                var hi = 0.3
                repeat(9) {
                    val m = 0.5 * (lo + hi)
                    d.fill(0.0); d[a] = sign * m
                    if (fits(d, 1.0, focal)) lo = m else hi = m
                }
                best = min(best, lo)
            }
            lim[a] = best
        }
        lim[2] *= c.rollShare
        // All axes at their limit together must still fit. The short side runs
        // out first, so yaw then gets the room only it can use.
        fun corners(m: Double, yaw: Double): Boolean {
            for (k in 0 until 8) {
                for (a in 0 until 3) d[a] = lim[a] * (if (a == 1) yaw else m) * (if ((k shr a) and 1 == 0) 1 else -1)
                if (!fits(d, 1.0, focal)) return false
            }
            return true
        }
        fun largest(from: Double, ok: (Double) -> Boolean): Double {
            var lo = from
            var hi = 1.0
            repeat(7) { val m = 0.5 * (lo + hi); if (ok(m)) lo = m else hi = m }
            return lo
        }
        val all = largest(0.0) { corners(it, it) }
        val yaw = largest(all) { corners(all, it) }
        f.box = DoubleArray(3) { max(lim[it] * (if (it == 1) yaw else all), 1e-6) }
        if (f.exp > 0) {
            val t = f.ts + f.skew / 2
            val r = StabPlanner.Quat.log(StabPlanner.Quat.mul(StabPlanner.Quat.conj(orient(f, t)), orient(f, t + f.exp)))
            f.blur = fxe * hypot(r[0], r[1]) + abs(r[2]) * 0.5 * hypot(c.encodeW.toDouble(), c.encodeH.toDouble())
        }
    }

    /** Camera→world orientation from the gyro, grown at the end and trimmed at the start. */
    private class Track {
        private var t = LongArray(4096)
        private var q = DoubleArray(4096 * 4)
        private var n = 0
        private var lastRate: DoubleArray? = null

        fun add(time: Long, x: Float, y: Float, z: Float) {
            if (n > 0 && time <= t[n - 1]) return
            if (!(x + y + z).isFinite()) return
            val w = StabPlanner.cameraRate(x.toDouble(), y.toDouble(), z.toDouble())
            var cur = if (n == 0) doubleArrayOf(1.0, 0.0, 0.0, 0.0) else get(n - 1)
            val p = lastRate
            if (p != null) {
                val dt = (time - t[n - 1]) * 1e-9
                if (dt < 0.1) cur = StabPlanner.Quat.normalize(StabPlanner.Quat.mul(cur,
                    StabPlanner.Quat.exp(DoubleArray(3) { 0.5 * (w[it] + p[it]) * dt })))
            }
            if (n == t.size) { t = t.copyOf(2 * n); q = q.copyOf(8 * n) }
            t[n] = time
            cur.copyInto(q, 4 * n)
            n++
            lastRate = w
        }

        private fun get(i: Int) = doubleArrayOf(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3])

        fun at(time: Long): DoubleArray {
            if (n == 0) return doubleArrayOf(1.0, 0.0, 0.0, 0.0)
            if (time <= t[0]) return get(0)
            if (time >= t[n - 1]) return get(n - 1)
            var lo = 0
            var hi = n - 1
            while (hi - lo > 1) { val m = (lo + hi) ushr 1; if (t[m] <= time) lo = m else hi = m }
            return StabPlanner.Quat.slerp(get(lo), get(hi), (time - t[lo]).toDouble() / (t[hi] - t[lo]))
        }

        fun trim(before: Long) {
            if (n < 3000 || t[n / 2] >= before) return
            val k = n / 2
            t.copyInto(t, 0, k, n)
            q.copyInto(q, 0, 4 * k, 4 * n)
            n -= k
        }
    }

    companion object {
        /** Mesh cell, output px. A multiple of the shader's workgroup, so each group reads one cell. */
        const val MESH = 64
        /** Crop per side that pays for the correction. */
        const val CROP_MARGIN = 0.08
        private const val AXES = 4
        private const val BORDER = 6
        private const val MAX_SHIFT = 0.02
        private const val SYNC_FRAMES = 300.0
        private const val SYNC_ERROR_NS = 400_000.0
        private const val SYNC_MAX_NS = 30_000_000.0
        private const val OFFSET_STEP_NS = 100_000L
        private const val TRIM_NS = 1_000_000_000L
        private const val REF_LOOKAHEAD = 30.0
        private val W = doubleArrayOf(500.0, 3e3, 1e3)
        /** Pull to the camera with the correction at zero and at the crop limit. */
        private const val PULL_MIN = 0.03
        private const val PULL_MAX = 3.0
        private const val REWEIGHTS = 3
        /** ADMM step weight, near the stiffness of the path terms: ~8x fewer steps than 1. */
        private const val RHO = 30.0
        private val D = arrayOf(doubleArrayOf(-1.0, 1.0), doubleArrayOf(1.0, -2.0, 1.0), doubleArrayOf(-1.0, 3.0, -3.0, 1.0))

        /**
         * First sample of the smoothed path over [p] (window), corrections
         * inside ±[box], continuing from the three values in [s0]. [ease] =
         * extra pull to the camera per frame (1 = none). The weights are set
         * for a 30-frame look-ahead; a shorter one shortens the filter with it
         * (w_k ∝ L^k), else it plans further than it can see and overshoots.
         */
        internal fun solveFirst(p: DoubleArray, box: DoubleArray, s0: DoubleArray, ease: DoubleArray, lookahead: Int): Double {
            val n = p.size
            val scale = box.sorted()[n / 2].coerceAtLeast(1e-9)
            val r = lookahead.coerceIn(2, 60) / REF_LOOKAHEAD
            val base = Array(n) { DoubleArray(n) }
            val lin = DoubleArray(n)
            val q = DoubleArray(n) { (p[it] - p[0]) / scale }
            val lim = DoubleArray(n) { box[it].coerceAtLeast(1e-9) / scale }
            val old = DoubleArray(3) { (s0[it] - p[0]) / scale }
            for (o in 0 until 3) {
                val w = W[o] * r.pow(o + 1)
                val e = D[o]
                for (row in 0 until n) {
                    var known = 0.0
                    for (a in e.indices) { val x = row - o - 1 + a; if (x < 0) known += e[a] * old[3 + x] }
                    for (a in e.indices) {
                        val x = row - o - 1 + a
                        if (x < 0) continue
                        lin[x] -= w * e[a] * known
                        for (b in e.indices) { val y = row - o - 1 + b; if (y >= 0) base[x][y] += w * e[a] * e[b] }
                    }
                }
            }
            val h = Array(n) { DoubleArray(n) }
            val g = DoubleArray(n)
            val lam = DoubleArray(n)
            // First guess: the view stays where it is.
            val x = DoubleArray(n) { old[2] }
            var over = false
            repeat(REWEIGHTS) {
                over = false
                for (j in 0 until n) {
                    val use = min(1.0, abs(x[j] - q[j]) / lim[j])
                    lam[j] = ease[j] * (PULL_MIN + (PULL_MAX - PULL_MIN) * use * use * use * use)
                    g[j] = lin[j] + lam[j] * q[j]
                }
                factor(base, lam, 0.0, h)
                solve(h, g, x)
                for (j in 0 until n) if (abs(x[j] - q[j]) > lim[j]) over = true
            }
            if (!over) return x[0] * scale + p[0]
            // The crop limit binds: ADMM from the free solution.
            factor(base, lam, RHO, h)
            val u = DoubleArray(n) { x[it].coerceIn(q[it] - lim[it], q[it] + lim[it]) }
            val v = DoubleArray(n)
            val y = DoubleArray(n)
            for (it in 0 until 300) {
                for (j in 0 until n) y[j] = g[j] + RHO * (u[j] - v[j])
                solve(h, y, x)
                var err = 0.0
                for (j in 0 until n) {
                    val m = 1.6 * x[j] - 0.6 * u[j] + v[j]
                    val z = m.coerceIn(q[j] - lim[j], q[j] + lim[j])
                    v[j] = m - z
                    err = max(err, max(abs(z - u[j]), abs(x[j] - z)))
                    u[j] = z
                }
                if (err < 1e-4) break
            }
            return u[0] * scale + p[0]
        }

        /** Cholesky of [a] + diag([d] + [add]) into the lower half of [h] (dense: n ≤ 61). */
        private fun factor(a: Array<DoubleArray>, d: DoubleArray, add: Double, h: Array<DoubleArray>) {
            for (j in d.indices) for (k in 0..j) {
                var t = a[j][k]
                if (j == k) t += d[j] + add
                for (z in 0 until k) t -= h[j][z] * h[k][z]
                h[j][k] = if (j == k) sqrt(max(t, 1e-12)) else t / h[k][k]
            }
        }

        private fun solve(h: Array<DoubleArray>, b: DoubleArray, x: DoubleArray) {
            val n = b.size
            for (j in 0 until n) {
                var y = b[j]
                for (k in 0 until j) y -= h[j][k] * x[k]
                x[j] = y / h[j][j]
            }
            for (j in n - 1 downTo 0) {
                var y = x[j]
                for (k in j + 1 until n) y -= h[k][j] * x[k]
                x[j] = y / h[j][j]
            }
        }
    }
}
