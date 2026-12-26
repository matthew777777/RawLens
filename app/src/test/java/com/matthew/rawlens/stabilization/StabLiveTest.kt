// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

class StabLiveTest {
    // Same camera as StabPlannerTest: fx = 2880 encode px at 4K.
    private val lens = StabPlanner.Lens(6000.0, 6000.0, 4000.0, 3000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, false)
    private val f = 2880.0
    private fun cfg(look: Int = 15, l: StabPlanner.Lens = lens, offset: Long = 0L) =
        StabLive.Config(3840, 2160, 6000, 0.0, 750.0, 8000.0, 4500.0, l, look, gyroOffsetNs = offset)
    private val dt = 1.0 / 30

    /** Runs a take; [see] false hides the camera motion from the gyro and gives it to the tracker instead. */
    private fun run(n: Int, look: Int = 15, l: StabPlanner.Lens = lens, skew: Long = 0L,
                    vision: ((Int) -> DoubleArray)? = null, rate: (Double) -> DoubleArray): List<StabLive.Out> {
        val s = StabLive(cfg(look, l))
        val out = ArrayList<StabLive.Out>()
        var t = -0.05
        for (i in 0 until n) {
            while (t < i * dt + 0.05) {
                val r = rate(t)
                s.addGyro((t * 1e9).toLong(), r[0].toFloat(), r[1].toFloat(), r[2].toFloat()); t += 0.0025
            }
            s.addFrame(i.toLong(), (i * dt * 1e9).toLong(), 0L, skew)
            if (i > 0 && vision != null) vision(i).let { v -> s.addVision(i - 1L, i.toLong(), v[0], v[1], v[2], v[3]) }
            s.next()?.let { out.add(it) }
        }
        while (true) out.add(s.next(flush = true) ?: break)
        return out
    }

    private val cx = 30; private val cy = 17 // node (1920, 1088)
    private fun node(o: StabLive.Out, x: Int, y: Int) = (y * 61 + x).let { o.mesh[2 * it].toDouble() to o.mesh[2 * it + 1].toDouble() }
    private fun rms(a: List<Double>) = sqrt(a.sumOf { it * it } / a.size)
    private fun d2(a: List<Double>) = (1 until a.size - 1).map { a[it + 1] - 2 * a[it] + a[it - 1] }
    private fun assertInside(o: List<StabLive.Out>) = o.forEach { r ->
        // last mesh row/column lies past the frame, so test the nodes inside it
        for (y in 0..33) for (x in 0..60) node(r, x, y).let { (u, v) ->
            assertTrue("frame ${r.seq} node $x,$y -> $u,$v", u in 0.0..3840.0 && v in 0.0..2160.0) }
    }

    @Test fun `still camera is a centred crop, every frame comes out once and in order`() {
        val o = run(40) { doubleArrayOf(0.0, 0.0, 0.0) }
        assertEquals((0L until 40L).toList(), o.map { it.seq })
        node(o[20], 0, 0).let { (x, y) -> assertEquals(0.08 * 3840, x, 0.5); assertEquals(0.08 * 2160, y, 0.5) }
    }

    @Test fun `nothing comes out before the look-ahead is filled`() {
        val s = StabLive(cfg())
        for (i in 0 until 15) { s.addFrame(i.toLong(), (i * dt * 1e9).toLong(), 0, 0); assertNull(s.next()) }
        s.addFrame(15, (15 * dt * 1e9).toLong(), 0, 0)
        assertEquals(0L, s.next()!!.seq)
    }

    /** Output motion of a world point = its camera motion minus the warp's source motion. */
    @Test fun `gyro shake is cancelled on every axis`() {
        for (axis in 0 until 3) {
            val amp = 0.008
            val o = run(150) { t -> DoubleArray(3).also { it[axis] = amp * 2 * PI * 2 * kotlin.math.cos(2 * PI * 2 * t) } }
            assertInside(o)
            val probeX = if (axis == 2) 50 else cx
            val res = o.drop(20).dropLast(20).map { r ->
                val a = amp * sin(2 * PI * 2 * r.seq * dt)
                val (x, y) = node(r, probeX, cy)
                // content law: dx = +f*ry, dy = -f*rx; roll +rz turns content counter-clockwise
                when (axis) {
                    0 -> (y - 1086.72) - (-f * a)
                    1 -> (x - 1920.0) - f * a
                    else -> (y - 1086.72) - (-(node(r, probeX, cy).first - 1920.0) * a)
                }
            }
            val mean = res.average()
            val left = rms(res.map { it - mean })
            val raw = (if (axis == 2) (50 - 30) * 64 * 0.84 else f) * amp / sqrt(2.0)
            assertTrue("axis $axis left $left of $raw", left < 0.12 * raw)
        }
    }

    @Test fun `picture-only motion is cancelled with the same signs as the gyro`() {
        val amp = 25.0
        fun c(i: Int) = sin(2 * PI * 2 * i * dt)
        val o = run(150, vision = { i -> val d = c(i) - c(i - 1); doubleArrayOf(amp * d, -0.6 * amp * d, 0.006 * d, 0.0) }) { DoubleArray(3) }
        assertInside(o)
        val mid = o.drop(20).dropLast(20)
        // The source point must follow the content: +amp in x, -0.6 amp in y, roll x' = x - roll*y.
        val x = mid.map { node(it, cx, cy).first - 1920.0 - amp * c(it.seq.toInt()) }
        val y = mid.map { node(it, cx, cy).second - 1086.72 + 0.6 * amp * c(it.seq.toInt()) }
        val roll = mid.map { (node(it, 50, cy).second - node(it, 10, cy).second) / (node(it, 50, cy).first - node(it, 10, cy).first) - 0.006 * c(it.seq.toInt()) }
        assertTrue("x ${rms(x)}", rms(x) < 0.15 * amp / 1.41)
        assertTrue("y ${rms(y)}", rms(y) < 0.1 * amp / 1.41)
        assertTrue("roll ${rms(roll)}", rms(roll) < 0.15 * 0.006 / 1.41)
    }

    @Test fun `zoom pulse is cancelled`() {
        val amp = 0.006
        fun c(i: Int) = sin(2 * PI * 2 * i * dt)
        val o = run(150, vision = { i -> doubleArrayOf(0.0, 0.0, 0.0, amp * (c(i) - c(i - 1))) }) { DoubleArray(3) }
        assertInside(o)
        val r = o.drop(20).dropLast(20).map {
            kotlin.math.ln((node(it, 50, cy).first - node(it, 10, cy).first) / (40 * 64 * 0.84)) - amp * c(it.seq.toInt()) }
        assertTrue("left ${rms(r)}", rms(r) < 0.15 * amp / 1.41)
    }

    @Test fun `predict matches the law the picture motion is read with`() {
        val s = StabLive(cfg())
        for (k in -20..60) s.addGyro((k * 2.5e6).toLong(), 0.1f, 0.2f, 0.3f)
        s.addFrame(0, 0, 0, 0); s.addFrame(1, 33_333_333, 0, 0)
        val p = s.predict(0, 1, floatArrayOf(1920f, 1080f, 2920f, 1080f))!!
        assertEquals(f * 0.2 * dt, p[0].toDouble(), 0.5)
        assertEquals(-f * 0.1 * dt, p[1].toDouble(), 0.5)
        // counter-clockwise in Y-down: a point to the right moves up
        assertEquals(-1000 * 0.3 * dt, (p[3] - p[1]).toDouble(), 0.5)
    }

    @Test fun `steady pan keeps its speed and starts without a kick`() {
        val w = 0.25 // rad/s = 24 px/frame
        // 20 ms edges: a hard edge between two gyro samples makes the true angle ambiguous by
        // one sample (1.8 px here), which reads as a kick the planner never made.
        val e = 0.02
        fun up(t: Double) = ((t + e / 2) / e).coerceIn(0.0, 1.0)
        fun upSum(t: Double) = if (t <= -e / 2) 0.0 else if (t >= e / 2) t else (t + e / 2) * (t + e / 2) / (2 * e)
        val o = run(200) { t -> doubleArrayOf(0.0, w * (up(t - 1.5) - up(t - 5.0)), 0.0) }
        assertInside(o)
        var yaw = 0.0
        val path = o.map { r -> // output content position = camera content - source offset
            val t = r.seq * dt
            yaw = w * (upSum(t - 1.5) - upSum(t - 5.0))
            f * yaw - (node(r, cx, cy).first - 1920.0)
        }
        val v = (1 until path.size).map { path[it] - path[it - 1] }
        for (i in 90..120) assertEquals("speed at $i", 24.0, v[i], 1.2)
        val kicks = d2(path).map { abs(it) }
        val worst = kicks.indices.maxBy { kicks[it] }
        assertTrue("kick ${kicks[worst]} at frame ${worst + 1}: ${kicks.subList(maxOf(0, worst - 4), minOf(kicks.size, worst + 5)).map { "%.1f".format(it) }}, pulled ${o.count { it.pulled }}", kicks[worst] < 3.0)
    }

    /** 4K takes that lost every few frames: counted per frame, the pan slowed down and hurried around each gap. */
    @Test fun `a steady pan stays steady across lost frames`() {
        val w = 0.25 // rad/s = 24 px per frame time
        val lost = setOf(63, 70, 71, 78, 85, 86, 87, 95, 103, 104, 111)
        val slots = (0 until 170).filter { it !in lost }
        val s = StabLive(cfg(22))
        val o = ArrayList<StabLive.Out>()
        var t = -0.05
        for ((seq, i) in slots.withIndex()) {
            while (t < i * dt + 0.05) { s.addGyro((t * 1e9).toLong(), 0f, w.toFloat(), 0f); t += 0.0025 }
            s.addFrame(seq.toLong(), (i * dt * 1e9).toLong(), 0, 0)
            s.next()?.let { o.add(it) }
        }
        while (true) o.add(s.next(flush = true) ?: break)
        assertInside(o)
        val path = o.map { f * w * slots[it.seq.toInt()] * dt - (node(it, cx, cy).first - 1920.0) }
        for (k in 1 until o.size) if (slots[k] in 45..125) {
            val speed = (path[k] - path[k - 1]) / (slots[k] - slots[k - 1])
            assertEquals("speed at ${slots[k]}", 24.0, speed, 1.0) // counted per frame: 16.5 off
        }
    }

    /** Output content position (encode px) of a yaw-only take. */
    private fun yawPath(o: List<StabLive.Out>, yaw: (Double) -> Double) =
        o.map { f * yaw(it.seq * dt) - (node(it, cx, cy).first - 1920.0) }

    /** What is left once the shake is gone, and the first thing seen: slow hand sway must be held too. */
    @Test fun `slow hand sway is held still`() {
        for ((look, limit) in listOf(30 to 0.15, 22 to 0.2, 15 to 0.25)) for (hz in listOf(0.3, 0.5, 0.8)) {
            val amp = 50 / f
            val w = 2 * PI * hz
            val o = run(360, look) { t -> doubleArrayOf(0.0, if (t < 0) 0.0 else amp * w * kotlin.math.cos(w * t), 0.0) }
            assertInside(o)
            val path = yawPath(o) { t -> amp * sin(w * t) }.drop(180).dropLast(look)
            val left = (path.max() - path.min()) / 2
            assertTrue("look $look, $hz Hz: $left of 50 px left", left < limit * 50)
        }
    }

    /** The crop pays for 307 px each way; limits that fit all axes at their worst together stopped at 118. */
    @Test fun `a wide sway may use the whole crop`() {
        val amp = 180 / f
        val w = 2 * PI * 0.5
        val o = run(360, 30) { t -> doubleArrayOf(0.0, if (t < 0) 0.0 else amp * w * kotlin.math.cos(w * t), 0.0) }
        assertInside(o)
        val path = yawPath(o) { t -> amp * sin(w * t) }.drop(180).dropLast(30)
        val left = (path.max() - path.min()) / 2
        assertTrue("$left of 180 px left", left < 0.4 * 180)
    }

    /** Walking bobs the view up and down more than it sways it, and there is less room for it. */
    @Test fun `walking bob is held`() {
        val amp = 90 / f
        val w = 2 * PI * 0.5
        for (look in listOf(30, 22)) {
            val o = run(360, look) { t -> doubleArrayOf(if (t < 0) 0.0 else amp * w * kotlin.math.cos(w * t), 0.0, 0.0) }
            assertInside(o)
            val path = o.map { f * amp * sin(w * it.seq * dt) + (node(it, cx, cy).second - 1088.0) }.drop(180).dropLast(look)
            val left = (path.max() - path.min()) / 2
            assertTrue("look $look: $left of 90 px left", left < 5.5) // 8.0 before the pitch axis resisted more
        }
    }

    @Test fun `a pan that stops does not swing past its end`() {
        for (look in listOf(30, 22, 15)) {
            val w = 1200 / f // 1200 px in one second
            val o = run(300, look) { t -> doubleArrayOf(0.0, if (t in 3.0..4.0) w else 0.0, 0.0) }
            assertInside(o)
            val path = yawPath(o) { t -> w * (t.coerceIn(3.0, 4.0) - 3.0) }
            assertTrue("look $look: ends ${path.max()} of 1200", path.max() < 1204.0)
            assertTrue("look $look: start ${path.min()}", path.min() > -4.0)
        }
    }

    @Test fun `violent motion, rolling shutter and distortion never show an edge`() {
        val l = lens.copy(k1 = 0.08, k2 = -0.05, p1 = 0.001)
        for (look in intArrayOf(6, 15, 30)) assertInside(run(160, look, l, skew = 20_000_000L) { t ->
            doubleArrayOf(1.5 * sin(9 * t), 2.5 * sin(5 * t + 1), 1.2 * sin(13 * t)) })
    }

    /** The camera truly moves [late] after what the gyro stamps say; roll residuals must reveal it. */
    @Test fun `gyro clock offset is measured from roll`() {
        val late = 6_000_000L
        val s = StabLive(cfg())
        fun angle(t: Double) = 0.02 * sin(2 * PI * 1.7 * t) + 0.01 * sin(2 * PI * 4.1 * t + 1)
        fun rate(t: Double) = (angle(t + 1e-4) - angle(t - 1e-4)) / 2e-4
        var t = -0.05
        for (i in 0 until 240) {
            while (t < i * dt + 0.05) { s.addGyro((t * 1e9).toLong(), 0f, 0f, rate(t).toFloat()); t += 0.0025 }
            s.addFrame(i.toLong(), (i * dt * 1e9).toLong(), 0, 0)
            if (i > 0) {
                fun real(k: Int) = angle(k * dt - late * 1e-9)
                fun gyro(k: Int) = angle(k * dt - s.offsetNs * 1e-9)
                val body = (real(i) - real(i - 1)) - (gyro(i) - gyro(i - 1))
                assertTrue(s.addVision(i - 1L, i.toLong(), 0.0, 0.0, -body, 0.0))
            }
            s.next()
        }
        assertEquals(late.toDouble(), s.syncedOffsetNs()!!.toDouble(), 200_000.0)
        assertEquals(late.toDouble(), s.offsetNs.toDouble(), 300_000.0)
    }

    @Test fun `a passing object is refused`() {
        val s = StabLive(cfg())
        s.addFrame(0, 0, 0, 0); s.addFrame(1, 33_333_333, 0, 0)
        assertEquals(false, s.addVision(0, 1, 200.0, 0.0, 0.0, 0.0))
    }

    @Test fun `look-ahead follows memory`() {
        val uhd = 3840L * 2160 * 3
        assertEquals(22, StabLiveStage.lookahead(30, uhd, 8L shl 30))
        assertEquals(22, StabLiveStage.lookahead(24, uhd, 8L shl 30))
        assertEquals(30, StabLiveStage.lookahead(30, uhd / 4, 8L shl 30))
        assertEquals(22, StabLiveStage.lookahead(60, uhd, 8L shl 30))
        assertEquals(0, StabLiveStage.lookahead(30, uhd, 300L shl 20))
    }
}
