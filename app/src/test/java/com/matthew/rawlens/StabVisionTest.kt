// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlin.random.Random

class StabVisionTest {
    private val header = StabSidecar.Header(
        fps = 30, encodeW = 3840, encodeH = 2160, timeOriginNs = 0L,
        sensorOrientationDeg = 90, frontFacing = false,
        focalMm = 6.0f, sensorWMm = 8.0f, sensorHMm = 6.0f,
        sensorW = 8000, sensorH = 6000,
        cropLeft = 0, cropTop = 750, cropW = 8000, cropH = 4500,
        mapperVersion = GyroCameraFrameMapper.MAPPER_VERSION,
    )
    private val f = 2880.0 // encode px
    private val rows = doubleArrayOf(360.0, 1080.0, 1800.0)

    // Smooth random texture, sampled at any sub-pixel position.
    private val noise = Array(80) { DoubleArray(600) }.also { g ->
        val r = Random(3)
        for (row in g) for (i in row.indices) row[i] = r.nextDouble()
    }
    private fun texture(x: Double, y: Double): Float {
        fun at(ix: Int, iy: Int) = noise[Math.floorMod(iy, 80)][Math.floorMod(ix, 600)]
        val sx = x / 3.0; val sy = y / 3.0
        val x0 = floor(sx).toInt(); val y0 = floor(sy).toInt()
        val fx = sx - x0; val fy = sy - y0
        val top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
        val bot = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx
        return (top * (1 - fy) + bot * fy).toFloat()
    }
    /** Strip whose content moved by (dx, dy): b(x) = a(x − d). */
    private fun strip(dx: Double, dy: Double) = FloatArray(StabVision.FW * StabVision.FH) {
        texture((it % StabVision.FW) - dx + 40, (it / StabVision.FW) - dy + 40)
    }

    @Test fun `phase correlation returns the content shift`() {
        val a = StabVision.spectrum(strip(0.0, 0.0))
        val d = StabVision.phaseCorrelate(a, StabVision.spectrum(strip(5.3, -2.4)))
        assertEquals(5.3, d[0], 0.3)
        assertEquals(-2.4, d[1], 0.3)
        assertTrue("peak ${d[2]}", d[2] > StabVision.MIN_PEAK)
    }

    @Test fun `phase correlation sign matches the calibration measurement`() {
        val w = StabVision.FW
        val h = StabVision.FH
        val prev = strip(0.0, 0.0)
        val cur = strip(3.0, 1.5)
        val g = StabCalib.GlobalShift.measure(prev, cur, w, h)
        assertNotNull(g)
        val d = StabVision.phaseCorrelate(StabVision.spectrum(prev), StabVision.spectrum(cur))
        assertEquals(g!!.dx, d[0], 0.5)
        assertEquals(g.dy, d[1], 0.5)
    }

    private fun rx(t: Double) = 0.3 * sin(2 * PI * 1.3 * t) + 0.15 * sin(2 * PI * 3.7 * t + 1)
    private fun ry(t: Double) = 0.4 * cos(2 * PI * 0.9 * t) + 0.2 * sin(2 * PI * 4.1 * t)

    private fun take(frames: Int, gyroOn: Boolean): StabSidecar.Take {
        val ts = LongArray(frames) { (it * 1e9 / 30).toLong() }
        val gyro = ArrayList<GyroSample>()
        var t = -0.2
        while (t < frames / 30.0 + 0.2) {
            gyro.add(GyroSample((t * 1e9).toLong(),
                if (gyroOn) rx(t).toFloat() else 0f, if (gyroOn) ry(t).toFloat() else 0f, 0f))
            t += 0.0025
        }
        return StabSidecar.Take(header, ts, gyro)
    }

    private fun integral(rate: (Double) -> Double, a: Double, b: Double): Double {
        var s = 0.0
        val m = 200
        for (k in 0 until m) s += rate(a + (k + 0.5) * (b - a) / m) * (b - a) / m
        return s
    }

    /** Pairs measuring the gyro's own motion (the StabCalib law) plus an extra content path [extra]. */
    private fun strips(take: StabSidecar.Take, gyroOn: Boolean, extra: (Double) -> Pair<Double, Double>): StabVision.Strips {
        val ts = take.frameTimestampsNs
        val pairs = (1 until ts.size).map { i ->
            val a = ts[i - 1] * 1e-9
            val b = ts[i] * 1e-9
            val gx = if (gyroOn) f * integral(::ry, a, b) else 0.0
            val gy = if (gyroOn) -f * integral(::rx, a, b) else 0.0
            val (ex0, ey0) = extra(a)
            val (ex1, ey1) = extra(b)
            StabVision.StripPair(i, i - 1, DoubleArray(3) { gx + ex1 - ex0 }, DoubleArray(3) { gy + ey1 - ey0 })
        }
        return StabVision.Strips(rows, pairs, 0, 640, 360)
    }

    private val bobAmp = 20.0
    private fun bob(t: Double) = 0.0 to bobAmp * sin(2 * PI * 2.0 * t)

    @Test fun `motion the gyro explains leaves no shake`() {
        val t = take(240, gyroOn = true)
        val shake = StabVision.shake(t, StabPlanner.Calibration(), strips(t, true) { 0.0 to 0.0 })!!
        assertTrue("rms ${shake.rms()}", shake.rms() < 0.5)
    }

    @Test fun `walking bob the gyro cannot see becomes the shake`() {
        val t = take(240, gyroOn = true)
        val shake = StabVision.shake(t, StabPlanner.Calibration(), strips(t, true, ::bob))!!
        val out = DoubleArray(2)
        for (i in 30 until 210) {
            val time = t.frameTimestampsNs[i]
            shake.at(time, out)
            assertEquals("frame $i", bob(time * 1e-9).second, out[1], 0.1 * bobAmp + 1.0)
            assertEquals(0.0, out[0], 0.5)
        }
    }

    @Test fun `slow deliberate drift is kept`() {
        val t = take(300, gyroOn = false)
        // 0.1 Hz, 200 px: a slow move far below the 0.8 Hz smoothing corner.
        val shake = StabVision.shake(t, StabPlanner.Calibration(), strips(t, false) { s -> 200.0 * sin(2 * PI * 0.1 * s) to 0.0 })!!
        val out = DoubleArray(2)
        for (i in 30 until 270) {
            shake.at(t.frameTimestampsNs[i], out)
            assertTrue("frame $i ${out[0]}", abs(out[0]) < 10.0)
        }
    }

    @Test fun `planner follows the picture shake`() {
        val t = take(240, gyroOn = false)
        val shake = StabVision.shake(t, StabPlanner.Calibration(), strips(t, false, ::bob))!!
        val plan = StabPlanner.plan(t, calibration = StabPlanner.Calibration(vision = shake))!!
        val still = StabPlanner.plan(t)!!
        val out = DoubleArray(2)
        var corr = 0.0
        for (i in 30 until 210) {
            plan.sourcePoint(i, 1920.0, 1080.0, out)
            val want = bob(t.frameTimestampsNs[i] * 1e-9).second
            corr += (out[1] - 1080.0) * want
            assertEquals("frame $i", want, out[1] - 1080.0, 0.3 * bobAmp + 2.0)
        }
        assertTrue("correlation $corr", corr > 0)
        still.sourcePoint(100, 1920.0, 1080.0, out)
        assertEquals(1080.0, out[1], 0.5)
    }

    @Test fun `shake rotation follows the calibration law`() {
        val s = StabVision.Shake(longArrayOf(0L, 1L), doubleArrayOf(10.0, 10.0), doubleArrayOf(-4.0, -4.0), f, f)
        val r = s.rotationAt(0L, DoubleArray(2))
        // content dx = −fx·rot_y, dy = +fy·rot_x
        assertEquals(10.0, -f * r[1], 1e-9)
        assertEquals(-4.0, f * r[0], 1e-9)
        assertEquals(0.0, r[2], 0.0)
    }
}
