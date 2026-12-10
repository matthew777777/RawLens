// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class NightMotionMeterTest {
    private val sec = 1_000_000_000L
    private val cell = 31.25

    /** Smooth random texture (sum of blobs) sampled at (x - sx, y - sy), plus noise. */
    private fun texture(shift: (Int, Int) -> Pair<Double, Double>, noise: Double, seed: Int, w: Int = 128, h: Int = 96): FloatArray {
        val r = Random(7)
        val blobs = List(500) { doubleArrayOf(r.nextDouble(-20.0, w + 20.0), r.nextDouble(-20.0, h + 20.0), r.nextDouble(1.5, 4.0), r.nextDouble(-1.0, 1.0)) }
        val n = Random(seed)
        return FloatArray(w * h) { i ->
            val x = i % w; val y = i / w
            val (sx, sy) = shift(x, y)
            var v = 10.0
            for (b in blobs) {
                val dx = x - sx - b[0]; val dy = y - sy - b[1]
                v += b[3] * 3 * kotlin.math.exp(-(dx * dx + dy * dy) / (2 * b[2] * b[2]))
            }
            (v + n.nextGaussian() * noise).toFloat()
        }
    }
    private fun Random.nextGaussian(): Double {
        val u = nextDouble(1e-12, 1.0); val v = nextDouble()
        return kotlin.math.sqrt(-2 * kotlin.math.ln(u)) * kotlin.math.cos(2 * Math.PI * v)
    }

    private fun grid(v: FloatArray, t: Long) = NightMotionMeter.Grid(128, 96, cell, v, t)

    @Test fun staticNoisySceneReadsAsNoMotion() {
        // Noise only between frames: the Cramer-Rao term removes it (no fake motion on a tripod).
        val a = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.05, 1), 0L)
        val b = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.05, 2), sec / 15)
        val f = NightMotionMeter.flow(a, b)!!
        assertTrue("bins ${f.bins}", f.bins >= 100)
        assertEquals(0.0, f.weightedCells, 0.05)
    }

    @Test fun darkStaticSceneReadsAsNoMotion() {
        // High viewfinder noise: few bins clear the mask and each is noisy. Their
        // rectified noise used to read as 0.1-0.2 cells (0.02-0.04 rad/s, a 1/7 s cap).
        for (noise in listOf(0.2, 0.4)) for (s in 0 until 6) {
            val a = grid(texture({ _, _ -> 0.0 to 0.0 }, noise, 10 + s), 0L)
            val b = grid(texture({ _, _ -> 0.0 to 0.0 }, noise, 50 + s), sec / 15)
            val f = NightMotionMeter.flow(a, b) ?: continue
            assertTrue("noise $noise seed $s: ${f.weightedCells} cells (camera ${f.cameraCells}) over ${f.bins} bins", f.weightedCells < 0.03)
        }
    }

    @Test fun smallPanIsMeasuredWithoutTheNoiseBias() {
        val a = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.05, 1), 0L)
        val b = grid(texture({ _, _ -> 0.5 to 0.0 }, 0.05, 2), sec / 15)
        assertEquals(0.5, NightMotionMeter.flow(a, b)!!.weightedCells, 0.06)
    }

    @Test fun movingSubjectOnAStillBackgroundIsMeasured() {
        val moved: (Int, Int) -> Pair<Double, Double> = { x, y -> if (x in 44..84 && y in 30..66) 1.5 to 0.0 else 0.0 to 0.0 }
        val a = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.05, 1), 0L)
        val b = grid(texture(moved, 0.05, 3), sec / 15)
        assertTrue(NightMotionMeter.flow(a, b)!!.weightedCells > 0.2)
    }

    @Test fun panIsMeasuredOnEveryBin() {
        val a = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.05, 1), 0L)
        val b = grid(texture({ _, _ -> 1.5 to 1.0 }, 0.05, 2), sec / 15)
        val f = NightMotionMeter.flow(a, b)!!
        assertEquals(kotlin.math.hypot(1.5, 1.0), f.weightedCells, 0.35)
    }

    @Test fun faceBinsWeighMore() {
        // Only the top-left corner moves; a face there must raise the weighted speed.
        val moved: (Int, Int) -> Pair<Double, Double> = { x, y -> if (x < 40 && y < 30) 2.0 to 0.0 else 0.0 to 0.0 }
        val a = grid(texture({ _, _ -> 0.0 to 0.0 }, 0.02, 1), 0L)
        val b = grid(texture(moved, 0.02, 2), sec / 15)
        val plain = NightMotionMeter.flow(a, b)!!.weightedCells
        val face = NightMotionMeter.flow(a, b, listOf(NightMotionMeter.Face(0.05, 0.05, 0.25, 0.25)))!!.weightedCells
        assertTrue("plain $plain face $face", face > plain * 2)
    }

    @Test fun pureNoiseIsMasked() {
        val r = Random(3)
        val a = grid(FloatArray(128 * 96) { r.nextFloat() }, 0L)
        val b = grid(FloatArray(128 * 96) { r.nextFloat() }, sec / 15)
        val f = NightMotionMeter.flow(a, b)
        assertTrue(f == null || f.bins <= 10)
    }

    @Test fun mixturePredictorFollowsEq5() {
        val q = NightMotionMeter.referenceQuantile(3)
        assertEquals(1 - Math.cbrt(0.1), q, 1e-12)
        // Constant speed: v_min is that speed.
        assertEquals(0.03, NightMotionMeter.futureMinSpeed(List(10) { 0.03 }), 1e-3)
        // Mostly still with bursts of motion: v_min sits with the still cluster.
        val mixed = listOf(0.01, 0.012, 0.011, 0.2, 0.01, 0.013, 0.25, 0.011, 0.012, 0.01)
        assertTrue(NightMotionMeter.futureMinSpeed(mixed) < 0.05)
        assertEquals(0.0, NightMotionMeter.futureMinSpeed(List(10) { 0.0 }), 0.0)
    }

    @Test fun historyIsTenPairsAndGyroCoversTremor() {
        val m = NightMotionMeter()
        assertNull(m.capNanos(0L, 1.0))
        var t = 0L
        repeat(30) { m.onFrame(t, null, 0.03f, ois = false, focalPx = 3000.0); t += sec / 15 }
        assertEquals(0.03, m.predictedRadPerSec(t)!!, 1e-3)
        assertEquals(0.006 / 0.03 * 1e9, m.capNanos(t, 1.0)!!.toDouble(), 2e5)
        // Older than 10 pairs is forgotten.
        repeat(10) { m.onFrame(t, null, 0.005f, ois = false, focalPx = 3000.0); t += sec / 15 }
        assertEquals(Long.MAX_VALUE, m.capNanos(t, 1.0))
        // Stale history (preview stopped) gives no prediction.
        assertNull(m.predictedRadPerSec(t + 5 * sec))
        // OIS halves the gyro part.
        val ois = NightMotionMeter()
        ois.onFrame(sec, null, 0.03f, ois = true, focalPx = 3000.0)
        assertEquals(0.015, ois.predictedRadPerSec(sec)!!, 1e-3)
    }

    @Test fun gridReadsGreenSitesOfRaw16() {
        val w = 512; val h = 384
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w) {
            val green = (x + y) % 2 == 1
            buf.putShort((y * w + x) * 2, (if (green) 164 else 4000).toShort())
        }
        val g = NightMotionMeter.grid(buf, w * 2, 2, w, h, 0, 64f, 5L)
        assertNotNull(g)
        assertEquals(128, g!!.w)
        assertEquals(96, g.h)
        assertTrue(g.v.all { kotlin.math.abs(it - 10f) < 1e-4 })
        assertNull(NightMotionMeter.grid(buf, w * 2, 1, w, h, 0, 64f, 5L))
    }
}
