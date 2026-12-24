// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class IspLookFitTest {
    private val w = 128
    private val h = 96
    private val n = w * h
    private val truth = floatArrayOf(0.72f, 0.36f, 0.03f, 0.05f, 1.08f, 0.0f, 0.04f, 0.09f, 1.01f)

    /** Smooth colour patches with hard edges, 9 EV of range. */
    private fun scene(rnd: Random): FloatArray {
        val lin = FloatArray(3 * n)
        val patch = Array(12 * 9) { FloatArray(3) { 0f }.also { p ->
            val level = 2.0.pow(-rnd.nextDouble() * 9).toFloat()
            for (c in 0..2) p[c] = level * (0.35f + 0.65f * rnd.nextFloat())
        } }
        for (y in 0 until h) for (x in 0 until w) {
            val p = patch[(y * 9 / h) * 12 + x * 12 / w]
            for (c in 0..2) lin[c * n + y * w + x] = p[c] * (0.9f + 0.2f * x / w)
        }
        return lin
    }

    private fun toScene(lin: FloatArray) = FloatArray(3 * n) { k ->
        val i = k % n; val r = k / n
        truth[3 * r] * lin[i] + truth[3 * r + 1] * lin[n + i] + truth[3 * r + 2] * lin[2 * n + i]
    }

    private fun quantized(lin: FloatArray, bend: (Float) -> Float) =
        FloatArray(lin.size) { Math.round(bend(IspCurve.encode(lin[it])) * 255f) / 255f }

    private fun quad(lin: FloatArray) = FloatArray(4 * n) { k ->
        val i = k % n
        0.5f * when (k / n) { 0 -> lin[i]; 3 -> lin[2 * n + i]; else -> lin[n + i] }
    }

    private fun medianEv(fit: IspLookFit, enc: FloatArray, scene: FloatArray): Float {
        val e = ArrayList<Float>()
        for (i in 0 until n) {
            val x = FloatArray(3) { fit.inverse(enc[it * n + i]) }
            for (r in 0..2) {
                val got = max(fit.matrix[3 * r] * x[0] + fit.matrix[3 * r + 1] * x[1] + fit.matrix[3 * r + 2] * x[2], 1e-6f)
                e += abs(ln(got / scene[r * n + i]) / ln(2f))
            }
        }
        return e.sorted()[e.size / 2]
    }

    @Test fun curveRoundTripsAndIsAValidTonemapCurve() {
        for (i in 0..100) assertEquals(i / 100f, IspCurve.decode(IspCurve.encode(i / 100f)), 1e-4f)
        for (count in intArrayOf(64, 101, 500)) {
            val p = IspCurve.points(count)
            assertEquals(0f, p[0], 0f); assertEquals(0f, p[1], 0f)
            assertEquals(1f, p[p.size - 2], 0f); assertEquals(1f, p[p.size - 1], 1e-5f)
            for (i in 2 until p.size step 2) { assertTrue(p[i] > p[i - 2]); assertTrue(p[i + 1] >= p[i - 1]) }
        }
    }

    @Test fun findsTheMatrixThroughEightBitsAndMisplacedEdges() {
        val rnd = Random(3)
        val lin = scene(rnd)
        val enc = quantized(lin) { it }
        val target = toScene(lin)
        // RAW points one sample off: patches still match, every edge is wrong. A moving object covers 8 %.
        val seen = FloatArray(3 * n) { k -> val i = k % n; val c = k / n; target[c * n + if (i % w == w - 1) i else i + 1] }
        for (y in 30 until 54) for (x in 20 until 61) for (c in 0..2) seen[c * n + y * w + x] = 0.3f
        val fit = IspLookFit(IspLookFit.SRGB_TO_ACESCG)
        assertTrue(fit.update(enc, seen, IspLookFit.weights(quad(lin), enc, w, h)))
        val error = medianEv(fit, enc, target)
        assertTrue("median $error EV", error < 0.05f)
    }

    @Test fun learnsACurveTheIspBentAway() {
        val lin = scene(Random(5))
        val enc = quantized(lin) { it.pow(0.75f) }
        val target = toScene(lin)
        val fit = IspLookFit(IspLookFit.SRGB_TO_ACESCG)
        repeat(8) { assertTrue(fit.update(enc, target, IspLookFit.weights(quad(lin), enc, w, h))) }
        val error = medianEv(fit, enc, target)
        assertTrue("median $error EV", error < 0.12f)
        for (i in 1..255) assertTrue(fit.inverse(i / 255f) >= fit.inverse((i - 1) / 255f))
    }

    @Test fun greySceneKeepsThePriorColour() {
        val lin = FloatArray(3 * n) { 2f.pow(-(it % n) * 6f / n) * 0.8f }
        val target = FloatArray(3 * n) { k -> 1.5f * lin[k % n] }
        val fit = IspLookFit(IspLookFit.SRGB_TO_ACESCG)
        val enc = quantized(lin) { it }
        assertTrue(fit.update(enc, target, IspLookFit.weights(FloatArray(4 * n) { 0.2f }, enc, w, h)))
        for (i in 0..8) assertEquals(1.5f * IspLookFit.SRGB_TO_ACESCG[i], fit.matrix[i], 0.06f)
    }

    @Test fun blackFrameKeepsTheLastFit() {
        val fit = IspLookFit(IspLookFit.IDENTITY)
        assertFalse(fit.update(FloatArray(3 * n), FloatArray(3 * n), IspLookFit.weights(FloatArray(4 * n), FloatArray(3 * n), w, h)))
        assertEquals(0, fit.fits)
    }

    @Test fun rawRestsOnlyWhenNothingHappens() {
        val duty = RawDutyCycle()
        duty.wake(0)
        assertFalse(duty.tick(4_000, true, 0.05f))
        assertEquals(1, duty.period)
        assertTrue(duty.tick(5_000, true, 0.05f))
        assertEquals(RawDutyCycle.REST_PERIOD, duty.period)
        assertFalse(duty.tick(5_033, true, 0.05f))
        assertTrue("panning wakes it", duty.tick(5_066, true, 0.5f))
        assertFalse(duty.tick(10_000, true, 0.05f))
        assertTrue(duty.tick(10_100, true, 0.05f))
        assertTrue("a consumer of every frame wakes it", duty.tick(10_133, false, 0f))
        assertFalse(duty.wake(10_140))
    }

    @Test fun theRawPictureSlowsDownOnlyWhenThePhoneIsNearlyStill() {
        val duty = RawDutyCycle()
        duty.wake(0)
        assertFalse("a gentle pan keeps the full rate", duty.tick(6_000, true, 0.15f, RawDutyCycle.SLOW_MOTION_RAD_S))
        assertTrue(duty.tick(11_000, true, 0.05f, RawDutyCycle.SLOW_MOTION_RAD_S))
        assertTrue(duty.tick(11_033, true, 0.15f, RawDutyCycle.SLOW_MOTION_RAD_S))
    }

    @Test fun anExposureStepIsTakenOffTheVeryFrameThatHasIt() {
        val e = FrameExposures(4)
        assertEquals(null, e.at(5))
        val ms = 1_000_000L
        for (i in 1..6) e.add(i * 33 * ms, if (i < 6) 10 * ms else 20 * ms, 100, if (i < 6) 100 else 200)
        val before = e.at(5 * 33 * ms)!!
        val after = e.at(6 * 33 * ms)!!
        assertEquals(1f, after.first - before.first, 1e-3f)
        assertEquals(1f, after.second - before.second, 1e-3f)
        assertEquals("unknown frame: the newest one", after, e.at(99 * 33 * ms))
        assertEquals("a longer list forgets the oldest", after, e.at(1 * 33 * ms))
    }

    /** glslangValidator, when installed, checks what the phone will compile. */
    @Test fun shadersCompile() {
        val tool = listOf("/opt/homebrew/bin/glslangValidator", "/usr/local/bin/glslangValidator", "/usr/bin/glslangValidator")
            .map { java.io.File(it) }.firstOrNull { it.canExecute() }
        org.junit.Assume.assumeTrue(tool != null)
        for (source in listOf(IspLookShader.fragment(), IspLookShader.probe())) {
            val file = java.io.File.createTempFile("isp", ".frag").apply { writeText(source); deleteOnExit() }
            val run = ProcessBuilder(tool!!.path, file.path).redirectErrorStream(true).start()
            val log = run.inputStream.bufferedReader().readText()
            assertEquals(log, 0, run.waitFor())
        }
    }
}
