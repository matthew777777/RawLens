// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.pow
import kotlin.math.sin
import org.junit.Assert.*
import org.junit.Test

class LtmTest {
    private val w = 640
    private val h = 480
    private fun grey(ev: Double): Float = (0.18 * 2.0.pow(ev)).toFloat()
    private fun light(ev: Double): Float = Ltm.light(grey(ev))

    /** A 6 EV edge with fine texture, the scene of tools/color/ltm/fixture.py. */
    private fun edge(x: Int, y: Int): Float = grey(
        (if (x + .2 * y < 330) -4.2 + y / 400.0 else 2.6 - y / 900.0) + .2 * sin(x * .9) * sin(y * .7))
    private val edgeGrid by lazy { Ltm.reduce(w, h, ::edge) }

    private fun gain(f: Ltm.Field, x: Int, y: Int, l: Float) = Ltm.gainAt(f, x, y, l)
    private fun gainAt(f: Ltm.Field, x: Int, y: Int) = gain(f, x, y, Ltm.light(edge(x, y)))

    @Test fun matchesThePythonReference() {
        // python tools/color/ltm/fixture.py
        val points = listOf(20 to 20, 250 to 300, 270 to 300, 280 to 300, 600 to 100)
        val expected = mapOf(
            PhotoToneMapper.AGX to floatArrayOf(-3.70f, 1.68f, .2442f, .1703f, -.4616f, -.4708f, -.5641f),
            PhotoToneMapper.SIGMOID to floatArrayOf(-2.86f, 1.94f, 1.2926f, .9422f, -.5446f, -.5552f, -.6627f),
            PhotoToneMapper.ACES_2 to floatArrayOf(-2.24f, 3.45f, 1.5153f, 1.1152f, 0f, 0f, 0f),
            PhotoToneMapper.OPENDRT to floatArrayOf(-3.23f, 3.17f, .9261f, .6645f, 0f, 0f, 0f))
        for ((mapper, v) in expected) {
            val window = Ltm.window(mapper)
            assertEquals("$mapper low", v[0], window.low, .021f)
            assertEquals("$mapper high", v[1], window.high, .031f)
            val f = Ltm.solve(edgeGrid, window, LtmSettings(strength = Ltm.autoStrength(mapper)))
            // The twin bins like the shader: 1/64 EV for the base, sqrt-spaced for the noise.
            assertEquals(-4.1669f, f.sceneLow, .009f)
            assertEquals(2.5919f, f.sceneHigh, .009f)
            assertEquals(.0282f, f.noise, .0015f)
            points.forEachIndexed { i, (x, y) -> assertEquals("$mapper $x,$y", v[i + 2], gainAt(f, x, y), .02f) }
        }
    }

    @Test fun noHaloBesideAStrongEdge() {
        val f = Ltm.solve(Ltm.reduce(w, h) { x, _ -> grey(if (x < w / 2) -4.0 else 2.0) }, Ltm.window(PhotoToneMapper.SIGMOID))
        assertTrue(f.active)
        for ((range, ev) in listOf((0 until w / 2 - 2) to -4.0, (w / 2 + 2 until w) to 2.0)) {
            val gains = range.map { gain(f, it, h / 2, light(ev)) }
            assertTrue("halo ${gains.max() - gains.min()} EV", gains.max() - gains.min() < .1f)
        }
    }

    @Test fun curveIsMonotoneAndNeverFlat() {
        for (mapper in PhotoToneMapper.entries) {
            val f = Ltm.solve(edgeGrid, Ltm.window(mapper))
            var last = Float.NEGATIVE_INFINITY
            for (i in -1400..1000) {
                val x = i / 100f
                val y = x + Ltm.gainEv(f, x, x)
                // The contract of the curve holds inside the measured scene range.
                assertTrue("$mapper at $x", y > last + if (x in f.sceneLow..f.sceneHigh) .0035f else 0f)
                last = y
            }
        }
    }

    @Test fun textureIsKeptAwayFromEdges() {
        val f = Ltm.solve(edgeGrid, Ltm.window(PhotoToneMapper.SIGMOID))
        // Neighbours with different texture in a flat area: same gain.
        val gains = (40..60).map { gainAt(f, it, 100) }
        assertTrue(gains.max() - gains.min() < .02f)
    }

    @Test fun textureBesideAStrongEdgeIsKept() {
        // A 6 EV step with fine texture on both sides: the gain must not follow the texture on either side,
        // right up to the edge (the guided filter it replaced kept 59 % of the dark side's texture here).
        val tex = { x: Int, y: Int -> .15 * sin(x * .9) * sin(y * .7) }
        val f = Ltm.solve(Ltm.reduce(w, h) { x, y -> grey((if (x < w / 2) -4.0 else 2.0) + tex(x, y)) },
            Ltm.window(PhotoToneMapper.SIGMOID))
        assertTrue(f.active)
        for (range in listOf(w / 2 - 24 until w / 2 - 2, w / 2 + 2 until w / 2 + 24)) {
            var se = 0.0; var st = 0.0
            for (x in range) for (y in 200..280) {
                val l = light((if (x < w / 2) -4.0 else 2.0) + tex(x, y))
                val g = gain(f, x, y, l)
                val g0 = gain(f, x, y, light(if (x < w / 2) -4.0 else 2.0))
                se += (g - g0) * (g - g0); st += tex(x, y) * tex(x, y)
            }
            // gain change per texture EV, rms: 0 = all texture kept
            assertTrue("texture loss ${kotlin.math.sqrt(se / st)} at $range", kotlin.math.sqrt(se / st) < .05)
        }
    }

    @Test fun aSceneTheMapperCanShowIsUntouched() {
        val grid = Ltm.reduce(w, h) { x, _ -> grey(-2.0 + 3.5 * x / w) }
        for (mapper in PhotoToneMapper.entries) {
            val f = Ltm.solve(grid, Ltm.window(mapper))
            if (mapper == PhotoToneMapper.ACES_2 || mapper == PhotoToneMapper.OPENDRT || mapper == PhotoToneMapper.SIGMOID)
                assertFalse("$mapper", f.active)
            assertEquals(0f, gain(f, 5, 5, light(-2.0)), 0f)
        }
    }

    @Test fun nightAndStrengthSwitchItOff() {
        val window = Ltm.window(PhotoToneMapper.SIGMOID)
        val night = Ltm.solve(edgeGrid, window, night = 1f)
        assertEquals(0f, night.shadow, 0f)
        assertEquals(0f, gainAt(night, 20, 20), 0f)
        assertTrue("highlights still held at night", night.highlight > 0f)
        assertFalse(Ltm.solve(edgeGrid, window, LtmSettings(strength = 0f)).active)
    }

    @Test fun noisyShadowsAreLiftedLess() {
        val w = 2048; val h = 1536      // 16 px cells, 1 px boxes
        val random = java.util.Random(1)
        val clean = { x: Int -> if (x < w / 2) -4.5 else 1.0 }
        val noisy = FloatArray(w * h) { grey(clean(it % w) + .5 * random.nextGaussian()) }
        val window = Ltm.window(PhotoToneMapper.SIGMOID)
        val a = Ltm.solve(Ltm.reduce(w, h) { x, _ -> grey(clean(x)) }, window)
        val b = Ltm.solve(Ltm.reduce(w, h) { x, y -> noisy[y * w + x] }, window)
        // A low quartile of 16-tap cells reads a little under the true 0.5.
        assertTrue("measured sigma ${b.noise}", b.noise in .40f..0.50f)
        assertTrue("${b.maxLift} < ${a.maxLift}", b.maxLift < .6f * a.maxLift)
    }

    @Test fun badPixelsStayFinite() {
        assertTrue(Ltm.light(Float.NaN, 1f, 1f).isFinite())
        assertTrue(Ltm.light(-1f, -1f, -1f).isFinite())
        val f = Ltm.solve(Ltm.reduce(w, h) { x, _ -> if (x % 7 == 0) Float.NaN else -1f }, Ltm.window(PhotoToneMapper.SIGMOID))
        assertTrue(gain(f, 10, 10, Ltm.light(0f, 0f, 0f)).isFinite())
        assertTrue(f.maxLift <= 2f)
    }

    @Test fun localContrastDoesNotFollowStrength() {
        val window = Ltm.window(PhotoToneMapper.SIGMOID)
        for (s in floatArrayOf(0f, .5f, 1f)) {
            assertEquals(0f, Ltm.solve(edgeGrid, window, LtmSettings(strength = s)).contrast, 0f)
            assertEquals(.3f, Ltm.solve(edgeGrid, window, LtmSettings(strength = s, localContrast = .3f)).contrast, 1e-6f)
        }
    }

    @Test fun viewfinderNoiseMatchesThePhoto() {
        // Photo noise on 1 px boxes of a frame, predicted from its own 'quads' = the same pixels.
        val w = 2040; val h = 1530
        val random = java.util.Random(2)
        val lum = FloatArray(w * h) { grey(-3.0 + 3.0 * (it % w) / w + .3 * random.nextGaussian()) }
        val photo = Ltm.solve(Ltm.reduce(w, h) { x, y -> lum[y * w + x] }, Ltm.window(PhotoToneMapper.SIGMOID)).noise
        val vf = Ltm.quadNoise(w, h) { x, y -> lum[y * w + x] } / Ltm.VF_NOISE_RATIO
        assertEquals(photo, vf, .1f * photo)
    }

    @Test fun curveEasesTowardANewFrame() {
        val window = Ltm.window(PhotoToneMapper.SIGMOID)
        val dark = Ltm.solve(edgeGrid, window)
        val flat = Ltm.solve(Ltm.reduce(w, h) { _, _ -> grey(0.0) }, window)
        val eased = Ltm.solve(Ltm.reduce(w, h) { _, _ -> grey(0.0) }, window, previous = dark, blend = .25f)
        assertEquals(dark.maxLift * .75f + flat.maxLift * .25f, eased.maxLift, 1e-5f)
    }

    @Test fun solveTime() {
        val window = Ltm.window(PhotoToneMapper.SIGMOID)
        val n = 128 * 96
        val big = Ltm.Grid(128, 96, 32, FloatArray(n) { -4f + (it % 128) / 20f }, FloatArray(n) { .05f })
        for (i in 0 until n) big.splat(i, big.mean[i], 1f)
        var best = Long.MAX_VALUE
        repeat(60) { val t = System.nanoTime(); Ltm.solve(big, window); best = minOf(best, System.nanoTime() - t) }
        println("LTM solve on a 128x96 grid, one JVM thread: ${"%.2f".format(best / 1e6)} ms best of 60")
        assertTrue(abs(best) > 0)
    }
}
