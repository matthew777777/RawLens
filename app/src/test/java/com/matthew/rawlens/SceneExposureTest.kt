// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.log2
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Learned scene-referred meter (docs/refactor/scene-ae-v2.md).
 * Parity: Kotlin features + prediction == tools/models/scene-ae (fixture written by make_dngs.py).
 * Behaviour: physical invariants the oracle encodes.
 */
class SceneExposureTest {
    private class Case(
        val values: FloatArray, val xs: FloatArray, val ys: FloatArray,
        val ev100: Double?, val sky: Double, val focus: Pair<Float, Float>?, val features: DoubleArray, val ev: Double
    )

    private fun fixture(): List<Case> {
        val bytes = requireNotNull(javaClass.getResourceAsStream("/scene-ae/parity.bin")) {
            "missing scene-ae parity fixture"
        }.readBytes()
        val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { b.get(it) }
        assertEquals("SAEP", String(magic))
        val n = b.int
        val nf = b.int
        assertEquals(SceneExposureModel.N_FEATURES, nf)
        return List(n) {
            val count = b.int
            val v = FloatArray(count) { b.float }
            val x = FloatArray(count) { b.float }
            val y = FloatArray(count) { b.float }
            val ev100 = b.double.takeIf { it.isFinite() }
            val sky = b.float.toDouble()
            val hasFocus = b.int == 1
            val fx = b.float
            val fy = b.float
            val f = DoubleArray(nf) { b.double }
            val ev = b.double
            Case(v, x, y, ev100, sky, if (hasFocus) fx to fy else null, f, ev)
        }
    }

    @Test fun featuresMatchPython() {
        for ((index, case) in fixture().withIndex()) {
            val f = SceneExposureModel.features(
                case.values, case.xs, case.ys, case.values.size, case.ev100, case.focus,
                skyProtection = case.sky
            )
            for (i in f.indices) {
                // Histogram bins may move one sample across an edge (log2 vs ln/ln2).
                val tol = if (i < SceneExposureModel.HIST_BINS) 2.0 / case.values.size else 1e-6
                assertEquals("case $index feature $i", case.features[i], f[i], tol)
            }
        }
    }

    @Test fun predictionMatchesPython() {
        for ((index, case) in fixture().withIndex()) {
            val ev = SceneExposureModel.predict(case.features)
            assertEquals("case $index", case.ev, ev, 1e-4)
        }
    }

    private fun scene(gain: Float, clipAt: Float = 1f): Triple<FloatArray, FloatArray, FloatArray> {
        // Textured grey-ish room with a brighter window band, deterministic.
        val w = 96
        val h = 72
        val v = FloatArray(w * h)
        val xs = FloatArray(w * h)
        val ys = FloatArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val i = y * w + x
            val refl = 0.18f * (1f + 0.6f * kotlin.math.sin(x * 0.37f + y * 0.21f)) *
                (if (y < 14 && x > 30 && x < 70) 6f else 1f)
            v[i] = (refl * gain).coerceAtMost(clipAt)
            xs[i] = (x + 0.5f) / w
            ys[i] = (y + 0.5f) / h
        }
        return Triple(v, xs, ys)
    }

    private fun meter(t: Triple<FloatArray, FloatArray, FloatArray>, ev100: Double?) =
        AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size, ev100 = ev100
        ).correctionEv

    @Test fun exposureChangeOfTheSameSceneIsUndone() {
        // Same indoor scene (EV100 ~8) captured 1 EV darker or brighter: the
        // correction must move by about the same amount the other way. The
        // brightest capture keeps the window band (x6) below white: once it
        // clips, the meter rightly stops protecting it (darkening cannot
        // recover clipped pixels), which is a different behaviour
        // (ToneLookTest.smallClippedSunDoesNotVetoTheLift).
        val base = meter(scene(0.125f), 8.0)
        val darker = meter(scene(0.0625f), 9.0)
        val brighter = meter(scene(0.25f), 7.0)
        assertTrue("darker $darker base $base", abs((darker - base) - 1.0) < 0.35)
        assertTrue("brighter $brighter base $base", abs((base - brighter) - 1.0) < 0.35)
    }

    @Test fun nightStaysDarkerThanDayForTheSameFrame() {
        val frame = scene(0.05f)
        val day = meter(frame, 14.0)
        val night = meter(frame, 0.0)
        assertTrue("night $night day $day", night < day - 0.5)
    }

    @Test fun captureEv100Math() {
        assertEquals(log2(1.8 * 1.8 * 100.0), CaptureExposure(100.0, 0.01, 1.8).ev100, 1e-9)
        assertEquals(CaptureExposure(100.0, 0.01, 1.8).ev100 - 1.0, CaptureExposure(200.0, 0.01, 1.8).ev100, 1e-9)
        assertEquals(null, CaptureExposure.of(null, 1L, 1.8f))
        assertEquals(CaptureExposure.DEFAULT_F_NUMBER, CaptureExposure.of(100, 10_000_000L, null)!!.fNumber, 0.0)
    }

    @Test fun nonFiniteAndNegativeSamplesStayFinite() {
        val t = scene(0.2f)
        val clean = meter(t, 8.0)
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, -0.01f, 0f)) {
            val v = t.first.copyOf()
            for (i in v.indices step 10) v[i] = bad
            val ev = meter(Triple(v, t.second, t.third), 8.0)
            assertTrue("$bad -> $ev", ev.isFinite())
            if (bad.isNaN() || bad.isInfinite()) assertEquals(clean, ev, 0.25)
        }
    }

    @Test fun hdrGainFoldsIntoEv100() {
        // analyzeHdr with gain g on cfa == analyze on cfa*g with EV100 lowered by log2 g.
        val t = scene(0.1f)
        val cfa = UnpackedRawCfa(96, 72, BayerPattern.RGGB, t.first.copyOf(), RawCrop(0, 0, 96, 72))
        val capture = CaptureExposure(100.0, 0.01, 1.8)
        val hdr = AdaptiveDevelopmentExposure.analyzeHdr(cfa, 4.0, capture = capture).correctionEv
        val scaled = UnpackedRawCfa(96, 72, BayerPattern.RGGB, FloatArray(t.first.size) { t.first[it] * 4f }, RawCrop(0, 0, 96, 72))
        val ldr = AdaptiveDevelopmentExposure.analyze(scaled, capture = CaptureExposure(400.0, 0.01, 1.8)).correctionEv
        assertEquals(ldr, hdr, 1e-9)
    }

    @Test fun tooFewSamplesGiveZero() {
        val r = AdaptiveDevelopmentExposure.analyzeSamples(FloatArray(10) { 0.1f }, FloatArray(10), FloatArray(10), 10)
        assertEquals(0.0, r.correctionEv, 0.0)
    }

    @Test fun middleGreyTargetIsAPureOffset() {
        val t = scene(0.2f)
        val base = meter(t, 8.0)
        val shifted = AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size,
            AdaptiveExposureTuning(middleGreyTarget = 0.36), 8.0
        ).correctionEv
        assertEquals(1.0, shifted - base, 1e-9)
    }

    @Test fun skyProtectionDarkensOnlyFramesWithBroadHighlights() {
        fun ev(t: Triple<FloatArray, FloatArray, FloatArray>, sky: Double) = AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size,
            AdaptiveExposureTuning(skyProtection = sky), 11.0
        ).correctionEv
        // Dim room (raw ~0.02) under a large unclipped window band (a third of
        // the frame at raw ~0.25): lifting the room pushes the window past white.
        val w = 96
        val h = 72
        val bright = Triple(
            FloatArray(w * h) { i ->
                val x = i % w; val y = i / w
                val t = 1f + 0.3f * kotlin.math.sin(x * 0.37f + y * 0.21f)
                if (y < h / 3) 0.25f * t else 0.02f * t
            },
            FloatArray(w * h) { i -> (i % w + 0.5f) / w },
            FloatArray(w * h) { i -> (i / w + 0.5f) / h }
        )
        assertTrue("strong ${ev(bright, 0.6)} vs weak ${ev(bright, 1.0)}", ev(bright, 0.6) < ev(bright, 1.0) - 0.1)
        assertEquals(0.85, AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings()).skyProtection, 1e-6)
        assertEquals(0.6, AdaptiveExposureTuning(skyProtection = 0.1).bounded().skyProtection, 0.0)
    }

    @Test fun networkIsOnByDefaultAndOffFallsBackToAverageMetering() {
        assertTrue(JpegOutputSettings().sceneMeterNetwork)
        assertTrue(AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings()).useNetwork)
        assertEquals(1.0, AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings()).nightLook, 0.0)
        val t = scene(0.2f)
        // Day frame (no night term): network off == geometric mean to middle grey.
        val off = AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size,
            AdaptiveExposureTuning(useNetwork = false), 14.0
        ).correctionEv
        var logSum = 0.0
        for (v in t.first) logSum += kotlin.math.ln(v.toDouble().coerceAtLeast(1e-6))
        val geo = logSum / t.first.size / kotlin.math.ln(2.0)
        assertEquals(log2(0.18) - geo, off, 0.05)
        val off2 = AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings(sceneMeterNetwork = false))
        assertTrue(!off2.useNetwork)
    }

    @Test fun nightLookScalesOnlyNightFrames() {
        val frame = scene(0.05f)
        fun ev(ev100: Double, look: Double, net: Boolean = true) = AdaptiveDevelopmentExposure.analyzeSamples(
            frame.first.copyOf(), frame.second.copyOf(), frame.third.copyOf(), frame.first.size,
            AdaptiveExposureTuning(nightLook = look, useNetwork = net), ev100
        ).correctionEv
        // Full night: look 0 vs 2 = 2 x NIGHT_DEPTH apart, with and without the net.
        for (net in listOf(true, false)) {
            assertEquals(2 * SceneExposureModel.NIGHT_DEPTH, ev(-4.0, 0.0, net) - ev(-4.0, 2.0, net), 1e-6)
            // Day: the slider does nothing.
            assertEquals(ev(15.0, 1.0, net), ev(15.0, 0.0, net), 1e-9)
            assertEquals(ev(15.0, 1.0, net), ev(15.0, 2.0, net), 1e-9)
        }
        assertEquals(2.0, AdaptiveExposureTuning(nightLook = 5.0).bounded().nightLook, 0.0)
        assertEquals(0f, JpegOutputSettings(sceneMeterNightLook = -1f).resolvedForPlatform().sceneMeterNightLook, 0f)
    }

    @Test fun userBiasRidesOnTopOfTheMeter() {
        // The meter undoes how the frame was captured, so the EV dial / PROGRAM
        // bias must be added after it: +1 EV bias = exactly 1 EV brighter.
        val t = scene(0.2f)
        fun ev(bias: Double) = AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size,
            AdaptiveExposureTuning(biasEv = bias), 8.0
        ).correctionEv
        assertEquals(1.0, ev(1.0) - ev(0.0), 1e-9)
        assertEquals(-2.0, ev(-2.0) - ev(0.0), 1e-9)
        assertEquals(0.7, AdaptiveExposureTuning.fromOutputSettings(JpegOutputSettings(), null, 0.7).biasEv, 0.0)
        assertEquals(0.7, HdrAdaptiveTuning(biasEv = 0.7).asTuning().biasEv, 0.0)
    }

    @Test fun shutterPriorityLiftIsCapped() {
        // A very dark frame (ISO topped out in S): the meter wants a big lift;
        // the cap holds it, the user's bias still rides on top.
        val t = scene(0.002f)
        fun ev(cap: Double, bias: Double = 0.0) = AdaptiveDevelopmentExposure.analyzeSamples(
            t.first.copyOf(), t.second.copyOf(), t.third.copyOf(), t.first.size,
            AdaptiveExposureTuning(maxLiftEv = cap, biasEv = bias), 8.0
        ).correctionEv
        val free = ev(SceneExposureModel.EV_MAX)
        assertTrue("dark frame lifts past 3 EV: $free", free > 3.0)
        assertEquals(3.0, ev(3.0), 1e-9)
        assertEquals(3.5, ev(3.0, 0.5), 1e-9)
        assertEquals(3.0, HdrAdaptiveTuning(maxLiftEv = 3.0).asTuning().maxLiftEv, 0.0)
    }

    @Test fun focusDefaultsToCentreOnlyWhenCentreWeighted() {
        assertEquals(null, AdaptiveExposureTuning().focus())
        assertEquals(0.5f to 0.5f, AdaptiveExposureTuning(centerWeight = 1f).focus())
        assertEquals(0.2f to 0.7f, AdaptiveExposureTuning(focusX = 0.2f, focusY = 0.7f).focus())
    }

    @Test fun chaseTowardSnapsBigMovesAndDampsFlap() {
        assertEquals(2f, AdaptiveDevelopmentExposure.chaseToward(0f, 2f, 0.05f), 0f)
        assertEquals(0.25f, AdaptiveDevelopmentExposure.chaseToward(0f, 0.5f, 0.05f), 1e-6f)
        assertEquals(0f, AdaptiveDevelopmentExposure.chaseToward(0f, 0.04f, 0.05f), 0f)
        assertEquals(1f, AdaptiveDevelopmentExposure.chaseToward(Float.NaN, 1f, 0.05f), 0f)
        assertEquals(1f, AdaptiveDevelopmentExposure.chaseToward(1f, Float.NaN, 0.05f), 0f)
    }
}
