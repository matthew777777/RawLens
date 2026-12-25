// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProgramAeLoopTest {
    private val limits = ExposureBalanceLimits(50, 6400, 100_000L, 66_666_666L, 33_333_333L)
    private val profile = ProgramAeProfile()

    /** Green histogram: mids at [midBin] plus 5 % highlights (lower constraint met). */
    private fun sample(green: Float, midBin: Int = 10): EttrRawSample {
        val bins = Array(4) { IntArray(256) }
        for (c in 1..2) { bins[c][midBin] = 950; bins[c][200] = 50 }
        return EttrRawSample(EttrChannelLevels(0.5f, 0.5f, 0.5f, 0.5f), bins, IntArray(4),
            intArrayOf(1000, 1000, 1000, 1000), centerWeightedGreen = green)
    }

    @Test fun targetUsesSampledExposureEvenWhenLivePairHasAdvanced() {
        val oldFrame = ProgramAeLoop()
        oldFrame.iso = 800
        oldFrame.shutterNanos = 30_000_000L
        oldFrame.onSample(sample(0.04f), profile, limits, 100, 10_000_000L, 0L)
        val control = ProgramAeLoop()
        control.onSample(sample(0.04f), profile, limits, 100, 10_000_000L, 0L)
        assertEquals(control.targetTotal, oldFrame.targetTotal, 0.0)
    }

    @Test fun startAppliesTheTargetAtOnce() {
        // Natural is the default; FIXED alone uses the legacy 16% target.
        // Cover all modes so the startup loop must honor both curve targets
        // and the highlight constraint selection, including EV compensation.
        for (mode in ProgramBrightnessTuning.entries) for (ev in listOf(0f, 0.5f)) {
            val selected = profile.copy(brightnessTuning = mode, evBias = ev)
            val frame = sample(0.04f)
            val loop = ProgramAeLoop()
            assertEquals(ProgramAeLoop.Step.START,
                loop.onSample(frame, selected, limits, 100, 10_000_000L, 0L))
            val (changed, settled) = loop.tick(1)!!
            assertTrue(changed)
            assertTrue(settled)
            val mean = frame.centerWeightedGreen.toDouble()
            val tuning = ProgramBrightnessCurve.evaluate(mode, mean, 100, 10_000_000L, selected)
            assertEquals(if (mode == ProgramBrightnessTuning.FIXED) .16 else .13, tuning.target, 1e-8)
            val gain = ProgramAgc.computeGain(
                mean, ProgramAgc.Histogram(RawProgramMeter.frameGreenBins(frame)),
                Math.pow(2.0, ev.toDouble()),
                if (mode == ProgramBrightnessTuning.HIGHLIGHTS) ProgramAgc.ConstraintMode.HIGHLIGHT
                    else ProgramAgc.ConstraintMode.NORMAL,
                tuning.target, tuning.constraintScale
            ).gain
            assertEquals("$mode EV=$ev target", 1e9 * gain, loop.targetTotal, 1.0)
            assertEquals(loop.targetTotal, loop.filteredTotal, 1e-3)
            val total = loop.iso!!.toDouble() * loop.shutterNanos!!
            assertEquals("$mode EV=$ev applied", loop.targetTotal, total, 0.01 * loop.targetTotal)
        }
    }

    private fun started(): ProgramAeLoop = ProgramAeLoop().also {
        it.onSample(sample(0.04f), profile, limits, 100, 10_000_000L, 0L)
        it.tick(1)
    }

    /** A frame at the loop's own exposure whose metered level is [ratio] x what the loop wants. */
    private fun ProgramAeLoop.meter(ratio: Double) {
        val taken = iso!!.toDouble() * shutterNanos!!
        // sample(0.04) at 1e9 settled on filteredTotal, so scale the scene from there.
        val green = (0.04 * taken / 1e9 * ratio).toFloat()
        onSample(sample(green), profile, limits, iso!!, shutterNanos!!, 0L)
    }

    @Test fun laterSamplesGlideWithoutOvershoot() {
        val loop = started()
        loop.meter(0.25)
        val target = loop.targetTotal
        var last = loop.filteredTotal
        assertTrue(target > last)
        var frames = 0
        var settled = false
        while (!settled && frames < 90) {
            settled = loop.tick(1)!!.second
            frames++
            assertTrue("frame $frames went back", loop.filteredTotal >= last)
            assertTrue("frame $frames overshot", loop.filteredTotal <= target * 1.0001)
            // No visible jump: well under half a stop per frame.
            assertTrue(ProgramExposureGlide.ev(loop.filteredTotal / last) < 0.4)
            last = loop.filteredTotal
        }
        assertTrue("settled after $frames frames", settled && frames > 5)
        assertEquals(1.0, last / target, 0.02)
    }

    @Test fun secondSampleAfterTheStartDoesNotJump() {
        val loop = started()
        val before = loop.filteredTotal
        loop.meter(0.25)
        loop.tick(1)
        assertTrue(ProgramExposureGlide.ev(loop.filteredTotal / before) < 0.2)
    }

    @Test fun retuneKeepsTheBrightness() {
        val loop = started()
        val before = loop.stillTotal
        assertTrue(loop.retune(profile.forShutterPriority(5_000_000L), limits))
        assertEquals(5_000_000L, loop.shutterNanos)
        assertEquals(1.0, loop.stillTotal / before, 0.02)
        assertTrue(!ProgramAeLoop().retune(profile, limits))
    }

    @Test fun motionShortensTheShutterAtTheSameBrightness() {
        fun run(speed: Double?): ProgramAeLoop = ProgramAeLoop().also {
            val c = ExposureQuality.Conditions(ExposureQuality.Noise(400 / 50.0 / 6000, 1.5e-5, 400), speed, 0.006, 1, false)
            it.onSample(sample(0.04f), profile, limits, 400, 10_000_000L, 0L, quality = c)
            it.tick(1)
        }
        val still = run(0.0)
        val moving = run(0.6)
        assertTrue(moving.shutterNanos!! < still.shutterNanos!!)
        assertTrue(moving.shutterShortened)
        assertEquals(1.0, moving.stillTotal / still.stillTotal, 0.03)
    }

    private fun quality(speed: Double?) =
        ExposureQuality.Conditions(ExposureQuality.Noise(400 / 50.0 / 6000, 1.5e-5, 400), speed, 0.006, 1, false)

    /** sample(0.04) taken with [gain] x the light: histogram and mean move together and clip at white. */
    private fun exposed(gain: Double): EttrRawSample {
        val dark = sample(0.04f)
        val bins = Array(4) { IntArray(256) }
        for (c in 1..2) for (b in 0..255) {
            val n = dark.bins[c][b]
            if (n > 0) bins[c][((b + 0.5) * gain).toInt().coerceAtMost(255)] += n
        }
        val green = ProgramAgc.meteredY(0.04, ProgramAgc.Histogram(RawProgramMeter.frameGreenBins(dark)), gain)
        return EttrRawSample(dark.levels, bins, IntArray(4), intArrayOf(1000, 1000, 1000, 1000),
            centerWeightedGreen = green.toFloat())
    }

    /** Meters the frame the live pair would give of one constant scene, then runs [frames] frames. */
    private fun ProgramAeLoop.steady(speed: Double?, frames: Int = 8, flicker: Long = 0L, onFrame: (Long, Long) -> Unit = { _, _ -> }) {
        val total = iso!!.toDouble() * shutterNanos!!
        onSample(exposed(total / (400.0 * 10_000_000)), profile, limits, iso!!, shutterNanos!!, flicker,
            quality = quality(speed))
        repeat(frames) { val before = shutterNanos!!; tick(1); onFrame(before, shutterNanos!!) }
    }

    private fun startedStill() = ProgramAeLoop().also {
        it.onSample(sample(0.04f), profile, limits, 400, 10_000_000L, 0L, quality = quality(0.0))
        it.tick(1)
    }

    @Test fun oneMovingReadingLeavesTheShutterAlone() {
        val loop = startedStill()
        val shutter = loop.shutterNanos!!
        repeat(6) { loop.steady(if (it % 2 == 0) 0.6 else 0.0) }
        assertTrue(ExposureQuality.shutterEv(shutter, loop.shutterNanos!!) < 0.3)
    }

    @Test fun theShutterGlidesAndTheTotalStays() {
        val loop = startedStill()
        val shutter = loop.shutterNanos!!
        val total = loop.stillTotal
        repeat(12) { loop.steady(0.6) { a, b ->
            assertTrue("$a -> $b", ExposureQuality.shutterEv(a, b) <= ProgramAeLoop.SHUTTER_SLEW_EV + 0.01)
            assertEquals(1.0, loop.stillTotal / total, 0.05)
        } }
        assertTrue(loop.shutterNanos!! < shutter / 2)
        assertTrue(loop.settled)
    }

    /** The log of 2026-12-24: the handheld limit swung between 1/15 and 1/71 s with every tremor. */
    @Test fun aTremblingHandNeverMovesTheBrightness() {
        // Scene levels from sensor-limited darkness to room light, at ISO 400 and 10 ms.
        for (green in listOf(0.0005f, 0.002f, 0.01f, 0.04f)) {
            fun limits(shaking: Boolean) = if (!shaking) limits else limits.copy(
                shutterMaxNanos = 14_000_000L, shutterStartNanos = 7_000_000L, darkShutterNanos = 66_666_666L)
            val loop = ProgramAeLoop()
            loop.onSample(sample(green), profile, limits(false), 400, 10_000_000L, 0L)
            loop.tick(1)
            fun meter(shaking: Boolean) {
                val taken = loop.iso!!.toDouble() * loop.shutterNanos!!
                loop.onSample(sample((green * taken / 4e9).toFloat()), profile, limits(shaking), loop.iso!!, loop.shutterNanos!!, 0L)
            }
            repeat(15) { meter(false); repeat(8) { loop.tick(1) } }
            val total = loop.stillTotal
            repeat(40) { reading ->
                meter(reading % 3 == 0)
                repeat(4) {
                    val before = loop.shutterNanos!!
                    loop.tick(1)
                    assertTrue("$green: $before -> ${loop.shutterNanos}",
                        ExposureQuality.shutterEv(before, loop.shutterNanos!!) <= ProgramAeLoop.SHUTTER_SLEW_EV + 0.02)
                    assertEquals("$green", 1.0, loop.stillTotal / total, 0.05)
                    assertEquals("$green: no digital gain in place of light", 1f, loop.digitalGain, 0.03f)
                }
            }
        }
    }

    @Test fun aMeasuredStillSceneKeepsTheLongShutterInAShakyHand() {
        val shaking = limits.copy(shutterMaxNanos = 14_000_000L, shutterStartNanos = 7_000_000L, darkShutterNanos = 66_666_666L)
        fun run(l: ExposureBalanceLimits, speed: Double?) = ProgramAeLoop().also {
            it.onSample(sample(0.01f), profile, l, 400, 10_000_000L, 10_000_000L, quality = quality(speed))
            it.tick(1)
        }
        val loop = run(shaking, 0.0)
        assertEquals(60_000_000L, loop.shutterNanos)
        assertTrue(!loop.shutterShortened)
        assertTrue(run(shaking, 0.6).shutterNanos!! <= 10_000_000L)
        assertTrue(run(shaking, null).shutterNanos!! <= 14_000_000L)
    }

    @Test fun aLampReadingThatDropsOutDoesNotMoveTheShutter() {
        val loop = startedStill()
        val shutter = loop.shutterNanos!!
        repeat(10) { loop.steady(0.0, flicker = if (it % 3 == 0) 8_333_333L else 0L) }
        assertTrue(ExposureQuality.shutterEv(shutter, loop.shutterNanos!!) < 0.01)
    }

    @Test fun smartExposureSurvivesSaving() {
        val off = profile.copy(smartExposure = false)
        assertEquals(off, ProgramAeProfile.fromJson(off.toJson()))
        // Profiles saved before the switch existed get it on.
        assertTrue(ProgramAeProfile.fromJson("{\"balance\":0.5}").smartExposure)
    }

    @Test fun resetRestartsAndClearDropsThePair() {
        val loop = ProgramAeLoop()
        loop.onSample(sample(0.04f), profile, limits, 100, 10_000_000L, 0L)
        loop.tick(1)
        loop.resetLoop()
        assertNull(loop.targetIso)
        assertNull(loop.tick(1))
        assertEquals(ProgramAeLoop.Step.START,
            loop.onSample(sample(0.04f), profile, limits, 100, 10_000_000L, 0L))
        loop.clearLivePair()
        assertNull(loop.iso)
    }

    @Test fun noExposureMeansNoStep() {
        assertNull(ProgramAeLoop().onSample(sample(0.1f), profile, limits, 0, 0L, 0L))
    }
}
