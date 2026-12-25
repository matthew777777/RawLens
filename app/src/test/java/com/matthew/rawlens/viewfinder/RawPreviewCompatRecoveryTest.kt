// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.HardwareBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RawPreviewCompatRecoveryTest {
    // Regression: on Samsung the repeating RAW stream delivers zero buffers
    // under the PREVIEW + STILL_CAPTURE plan with a forced 30 fps range, and
    // request-level recovery retries forever without effect. A stillborn
    // stream must escalate once to a compat session rebuild instead.
    @Test
    fun stillbornStreamEscalatesAfterOneRequestRecovery() {
        assertTrue(SessionRecoveryPolicy.shouldEscalateRawPreviewToCompatSession(
            failures = 1, deliveredImages = 0, compatMode = false
        ))
    }

    @Test
    fun firstStarvationStaysRequestLevel() {
        // One request-level retry is cheap prudence against slow HAL startup
        // (long exposures legitimately delay the first buffer for seconds).
        assertFalse(SessionRecoveryPolicy.shouldEscalateRawPreviewToCompatSession(
            failures = 0, deliveredImages = 0, compatMode = false
        ))
    }

    @Test
    fun flowingStreamNeverEscalates() {
        // Buffers arriving means the session is fine: starvation is a
        // viewfinder/rendering problem, not a session problem.
        assertFalse(SessionRecoveryPolicy.shouldEscalateRawPreviewToCompatSession(
            failures = 4, deliveredImages = 12, compatMode = false
        ))
    }

    @Test
    fun escalationFiresAtMostOnce() {
        assertFalse(SessionRecoveryPolicy.shouldEscalateRawPreviewToCompatSession(
            failures = 3, deliveredImages = 0, compatMode = true
        ))
    }

    // Regression: on vivo X300 Ultra the compat session configures fine and
    // then delivers zero RAW buffers (silent combo rejection). Request
    // toggles cannot revive it; the session ladder must advance to degraded
    // combos instead of parking on a black viewfinder.
    @Test
    fun stillbornInCompatAdvancesLadder() {
        assertTrue(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 1, deliveredImages = 0, compatMode = true,
            altRouteAvailable = false, comboIndex = 0, comboCount = 3
        ))
    }

    @Test
    fun stillbornFirstStarvationStaysRequestLevel() {
        // Same cheap prudence as the compat escalation: one request-level
        // retry before paying for a session rebuild.
        assertFalse(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 0, deliveredImages = 0, compatMode = true,
            altRouteAvailable = false, comboIndex = 0, comboCount = 3
        ))
    }

    @Test
    fun stillbornFlowingStreamNeverAdvances() {
        // Buffers arriving means the session is fine: starvation is a
        // viewfinder/rendering problem, not a session problem.
        assertFalse(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 4, deliveredImages = 12, compatMode = true,
            altRouteAvailable = false, comboIndex = 0, comboCount = 3
        ))
    }

    @Test
    fun stillbornPreCompatEscalationOwnsRecovery() {
        // Before compat mode the compat rebuild owns stillborn recovery;
        // the ladder only runs once that rebuild also delivers nothing.
        assertFalse(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 3, deliveredImages = 0, compatMode = false,
            altRouteAvailable = false, comboIndex = 0, comboCount = 3
        ))
    }

    @Test
    fun stillbornExhaustedLadderStaysTerminal() {
        assertFalse(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 3, deliveredImages = 0, compatMode = true,
            altRouteAvailable = false, comboIndex = 2, comboCount = 3
        ))
    }

    @Test
    fun stillbornAltRouteAvailableAdvancesPastLastCombo() {
        // The direct-physical route is a ladder step of its own: with no
        // combos left but an untried route, recovery still advances.
        assertTrue(SessionRecoveryPolicy.shouldAdvanceStillbornSessionLadder(
            failures = 2, deliveredImages = 0, compatMode = true,
            altRouteAvailable = true, comboIndex = 2, comboCount = 3
        ))
    }

    // Regression: on MT6878 the RAW reader trial with GPU-sampled usage
    // configures fine and then delivers zero buffers. A stillborn trial
    // must disarm once (rebuild without GPU usage) before the compat
    // escalation spends the plan axis on a usage problem.
    @Test
    fun stillbornGpuTrialDisarmsAfterOneRequestRecovery() {
        assertTrue(SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(
            failures = 1, deliveredImages = 0, trialArmed = true
        ))
    }

    @Test
    fun gpuTrialFirstStarvationStaysRequestLevel() {
        // Same cheap prudence as the other stillborn rungs: one
        // request-level retry before paying for a session rebuild.
        assertFalse(SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(
            failures = 0, deliveredImages = 0, trialArmed = true
        ))
    }

    @Test
    fun gpuTrialFlowingStreamNeverDisarms() {
        // Buffers arriving means the trial allocation works on this HAL:
        // starvation is a viewfinder/rendering problem, not a usage problem.
        assertFalse(SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(
            failures = 4, deliveredImages = 12, trialArmed = true
        ))
    }

    @Test
    fun gpuTrialDisarmFiresAtMostOnce() {
        // Once disarmed the rung is spent: a stillborn disarmed session is
        // the compat escalation's (then the ladder's), never a re-disarm.
        assertFalse(SessionRecoveryPolicy.shouldDisarmVfGpuReaderTrial(
            failures = 3, deliveredImages = 0, trialArmed = false
        ))
    }

    // Regression: fresh Motorola Signature cam 2 persisted the ISP preview
    // verdict (16 fps probe), then the FULL combo delivered zero RAW buffers
    // forever (buffered 0/12, ZSL warming) because per-rebuild resets never
    // reached a terminal rung. The verdict must be refused after disarm/compat.
    @Test
    fun previewRemedyRefusedAfterOneRequestRecovery() {
        assertTrue(SessionRecoveryPolicy.shouldRefusePreviewRemedy(
            failures = 1, deliveredImages = 0, previewVerdictNeeded = true
        ))
    }

    @Test
    fun previewRemedyFirstStarvationStaysRequestLevel() {
        assertFalse(SessionRecoveryPolicy.shouldRefusePreviewRemedy(
            failures = 0, deliveredImages = 0, previewVerdictNeeded = true
        ))
    }

    @Test
    fun previewRemedyFlowingStreamNeverRefused() {
        assertFalse(SessionRecoveryPolicy.shouldRefusePreviewRemedy(
            failures = 3, deliveredImages = 12, previewVerdictNeeded = true
        ))
    }

    @Test
    fun previewRemedyWithoutVerdictNeverRefused() {
        // RAW-only stillborns keep their existing GPU/compat/ladder rungs.
        assertFalse(SessionRecoveryPolicy.shouldRefusePreviewRemedy(
            failures = 3, deliveredImages = 0, previewVerdictNeeded = false
        ))
    }

    @Test
    fun gpuReaderProbeMatchesTrialUsagePlusCameraWrite() {
        // The pre-flight must probe exactly what the trial reader requests
        // (plus the HAL's producer bit): a looser superset risks false
        // refusals that wrongly disarm a working trial.
        assertEquals(
            HardwareBuffer.USAGE_CPU_READ_OFTEN or
                HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
                SessionRecoveryPolicy.GRALLOC_USAGE_HW_CAMERA_WRITE,
            SessionRecoveryPolicy.gpuReaderProbeUsage()
        )
    }

    @Test fun onlyAGpuReaderThatNeverDeliveredIsRejectedAndOnce() {
        val limit = SessionRecoveryPolicy.GPU_READER_CAPTURE_FAILURES
        assertEquals(listOf(limit), (1..limit * 3).filter { SessionRecoveryPolicy.shouldRejectFailingGpuReader(it, 0, 0, true) })
        assertEquals(false, SessionRecoveryPolicy.shouldRejectFailingGpuReader(limit, 1, 0, true))
        assertEquals(false, SessionRecoveryPolicy.shouldRejectFailingGpuReader(limit, 0, 1, true))
        assertEquals(false, SessionRecoveryPolicy.shouldRejectFailingGpuReader(limit, 0, 0, false))
    }

    @Test fun dataReaderProbeAsksForTheReadersUsagePlusTheCamera() {
        assertEquals(0x1000003L, SessionRecoveryPolicy.DATA_READER_USAGE)
        assertEquals(0x1020003L, SessionRecoveryPolicy.dataReaderProbeUsage())
    }

    /** OnePlus Nord CE 2 Lite: one image, then nothing, in every RAW-only session. */
    @Test
    fun rawOnlyStreamThatStopsAtOnceTriesAPreview() {
        fun wants(failures: Int = 1, images: Int = 1, preview: Boolean = false, offered: Boolean = true, tried: Boolean = false) =
            SessionRecoveryPolicy.shouldTryPreviewForStalledRaw(failures, images, preview, offered, tried)
        assertTrue(wants())
        assertFalse("one cheap retry first", wants(failures = 0))
        assertFalse("no image at all is the ladder's case", wants(images = 0))
        assertFalse("a stream that ran for a while is another fault", wants(images = 30))
        assertFalse(wants(preview = true))
        assertFalse(wants(offered = false))
        assertFalse("once per lens", wants(tried = true))
    }

    @Test fun `a camera that dies with a deep reader gets fewer buffers`() {
        assertEquals(22, SessionRecoveryPolicy.smallerReader(30, 0))
        assertEquals(16, SessionRecoveryPolicy.smallerReader(22, 0))
        assertEquals("16 always worked: something else is wrong", null, SessionRecoveryPolicy.smallerReader(16, 0))
        assertEquals("it streamed: not the depth", null, SessionRecoveryPolicy.smallerReader(30, 200))
    }

    @Test fun `a photo keeps the viewfinder's frame rate only when its exposure fits`() {
        fun keeps(auto: Boolean, ns: Long, key: Boolean = true, noHalAe: Boolean = false) =
            SessionRecoveryPolicy.stillKeepsPreviewFps(key, auto, ns, 30, noHalAe)
        assertTrue(keeps(false, 85_614L))
        assertTrue(keeps(false, 33_333_333L))
        assertFalse(keeps(false, 66_666_666L))
        assertTrue("no auto exposure: any shutter time", keeps(false, 66_666_666L, noHalAe = true))
        assertTrue(keeps(true, 10_000_000L))
        assertFalse("metering is at its limit: the photo may want longer", keeps(true, 33_333_333L))
        assertFalse(keeps(false, 85_614L, key = false))
        assertFalse(keeps(true, 0L))
        assertTrue("auto exposure already slows the viewfinder down",
            SessionRecoveryPolicy.stillKeepsPreviewFps(true, true, 66_000_000L, 15, flexible = true))
        assertFalse("a set shutter time still has to fit",
            SessionRecoveryPolicy.stillKeepsPreviewFps(true, false, 100_000_000L, 15, flexible = true))
    }

    @Test fun `a lens without listed RAW that only fails is left`() {
        assertTrue(SessionRecoveryPolicy.guessedRawFailed(listsRaw = false, images = 0, results = 0, failures = 1))
        assertFalse(SessionRecoveryPolicy.guessedRawFailed(listsRaw = true, images = 0, results = 0, failures = 1))
        assertFalse("it streams", SessionRecoveryPolicy.guessedRawFailed(listsRaw = false, images = 3, results = 3, failures = 1))
        assertFalse("silent, not refused", SessionRecoveryPolicy.guessedRawFailed(listsRaw = false, images = 0, results = 0, failures = 0))
    }

    @Test fun `a slow camera in the dark is no stall`() {
        assertTrue("Exynos S21", SessionStreamSelection.exposureLimitedFps(12.7, 66_861_000L))
        assertFalse("20 of 30 fps", SessionStreamSelection.exposureLimitedFps(20.0, 33_333_333L))
    }

    @Test fun onlyTheOnePlus10TNeedsAPreviewToClose() {
        assertTrue(SessionRecoveryPolicy.rawAloneHangsOnClose("CPH2415"))
        assertFalse(SessionRecoveryPolicy.rawAloneHangsOnClose("CPH2449"))
        assertFalse(SessionRecoveryPolicy.rawAloneHangsOnClose(null))
    }
}
