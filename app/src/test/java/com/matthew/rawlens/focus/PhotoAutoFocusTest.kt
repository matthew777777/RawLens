// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.os.Handler
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.mockito.ArgumentMatchers.any
import org.mockito.ArgumentMatchers.anyLong
import org.mockito.Mockito.doAnswer
import org.mockito.Mockito.mock

class PhotoAutoFocusTest {
    private class Delayed(val runnable: Runnable, val delayMs: Long)

    private class FakeHost : PhotoAutoFocus.Host {
        val delayed = mutableListOf<Delayed>()
        override val handler: Handler = mock(Handler::class.java).also { h ->
            doAnswer { inv ->
                delayed += Delayed(inv.getArgument(0), inv.getArgument(1)); true
            }.`when`(h).postDelayed(any(Runnable::class.java), anyLong())
            doAnswer { inv ->
                val r = inv.getArgument<Runnable>(0); delayed.removeAll { it.runnable === r }; null
            }.`when`(h).removeCallbacks(any(Runnable::class.java))
        }
        var busy = false
        var afRegions = 1
        var aeSupported = true
        var modes = intArrayOf(
            CameraMetadata.CONTROL_AF_MODE_AUTO, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
        )
        val triggers = mutableListOf<Pair<Int, Long>>()
        val states = mutableListOf<String>()
        val locks = mutableListOf<Triple<Boolean, Boolean, Long>>()
        var repeating = 0
        var released = 0
        private val region = mock(MeteringRectangle::class.java)

        override fun isOnCameraThread() = true
        override fun canSendOneShot() = true
        override fun captureBusy() = busy
        override fun maxAfRegions() = afRegions
        override fun afAvailableModes() = modes
        override fun isAeLockSupported() = true
        override fun isAeMeteringSupported() = aeSupported
        override fun meteringRegion(viewX: Float, viewY: Float): MeteringRectangle = region
        override fun syncDevelopFocus(viewX: Float, viewY: Float) {}
        override var afRegion: MeteringRectangle? = null
        override var aeRegion: MeteringRectangle? = null
        override var selectedFocusDistanceDiopters: Float? = null
        override fun updateRepeatingRequest() { repeating++ }
        override fun sendAfTrigger(trigger: Int, runId: Long) {
            triggers += trigger to runId
        }
        override fun cameraAccessReason(failure: android.hardware.camera2.CameraAccessException) = "x"
        override fun publishControls() {}
        override fun publishPeakingActiveIfChanged() {}
        override fun onState(state: String) { states += state }
        override fun onFocusLock(locked: Boolean, indefinite: Boolean, deadlineMs: Long) {
            locks += Triple(locked, indefinite, deadlineMs)
        }
        override fun onMeteringReleased() { released++ }
        var sweepRange: Float? = null
        override fun tapSweepMaxDiopters() = sweepRange
        var way = TapAfMode.Way.AUTO
        val learned = mutableListOf<Triple<Float?, Float?, Float?>>()
        override fun tapWay() = way
        override fun onTapLearned(before: Float?, continuous: Float?, auto: Float?) { learned += Triple(before, continuous, auto) }

        /** Runs and removes the first pending runnable posted with [delayMs]. */
        fun fire(delayMs: Long) {
            val d = delayed.first { it.delayMs == delayMs }
            delayed.remove(d)
            d.runnable.run()
        }
        fun hasPending(delayMs: Long) = delayed.any { it.delayMs == delayMs }
    }

    private lateinit var host: FakeHost
    private lateinit var af: PhotoAutoFocus
    @Before fun setup() { host = FakeHost(); af = PhotoAutoFocus(host) }
    private val auto = CameraMetadata.CONTROL_AF_MODE_AUTO
    private val focused = CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
    private val missed = CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
    private fun tap(hold: Boolean = false): Long {
        af.start(100f, 100f, hold)
        return host.triggers.last().second
    }
    private fun result(frame: Long, state: Int?, mode: Int? = auto) = af.onResult(frame, mode, state)

    @Test fun idlePrefersContinuousPictureAndTapPrefersAuto() {
        assertEquals(CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            PhotoAutoFocus.idleMode(host.modes))
        assertEquals(auto, PhotoAutoFocus.tapMode(host.modes))
        assertEquals(CameraMetadata.CONTROL_AF_MODE_OFF, PhotoAutoFocus.tapMode(intArrayOf()))
    }
    @Test fun tapSubmitsCancelThenStartWithoutDelay() {
        tap()
        assertEquals(listOf(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL,
            CameraMetadata.CONTROL_AF_TRIGGER_START), host.triggers.map { it.first })
        assertEquals(auto, af.requestedMode)
        assertTrue(af.scanning)
        assertEquals(1, host.delayed.size)
    }
    @Test fun verdictCannotCompleteBeforeStartAcknowledgement() {
        tap(); result(100, focused)
        assertTrue(af.scanning)
    }
    @Test fun oldFramesAndWrongModeCannotCompleteNewScan() {
        val run = tap(); af.onStartFrame(run, 100)
        result(99, focused); result(100, focused, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        assertTrue(af.scanning)
        result(101, focused)
        assertTrue(af.completed)
    }
    @Test fun resultWithoutAfModeStillCompletesScan() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, focused, mode = null)
        assertTrue(af.completed)
    }
    @Test fun instantLockDoesNotRequireActiveScanOrDelay() {
        val run = tap(); af.onStartFrame(run, 100); result(100, focused)
        assertEquals("FOCUS LOCKED", host.states.last())
        assertTrue(host.hasPending(PhotoAutoFocus.LOCK_HOLD_MS))
        assertFalse(host.hasPending(PhotoAutoFocus.SCAN_TIMEOUT_MS))
    }
    @Test fun passiveFocusDoesNotClaimTapLock() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED)
        assertTrue(af.scanning)
        assertFalse(host.locks.last().first)
    }
    @Test fun outOfOrderResultCannotReplaceNewerScanState() {
        val run = tap(); af.onStartFrame(run, 100)
        result(102, CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN)
        result(101, focused)
        assertTrue(af.scanning)
        result(103, focused)
        assertTrue(af.completed)
    }
    @Test fun retapRejectsOldCommandAcknowledgementAndResults() {
        val old = tap(); af.onStartFrame(old, 100)
        val new = tap(); af.onStartFrame(old, 110); result(111, focused)
        assertTrue(af.scanning)
        af.onStartFrame(new, 120); result(119, focused)
        assertTrue(af.scanning)
        result(120, focused); assertTrue(af.completed)
    }
    @Test fun tapLockReleasesAtTenSecondsAndClearsRegion() {
        val run = tap(); af.onStartFrame(run, 100); result(100, focused)
        host.fire(PhotoAutoFocus.LOCK_HOLD_MS)
        assertFalse(af.active); assertNull(host.afRegion)
        assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, host.triggers.last().first)
        assertEquals(1, host.released)
    }
    @Test fun holdHasNoReleaseTimerAndResetUnlocksAe() {
        val run = tap(true); af.onStartFrame(run, 100); result(100, focused)
        assertEquals("AE/AF LOCKED ∞", host.states.last())
        assertTrue(host.delayed.isEmpty()); assertTrue(af.aeLockIndefinite)
        af.releaseToContinuous()
        assertFalse(af.active); assertFalse(af.aeLockIndefinite)
    }
    @Test fun failedHoldDoesNotShowSuccessfulFocusBadge() {
        val run = tap(true); af.onStartFrame(run, 100); result(100, missed)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
        assertFalse(host.locks.last().first)
        assertTrue(af.aeLockIndefinite)
        assertTrue(host.delayed.isEmpty())
    }
    @Test fun lockReleaseDefersWhileCaptureInFlight() {
        val run = tap(); af.onStartFrame(run, 100); result(100, focused)
        host.busy = true
        host.fire(PhotoAutoFocus.LOCK_HOLD_MS)
        // A still owns the session queue: no CANCEL capture or repeating rebuild
        // underneath it; the release re-arms instead.
        assertTrue(af.active)
        assertEquals(2, host.triggers.size)
        assertTrue(host.hasPending(PhotoAutoFocus.RELEASE_DEFER_MS))
        assertFalse(host.hasPending(PhotoAutoFocus.LOCK_HOLD_MS))
        host.busy = false
        host.fire(PhotoAutoFocus.RELEASE_DEFER_MS)
        assertFalse(af.active); assertNull(host.afRegion)
        assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, host.triggers.last().first)
    }
    @Test fun failureReleasesAfterExistingShortHold() {
        val run = tap(); af.onStartFrame(run, 100); result(100, missed)
        host.fire(PhotoAutoFocus.FAILURE_HOLD_MS)
        assertFalse(af.active); assertNull(host.afRegion)
    }
    @Test fun missingMetadataTimesOutWithoutInventingDeviceVerdict() {
        tap(); host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
        host.fire(PhotoAutoFocus.FAILURE_HOLD_MS)
        assertFalse(af.active)
        tap(); assertEquals(auto, af.requestedMode)
    }
    @Test fun regionlessAutofocusStillTriggersWholeFrame() {
        host.afRegions = 0; tap()
        assertTrue(af.active); assertNull(host.afRegion); assertEquals(2, host.triggers.size)
    }
    @Test fun fixedFocusMetersWithoutSendingAfCommands() {
        host.modes = intArrayOf(CameraMetadata.CONTROL_AF_MODE_OFF)
        af.start(100f, 100f, true)
        assertTrue(host.triggers.isEmpty()); assertFalse(af.active)
        assertTrue(af.aeLockIndefinite)
    }
    @Test fun manualFocusAndStopInvalidateCommandsAndTimers() {
        val run = tap(); af.dropForManualFocus(); af.onStartFrame(run, 100); result(100, focused)
        assertFalse(af.active); assertTrue(host.delayed.isEmpty())
        tap(); af.resetForStop()
        assertFalse(af.active); assertTrue(host.delayed.isEmpty())
    }
    @Test fun tapDuringStillLeavesExistingFocusUntouched() {
        host.busy = true; af.start(100f, 100f, false)
        assertFalse(af.active); assertTrue(host.triggers.isEmpty())
    }
    @Test fun oldCommandFailureCannotFailNewTap() {
        val old = tap(); tap(); af.onCommandFailed(old)
        assertTrue(af.scanning)
        af.onCommandFailed(host.triggers.last().second)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
    }
    @Test fun sessionStartupCancelsInheritedContinuousLockWithoutModeKick() {
        af.onSessionReady()
        assertEquals(listOf(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL), host.triggers.map { it.first })
        assertFalse(af.active); assertTrue(host.delayed.isEmpty())
    }
    @Test fun autoOnlyLensGetsOneStartupScan() {
        host.modes = intArrayOf(auto)
        af.onSessionReady()
        assertEquals(listOf(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL,
            CameraMetadata.CONTROL_AF_TRIGGER_START), host.triggers.map { it.first })
        assertFalse(af.active)
    }
    @Test fun timeoutCancelsSweepBeforeFailedIndefiniteHold() {
        tap(true); host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, host.triggers.last().first)
        assertTrue(af.completed); assertTrue(host.delayed.isEmpty())
        assertFalse(host.locks.last().first)
    }
    @Test fun afOnlyHoldDoesNotClaimAeLock() {
        af.start(100f, 100f, true, updateAe = false)
        val run = host.triggers.last().second
        af.onStartFrame(run, 100); result(100, focused)
        assertEquals("FOCUS LOCKED ∞", host.states.last())
        assertFalse(af.aeLockIndefinite)
    }

    @Test fun focusButtonUsesSelectedAfRegionWithoutMovingAeRegion() {
        val selected = mock(MeteringRectangle::class.java)
        val exposurePoint = mock(MeteringRectangle::class.java)
        host.afRegion = selected
        host.aeRegion = exposurePoint
        af.focusSelectedPoint(100f, 100f)
        assertFalse(af.showsFocusAssistance)
        val run = host.triggers.last().second
        af.onStartFrame(run, 100)
        result(100, focused)
        assertSame(selected, host.afRegion)
        assertSame(exposurePoint, host.aeRegion)
        assertTrue(af.holdingIndefinitely)
        assertFalse(af.showsFocusAssistance)
        assertFalse(af.aeLockIndefinite)
    }

    @Test fun tapFocusKeepsFocusAssistanceThroughLock() {
        val run = tap()
        assertTrue(af.showsFocusAssistance)
        af.onStartFrame(run, 100)
        result(100, focused)
        assertTrue(af.showsFocusAssistance)
        af.releaseToContinuous()
        assertFalse(af.showsFocusAssistance)
    }

    @Test fun sessionStartupDoesNotTriggerUnderManualFocus() {
        host.selectedFocusDistanceDiopters = 2f
        af.onSessionReady()
        assertTrue(host.triggers.isEmpty())
    }

    @Test fun abandonedAutoRetriesContinuousAndRequiresItsOwnStartFrame() {
        val oldRun = tap(); af.onStartFrame(oldRun, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN)
        result(101, CaptureResult.CONTROL_AF_STATE_INACTIVE) // retries at once, no timeout
        val continuous = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
        assertEquals(continuous, af.requestedMode)
        assertTrue(af.scanning)
        assertEquals(4, host.triggers.size)
        af.onStartFrame(oldRun, 102)
        result(103, focused, continuous)
        assertTrue(af.scanning)
        af.onStartFrame(host.triggers.last().second, 110)
        result(110, focused, auto)
        assertTrue(af.scanning)
        result(111, focused, continuous)
        assertEquals("FOCUS LOCKED", host.states.last())
    }

    @Test fun ignoredContinuousStartHoldsScannedPassiveFocusManually() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN)
        result(101, CaptureResult.CONTROL_AF_STATE_INACTIVE)
        val continuous = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
        af.onStartFrame(host.triggers.last().second, 110)
        af.onResult(110, continuous, CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN, 1f)
        af.onResult(111, continuous, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED, 2.5f)
        assertEquals("FOCUS LOCKED", host.states.last())
        assertEquals(2.5f, host.selectedFocusDistanceDiopters)
        af.releaseToContinuous()
        assertEquals(null, host.selectedFocusDistanceDiopters)
    }

    @Test fun continuousVideoTapRequiresFreshPassiveScanBeforeManualHold() {
        val mode = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO
        host.modes = intArrayOf(mode)
        af.onStartFrame(tap(), 100)
        af.onResult(100, mode, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED, 1f)
        assertTrue(af.scanning)
        assertEquals(null, host.selectedFocusDistanceDiopters)

        af.onResult(101, mode, CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN)
        af.onResult(102, mode, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED, 2.5f)
        assertEquals("FOCUS LOCKED", host.states.last())
        assertEquals(2.5f, host.selectedFocusDistanceDiopters)
    }

    @Test fun continuousPreviewProbeCountsMissingAfModeOnlyForContinuousRequests() {
        val picture = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
        val video = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO
        val off = CameraMetadata.CONTROL_AF_MODE_OFF
        assertTrue(PhotoAutoFocus.isContinuousProbeFrame(picture, null))
        assertTrue(PhotoAutoFocus.isContinuousProbeFrame(video, null))
        assertTrue(PhotoAutoFocus.isContinuousProbeFrame(picture, picture))
        assertFalse(PhotoAutoFocus.isContinuousProbeFrame(auto, null))
        assertFalse(PhotoAutoFocus.isContinuousProbeFrame(off, null))
        assertFalse(PhotoAutoFocus.isContinuousProbeFrame(null, null))
        assertFalse(PhotoAutoFocus.isContinuousProbeFrame(picture, off))
    }

    @Test fun continuousRetryIsBoundedAndPassiveFocusCannotFakeLock() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_INACTIVE)
        host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        af.onStartFrame(host.triggers.last().second, 110)
        result(110, CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED,
            CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
        assertFalse(host.locks.last().first)
        assertFalse(host.hasPending(PhotoAutoFocus.SCAN_TIMEOUT_MS))
    }

    @Test fun autoOnlyTimeoutCannotRequestUnsupportedContinuousMode() {
        host.modes = intArrayOf(auto)
        val run = tap(); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_INACTIVE)
        host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
        assertEquals(auto, af.requestedMode)
    }

    @Test fun explicitUnfocusedVerdictDoesNotRetry() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, missed)
        assertEquals(3, host.triggers.size)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
        assertFalse(host.hasPending(PhotoAutoFocus.SCAN_TIMEOUT_MS))
    }

    @Test fun retapInvalidatesContinuousRetryTimeout() {
        val run = tap(); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_INACTIVE)
        host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        val retryRun = host.triggers.last().second
        val newRun = tap()
        af.onStartFrame(retryRun, 110)
        result(111, focused, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        assertTrue(af.scanning)
        assertEquals(auto, af.requestedMode)
        af.onStartFrame(newRun, 120); result(120, focused)
        assertEquals("FOCUS LOCKED", host.states.last())
        assertFalse(host.hasPending(PhotoAutoFocus.SCAN_TIMEOUT_MS))
    }

    @Test fun continuousRetryPreservesIndefiniteAeAfHold() {
        val run = tap(true); af.onStartFrame(run, 100)
        result(100, CaptureResult.CONTROL_AF_STATE_INACTIVE)
        host.fire(PhotoAutoFocus.SCAN_TIMEOUT_MS)
        af.onStartFrame(host.triggers.last().second, 110)
        result(110, focused, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        assertEquals("AE/AF LOCKED ∞", host.states.last())
        assertTrue(host.aeRegion != null)
        assertTrue(host.afRegion != null)
        assertTrue(af.aeLockIndefinite)
        assertTrue(host.delayed.isEmpty())
    }


    /** Plays a lens [delay] frames behind the request; [detail] is the sharpness at the tap. */
    private fun sweepWith(hal: Float, state: Int = focused, delay: Int = 5, detail: (Float) -> Double) {
        host.sweepRange = 2.5f
        af.onStartFrame(tap(), 100)
        af.onResult(100, auto, state, hal)
        val requests = ArrayDeque(List(delay) { hal })
        var t = 1L
        while (af.sweepPoint != null && t < 200) {
            requests.addLast(host.selectedFocusDistanceDiopters ?: hal)
            val d = requests.removeFirst()
            val score = detail(d) * (1 + 0.01 * (t % 3))
            af.onSweepDistance(t, d)
            af.onSweepImage(t, TapSharpness(score, score))
            t++
        }
        assertTrue("sweep must end by itself, took $t frames", t < 80)
    }
    private fun peak(at: Float): (Float) -> Double = { 1.0 / (0.05 + (it - at) * (it - at)) }

    @Test fun ignoredTapRegionIsCorrectedToTheTappedSubject() {
        sweepWith(4.74f, detail = peak(0.39f)) // S26 Ultra 3x: HAL on the tape, tap on the buildings
        assertEquals("FOCUS LOCKED", host.states.last())
        assertEquals(0.39f, host.selectedFocusDistanceDiopters!!, 0.11f)
        host.fire(PhotoAutoFocus.LOCK_HOLD_MS)
        assertNull(host.selectedFocusDistanceDiopters)
    }
    @Test fun correctHalFocusBeyondTheManualRangeIsRestoredByTheHal() {
        sweepWith(4.74f, detail = peak(4.74f))
        assertNull(host.selectedFocusDistanceDiopters)
        assertEquals(4, host.triggers.size)
        assertTrue(af.scanning)
        af.onStartFrame(host.triggers.last().second, 300)
        af.onResult(300, auto, focused, 4.74f)
        assertEquals("FOCUS LOCKED", host.states.last())
        assertNull(af.sweepPoint)
    }
    @Test fun flatSubjectKeepsTheHalDistance() {
        sweepWith(1.2f) { 1.0 }
        assertEquals(1.2f, host.selectedFocusDistanceDiopters)
        assertEquals("FOCUS LOCKED", host.states.last())
    }
    @Test fun failedHalScanOnFlatSubjectStaysFailed() {
        sweepWith(1.2f, missed) { 1.0 }
        assertNull(host.selectedFocusDistanceDiopters)
        assertEquals("FOCUS NOT LOCKED", host.states.last())
    }
    @Test fun sweepWithoutFramesFallsBackToTheHal() {
        host.sweepRange = 2.5f
        af.onStartFrame(tap(), 100); af.onResult(100, auto, focused, 1.2f)
        host.fire(PhotoAutoFocus.SWEEP_TIMEOUT_MS)
        assertEquals(1.2f, host.selectedFocusDistanceDiopters)
        assertEquals("FOCUS LOCKED", host.states.last())
    }
    @Test fun manualFocusAndResetStopTheSweep() {
        host.sweepRange = 2.5f
        af.onStartFrame(tap(), 100); af.onResult(100, auto, focused, 1.2f)
        assertTrue(af.sweepPoint != null)
        af.dropForManualFocus()
        assertNull(af.sweepPoint)
        assertTrue(host.delayed.isEmpty())
    }
    @Test fun routesWithWorkingRegionsNeverSweep() {
        af.onStartFrame(tap(), 100); af.onResult(100, auto, focused, 1.2f)
        assertNull(af.sweepPoint)
        assertNull(host.selectedFocusDistanceDiopters)
    }
    @Test fun sharpnessFollowsDetailNotBrightness() {
        // Bars 8 px wide, box-blurred over [soft] px.
        fun edges(gain: Float, soft: Int) = FloatArray(48 * 48) { i ->
            gain * (0 until soft).map { if ((i % 48 + it) / 8 % 2 == 0) 100f else 200f }.average().toFloat()
        }
        val sharp = TapFocusSweep.sharpness(edges(1f, 1), 48, 48)
        assertEquals(sharp.fine, TapFocusSweep.sharpness(edges(3f, 1), 48, 48).fine, sharp.fine * 1e-3)
        assertTrue(sharp.fine > TapFocusSweep.sharpness(edges(1f, 7), 48, 48).fine)
    }

    @Test fun continuousPointTapFocusesOnceThenFollowsTheSpot() {
        for (locked in listOf(true, false)) {
            val host = FakeHost()
            val af = PhotoAutoFocus(host).apply { continuousPoint = true }
            af.start(1f, 1f, indefinite = false)
            assertTrue(af.scanning)
            assertEquals(CameraMetadata.CONTROL_AF_MODE_AUTO, af.requestedMode)
            assertFalse(af.continuousPointActive)
            val run = host.triggers.last().second
            assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_START, host.triggers.last().first)
            af.onStartFrame(run, 10)
            af.onResult(11, CameraMetadata.CONTROL_AF_MODE_AUTO, if (locked) CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
                else CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED)
            assertFalse(af.active)
            assertTrue(af.continuousPointActive)
            assertTrue(host.afRegion != null)
            assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, host.triggers.last().first)
            assertTrue(host.delayed.isEmpty()) // no 10 s hold, no stale timeout
        }
    }

    @Test fun continuousPointWaitsForARunningStill() {
        val host = FakeHost()
        val af = PhotoAutoFocus(host).apply { continuousPoint = true }
        af.start(1f, 1f, indefinite = false)
        af.onStartFrame(host.triggers.last().second, 10)
        host.busy = true
        val sent = host.triggers.size
        af.onResult(11, CameraMetadata.CONTROL_AF_MODE_AUTO, CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
        assertEquals(sent, host.triggers.size)
        assertTrue(af.active)
        host.busy = false
        host.delayed.single().also { host.delayed.clear() }.runnable.run()
        assertTrue(af.continuousPointActive)
        assertFalse(af.active)
    }

    @Test fun continuousPointHoldStillLocksOneShot() {
        val host = FakeHost()
        val af = PhotoAutoFocus(host).apply { continuousPoint = true }
        af.start(1f, 1f, indefinite = true)
        af.onStartFrame(host.triggers.last().second, 10)
        af.onResult(11, CameraMetadata.CONTROL_AF_MODE_AUTO, CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
        assertTrue(af.holdingIndefinitely)
        assertFalse(af.continuousPointActive)
    }

    private val picture = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
    private val scan = CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN
    private val passiveSharp = CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED
    private fun continuous(way: TapAfMode.Way, end: Int = passiveSharp, to: Float = 3f): Long {
        host.way = way
        af.onResult(1, picture, passiveSharp, 1f)
        val run = tap()
        assertEquals(picture, af.requestedMode)
        assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_CANCEL, host.triggers.single().first)
        af.onResult(9, picture, passiveSharp, 1f)   // still the old region
        af.onRegionFrame(run, 10)
        af.onResult(10, picture, scan, 2f)
        af.onResult(11, picture, end, to)
        return host.triggers.last().second
    }

    @Test fun provenContinuousLocksWithoutLeavingContinuous() {
        val run = continuous(TapAfMode.Way.CONTINUOUS)
        assertEquals(CameraMetadata.CONTROL_AF_TRIGGER_START, host.triggers.last().first)
        assertEquals(picture, af.requestedMode)
        af.onStartFrame(run, 12); result(12, focused, picture)
        assertTrue(af.completed); assertTrue(host.locks.last().first)
        assertTrue(host.learned.isEmpty())
    }
    @Test fun continuousThatMissesIsRepeatedInAuto() {
        continuous(TapAfMode.Way.CONTINUOUS, end = CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED)
        assertEquals(auto, af.requestedMode); assertTrue(af.scanning)
    }
    @Test fun continuousLockThatFailsIsRepeatedInAuto() {
        val run = continuous(TapAfMode.Way.CONTINUOUS)
        af.onStartFrame(run, 12); result(12, missed, picture)
        assertEquals(auto, af.requestedMode); assertTrue(af.scanning)
    }
    @Test fun learningTapEndsWithTheAutoResult() {
        val run = continuous(TapAfMode.Way.LEARN)
        assertEquals(auto, af.requestedMode)
        af.onStartFrame(run, 20); af.onResult(20, auto, focused, 0.5f)
        assertEquals(Triple(1f, 3f, 0.5f), host.learned.single())
        assertTrue(af.completed)
    }
    @Test fun newTapDropsTheLearningOne() {
        val run = continuous(TapAfMode.Way.LEARN)
        host.way = TapAfMode.Way.AUTO; tap()
        af.onStartFrame(run, 20); af.onResult(20, auto, focused, 0.5f)
        assertTrue(host.learned.isEmpty()); assertTrue(af.scanning)
    }
    @Test fun lensesDecideForThemselves() {
        fun after(taps: Int, before: Float?, continuous: Float?, auto: Float?) =
            TapAfMode.way((1..taps).fold(0) { n, _ -> TapAfMode.learn(n, before, continuous, auto) })
        assertEquals(TapAfMode.Way.LEARN, after(2, 0.2f, 3f, 3.2f))
        assertEquals(TapAfMode.Way.CONTINUOUS, after(3, 0.2f, 3f, 3.2f))
        assertEquals("stays and claims to be sharp", TapAfMode.Way.AUTO, after(2, 0.2f, 0.2f, 3.2f))
        assertEquals("no move proves nothing", TapAfMode.Way.LEARN, after(7, 3f, 3f, 3.1f))
        assertEquals(TapAfMode.Way.AUTO, after(8, 3f, 3f, 3.1f))
        assertEquals(TapAfMode.Way.AUTO, after(8, null, null, null))
    }
}
