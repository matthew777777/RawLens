// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraMetadata.*
import android.hardware.camera2.params.MeteringRectangle
import android.os.Handler
import android.os.SystemClock

/** Camera-thread photo AF. See docs/refactor/photo-autofocus.md for the Camera2 contract. */
internal class PhotoAutoFocus(private val host: Host) {
    interface Host {
        val handler: Handler
        fun isOnCameraThread(): Boolean
        fun canSendOneShot(): Boolean
        fun captureBusy(): Boolean
        fun maxAfRegions(): Int
        fun afAvailableModes(): IntArray
        fun isAeLockSupported(): Boolean
        fun isAeMeteringSupported(): Boolean
        fun meteringRegion(viewX: Float, viewY: Float): MeteringRectangle?
        fun syncDevelopFocus(viewX: Float, viewY: Float)
        var afRegion: MeteringRectangle?
        var aeRegion: MeteringRectangle?
        var selectedFocusDistanceDiopters: Float?
        fun updateRepeatingRequest()
        fun sendAfTrigger(trigger: Int, runId: Long)
        fun cameraAccessReason(failure: CameraAccessException): String
        fun publishControls()
        fun publishPeakingActiveIfChanged()
        fun onState(state: String)
        fun onFocusLock(locked: Boolean, indefinite: Boolean, deadlineMs: Long)
        fun onMeteringReleased()
        /** Manual focus range to check a tap over when the HAL ignores tap regions on this route; null = trust the HAL. */
        fun tapSweepMaxDiopters(): Float? = null
        /** How a tap focuses on this lens, and what one tap taught; see [TapAfMode]. */
        fun tapWay(): TapAfMode.Way = TapAfMode.Way.AUTO
        fun onTapLearned(before: Float?, continuous: Float?, auto: Float?) {}
    }

    data class Command(val runId: Long, val trigger: Int)
    var active = false
        private set
    var completed = false
        private set
    var aeLockIndefinite = false
        private set
    val scanning get() = active && !completed
    private var focusLocked = false
    val holdingIndefinitely get() = active && indefinite && (scanning || focusLocked)
    var requestedMode = CONTROL_AF_MODE_OFF
        private set
    private var runId = 0L
    private var startFrame: Long? = null
    private var lastFrame = -1L
    private var indefinite = false
    private var timeout: Runnable? = null
    private var release: Runnable? = null
    private var lastState: Int? = null
    /** True while a tap lock is held as a manual distance (HAL ignored the CONT_PICTURE START). */
    private var manualHold = false
    val usesManualFocusFallback get() = manualHold
    private var focusAssistanceRequested = false
    val showsFocusAssistance get() = active && focusAssistanceRequested
    /** Runs after the HAL verdict on routes that ignore the tap region ([Host.tapSweepMaxDiopters]). */
    private var sweep: TapFocusSweep? = null
    private var sweepDone = false
    private var sweepHalDiopters: Float? = null
    private var sweepHalSharp = false
    /** View point of the current AF region: where the sweep measures. */
    private var tapPoint: Pair<Float, Float>? = null
    /** AF-C point: where continuous AF takes over once the running one-shot scan ends. */
    private var followRegion: MeteringRectangle? = null
    /** The point whose RAW detail is wanted now, or null when no sweep runs. */
    val sweepPoint get() = if (sweep != null) tapPoint else null
    /** The tap's continuous part: the region moved, no START yet. */
    private var passive: Passive? = null
    private class Passive(val learn: Boolean, val before: Float?) { var frame: Long? = null; var sinceMs = 0L; var scanned = false }
    /** Lens distances before the tap and after its continuous part, until AUTO's answer is there to compare. */
    private var trial: Pair<Float?, Float?>? = null
    private var lastDiopters: Float? = null
    /** AF-C point mode: a tap moves the continuous-AF region instead of running a one-shot lock. */
    var continuousPoint = false
    /** True while a tapped region is steering continuous AF (cleared by reset / session / lock). */
    var continuousPointActive = false
        private set

    fun resetForSession() {
        resetForStop()
        continuousPointActive = false
        // Tap regions are in the old session's coordinates; idle AF starts full-frame.
        host.afRegion = null
    }

    /** Clear inherited HAL focus state once the new session delivers preview metadata. */
    fun onSessionReady() {
        if (!host.canSendOneShot() || host.selectedFocusDistanceDiopters != null) return
        val mode = idleMode(host.afAvailableModes())
        if (tapMode(host.afAvailableModes()) == CONTROL_AF_MODE_OFF) return
        host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
        // An AUTO-only lens has no passive scan; start one without pretending it has AF-C.
        if (mode == CONTROL_AF_MODE_AUTO || mode == CONTROL_AF_MODE_MACRO)
            host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
    }

    fun start(viewX: Float, viewY: Float, indefinite: Boolean, updateAe: Boolean = true) {
        if (!host.isOnCameraThread()) {
            host.handler.post { start(viewX, viewY, indefinite, updateAe) }
            return
        }
        if (!host.canSendOneShot() || host.captureBusy()) return
        val region = host.meteringRegion(viewX, viewY) ?: return
        tapPoint = viewX to viewY
        // Continuous AF cannot follow a point the HAL ignores: such routes always lock.
        if (!indefinite && continuousPoint && host.tapSweepMaxDiopters() == null && canFollowPoint()) {
            // Moving the region alone leaves a lens the HAL calls PASSIVE_FOCUSED where it is (MT6878,
            // 2026-12-22): focus on the spot once, then hand it to continuous AF ([finish]).
            val mode = tapMode(host.afAvailableModes())
            if (mode == CONTROL_AF_MODE_AUTO || mode == CONTROL_AF_MODE_MACRO)
                startScan(region, false, updateAe, viewX, viewY, thenFollow = true)
            else startContinuousPoint(region, viewX, viewY, updateAe)
            return
        }
        startScan(region, indefinite, updateAe, viewX, viewY)
    }

    fun focusSelectedPoint(centerX: Float, centerY: Float) {
        if (!host.canSendOneShot() || host.captureBusy()) return
        if (host.afRegion == null) tapPoint = centerX to centerY
        startScan(host.afRegion ?: host.meteringRegion(centerX, centerY), true, false, centerX, centerY,
            showFocusAssistance = false)
    }

    private fun startScan(region: MeteringRectangle?, indefinite: Boolean, updateAe: Boolean,
                          viewX: Float, viewY: Float, showFocusAssistance: Boolean = true,
                          thenFollow: Boolean = false) {
        continuousPointActive = false
        cancelTimers()
        sweep = null
        sweepDone = false
        chosenContinuous = false
        ++runId
        startFrame = null
        lastFrame = -1L
        lastState = null
        this.indefinite = indefinite
        followRegion = if (thenFollow) region else null
        focusAssistanceRequested = showFocusAssistance
        aeLockIndefinite = indefinite && updateAe && host.isAeLockSupported()
        dropManualHold()
        host.selectedFocusDistanceDiopters = null
        host.afRegion = if (host.maxAfRegions() > 0) region else null
        if (updateAe && region != null && host.isAeMeteringSupported()) {
            host.aeRegion = region
            host.syncDevelopFocus(viewX, viewY)
        }
        val modes = host.afAvailableModes()
        val way = if (region == null || host.maxAfRegions() <= 0 || host.tapSweepMaxDiopters() != null ||
            CONTROL_AF_MODE_CONTINUOUS_PICTURE !in modes || CONTROL_AF_MODE_AUTO !in modes) TapAfMode.Way.AUTO else host.tapWay()
        trial = null
        passive = if (way == TapAfMode.Way.AUTO) null else Passive(way == TapAfMode.Way.LEARN, lastDiopters)
        requestedMode = if (passive != null) CONTROL_AF_MODE_CONTINUOUS_PICTURE else tapMode(modes)
        active = requestedMode != CONTROL_AF_MODE_OFF
        completed = false
        focusLocked = false
        host.onFocusLock(false, false, 0L)
        host.publishControls()
        try {
            host.updateRepeatingRequest()
            if (!active) {
                host.onState(if (aeLockIndefinite) "AE LOCKED ∞" else "AUTOFOCUS NOT SUPPORTED")
                return
            }
            // Both one-shots carry the new mode and region. Camera2 applies settings before
            // the trigger; submitting them in order needs no guessed settling delay.
            host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            if (passive == null) host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
            host.onState("FOCUSING")
            armScanTimeout()
            Log.i(TAG, "Photo AF run=$runId mode=$requestedMode way=$way " + if (passive == null) "START queued" else "region moved")
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        } finally {
            host.publishPeakingActiveIfChanged()
        }
    }

    /**
     * AF-C with a focus point: stay in the idle continuous mode, move CONTROL_AF_REGIONS to the
     * tap and keep tracking there (no lock, no timer). One CANCEL restarts the passive scan so a
     * HAL sitting in PASSIVE_FOCUSED on the old subject re-evaluates the new region at once.
     * False when the lens has no continuous mode or no AF regions (caller falls back to AF-S).
     */
    private fun canFollowPoint(): Boolean =
        host.maxAfRegions() > 0 && isContinuousMode(idleMode(host.afAvailableModes()))

    /** The one-shot scan of an AF-C tap is over: continuous AF keeps the spot, from the distance it found. */
    private fun followAfterScan(region: MeteringRectangle, sharp: Boolean) {
        if (host.captureBusy()) { // the still keeps the distance the scan found
            val run = runId
            release = Runnable { if (run == runId) followAfterScan(region, sharp) }
                .also { host.handler.postDelayed(it, RELEASE_DEFER_MS) }
            return
        }
        cancelTimers()
        try {
            if (host.canSendOneShot()) host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            clearState()
            dropManualHold()
            host.afRegion = region
            continuousPointActive = true
            host.onFocusLock(false, false, 0L)
            host.publishControls()
            host.updateRepeatingRequest()
            host.onState(if (sharp) "AF-C POINT" else "FOCUS NOT LOCKED")
            Log.i(TAG, "Photo AF-C point region=$region sharp=$sharp")
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        } finally {
            host.publishPeakingActiveIfChanged()
        }
    }

    private fun startContinuousPoint(region: MeteringRectangle, viewX: Float, viewY: Float,
                                     updateAe: Boolean) {
        // Leave any AF-S lock / ∞ hold first; its CANCEL runs in the mode that owns it.
        if (active || aeLockIndefinite) {
            cancelTimers()
            if (active) try { host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId) } catch (_: Exception) {}
            clearState()
            dropManualHold()
        }
        host.selectedFocusDistanceDiopters = null // a tap overrides manual focus, as in AF-S
        host.afRegion = region
        if (updateAe && host.isAeMeteringSupported()) {
            host.aeRegion = region
            host.syncDevelopFocus(viewX, viewY)
        }
        continuousPointActive = true
        host.onFocusLock(false, false, 0L)
        host.publishControls()
        try {
            host.updateRepeatingRequest()
            host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            host.onState("AF-C POINT")
            Log.i(TAG, "Photo AF-C point region=$region")
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        } finally {
            host.publishPeakingActiveIfChanged()
        }
    }

    /** Drops the AF-C point (reset button, mode toggle); continuous AF goes back to full frame. */
    fun clearContinuousPoint() { continuousPointActive = false }

    /** Some HALs abandon AUTO immediately after START but support continuous-picture locks.
     * Retry once with that advertised mode; only a real LOCKED result can succeed. */
    private fun retryContinuousLock(): Boolean {
        if (requestedMode != CONTROL_AF_MODE_AUTO && requestedMode != CONTROL_AF_MODE_MACRO) return false
        if (startFrame == null || lastFrame < 0L || lastState == null) return false
        if (CONTROL_AF_MODE_CONTINUOUS_PICTURE !in host.afAvailableModes()) return false
        ++runId
        startFrame = null
        lastFrame = -1L
        lastState = null
        requestedMode = CONTROL_AF_MODE_CONTINUOUS_PICTURE
        try {
            host.updateRepeatingRequest()
            host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
            val currentRun = runId
            timeout = Runnable {
                timeout = null
                if (currentRun == runId && scanning) finish(false)
            }.also { host.handler.postDelayed(it, SCAN_TIMEOUT_MS) }
            Log.i(TAG, "Photo AF run=$runId retry CONTINUOUS_PICTURE lock")
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        }
        return true
    }

    private fun armScanTimeout() {
        val currentRun = runId
        timeout?.let(host.handler::removeCallbacks)
        timeout = Runnable {
            timeout = null
            // Continuous had its chance; AUTO is the answer that every phone knows.
            if (currentRun == runId && scanning && !(continuousTap() && scanInAuto()) && !retryContinuousLock()) finish(false)
        }.also { host.handler.postDelayed(it, SCAN_TIMEOUT_MS) }
    }

    /** This tap runs in continuous picture by choice, not as the retry after a failed AUTO scan. */
    private var chosenContinuous = false
    private fun continuousTap() = passive != null || chosenContinuous

    /** The camera took the tapped region: from this frame on its state is about the new spot. */
    fun onRegionFrame(commandRun: Long, frame: Long) {
        val p = passive ?: return
        if (commandRun != runId || !scanning || p.frame != null) return
        p.frame = frame
        p.sinceMs = SystemClock.elapsedRealtime()
    }

    /** Continuous picture at the tapped region: did it scan, and is it done? */
    private fun onPassiveResult(p: Passive, frame: Long, mode: Int?, state: Int?, diopters: Float?) {
        if (frame < (p.frame ?: return) || frame <= lastFrame || (mode != null && mode != requestedMode)) return
        lastFrame = frame
        val scan = state == CONTROL_AF_STATE_PASSIVE_SCAN
        if (scan) p.scanned = true
        val ms = SystemClock.elapsedRealtime() - p.sinceMs
        if (host.captureBusy() || ms < PASSIVE_SCAN_MS && (!p.scanned || scan) || scan && ms < PASSIVE_LIMIT_MS) return
        val sharp = state == CONTROL_AF_STATE_PASSIVE_FOCUSED
        Log.i(TAG, "Photo AF run=$runId continuous: scanned=${p.scanned} sharp=$sharp ${p.before}D -> ${diopters}D in $ms ms")
        if (p.learn || !sharp) {
            if (p.learn) trial = p.before to diopters
            scanInAuto()
            return
        }
        passive = null
        if (followRegion != null) { finish(true); return }   // Nothing to lock: it tracks on from here.
        chosenContinuous = true
        try {
            host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
            armScanTimeout()
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        }
    }

    /** The same tap once more as an ordinary AUTO scan. */
    private fun scanInAuto(): Boolean {
        passive = null
        chosenContinuous = false
        ++runId
        startFrame = null
        lastFrame = -1L
        lastState = null
        requestedMode = tapMode(host.afAvailableModes())
        try {
            host.updateRepeatingRequest()
            host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
            armScanTimeout()
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        }
        return true
    }

    /** A command from a replaced tap/session cannot arm the current run. */
    fun onStartFrame(commandRun: Long, frame: Long) {
        if (commandRun != runId || !scanning || startFrame != null) return
        startFrame = frame
        Log.i(TAG, "Photo AF run=$runId START frame=$frame")
    }

    fun onCommandFailed(commandRun: Long) {
        if (commandRun == runId && scanning) finish(false)
    }

    fun onResult(frame: Long, mode: Int?, state: Int?, focusDiopters: Float? = null) {
        lastDiopters = focusDiopters
        passive?.let { if (scanning) onPassiveResult(it, frame, mode, state, focusDiopters); return }
        val first = startFrame ?: return
        if (sweep != null) return // the lens is ours until the sweep ends
        // A HAL that leaves CONTROL_AF_MODE out of its results still reports a usable AF state.
        if (!scanning || frame < first || frame <= lastFrame || (mode != null && mode != requestedMode)) return
        lastFrame = frame
        // Xiaomi 14 Ultra: AUTO goes ACTIVE_SCAN -> INACTIVE one frame after START (scan
        // abandoned). Retry the continuous-picture lock now instead of after SCAN_TIMEOUT_MS.
        if (state == CONTROL_AF_STATE_INACTIVE && lastState == CONTROL_AF_STATE_ACTIVE_SCAN) {
            val stale = timeout
            if (retryContinuousLock()) {
                stale?.let(host.handler::removeCallbacks)
                return
            }
        }
        val previous = lastState
        if (state != lastState) {
            lastState = state
            Log.i(TAG, "Photo AF run=$runId frame=$frame ${Camera2Names.afStateName(state)}")
        }
        // Direct INACTIVE -> LOCKED is legal: a scan can complete between reported frames.
        // PASSIVE_FOCUSED is tracking, never evidence of a held tap lock.
        when (state) {
            CONTROL_AF_STATE_FOCUSED_LOCKED -> {
                trial?.let { (before, continuous) -> host.onTapLearned(before, continuous, focusDiopters) }
                trial = null
                if (!startSweep(focusDiopters, true)) finish(true)
            }
            CONTROL_AF_STATE_NOT_FOCUSED_LOCKED ->
                if (chosenContinuous) scanInAuto() else if (!startSweep(focusDiopters, false)) finish(false)
            // Xiaomi 14 Ultra: CONT_PICTURE START can be ignored (stays passive). Its own
            // PASSIVE_FOCUSED on the tap region is a real focus; hold that distance manually.
            // Only after a scan seen since START: a stale PASSIVE_FOCUSED is the old subject.
            CONTROL_AF_STATE_PASSIVE_FOCUSED ->
                if (previous == CONTROL_AF_STATE_PASSIVE_SCAN &&
                    (requestedMode == CONTROL_AF_MODE_CONTINUOUS_PICTURE ||
                        requestedMode == CONTROL_AF_MODE_CONTINUOUS_VIDEO)) {
                    holdManually(focusDiopters)
                }
        }
    }

    /** The HAL has its answer; now check it against the tapped spot. False = no check on this route. */
    private fun startSweep(halDiopters: Float?, halSharp: Boolean): Boolean {
        val range = host.tapSweepMaxDiopters()?.takeIf { it.isFinite() && it > 0f } ?: return false
        if (sweepDone || tapPoint == null) return false
        sweep = TapFocusSweep(range)
        sweepHalDiopters = halDiopters
        sweepHalSharp = halSharp
        armSweepTimeout(runId)
        Log.i(TAG, "Photo AF run=$runId HAL at ${halDiopters}D; checking 0..${range}D at the tap")
        return true
    }

    private fun armSweepTimeout(run: Long) {
        timeout?.let(host.handler::removeCallbacks)
        timeout = Runnable {
            timeout = null
            if (run != runId || sweep == null) return@Runnable
            // A still owns the session: its focus must not change underneath it.
            if (host.captureBusy()) armSweepTimeout(run) else endSweep(null, "timeout")
        }.also { host.handler.postDelayed(it, SWEEP_TIMEOUT_MS) }
    }

    /** RAW detail at [sweepPoint] for the frame at [timestamp]. */
    fun onSweepImage(timestamp: Long, score: TapSharpness) { sweep?.onImage(timestamp, score)?.let(::onSweepStep) }

    /** Focus distance the lens reported for the frame at [timestamp]. */
    fun onSweepDistance(timestamp: Long, diopters: Float?) {
        if (!host.captureBusy()) sweep?.onDistance(timestamp, diopters)?.let(::onSweepStep)
    }

    private fun onSweepStep(step: TapFocusSweep.Step) {
        try {
            when (step) {
                TapFocusSweep.Wait -> Unit
                is TapFocusSweep.Move -> {
                    manualHold = true
                    host.selectedFocusDistanceDiopters = step.diopters
                    host.updateRepeatingRequest()
                }
                is TapFocusSweep.Done -> endSweep(step.diopters, "measured")
            }
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        }
    }

    private fun endSweep(best: Float?, reason: String) {
        val range = host.tapSweepMaxDiopters() ?: 0f
        sweep = null
        sweepDone = true
        Log.i(TAG, "Photo AF run=$runId sweep $reason: HAL=${sweepHalDiopters}D tap=${best ?: "no clear gain"}")
        if (best == null && !sweepHalSharp) {
            dropManualHold()
            host.updateRepeatingRequest()
            finish(false)
            return
        }
        // The HAL can focus nearer than the manual range it advertises (S26 Ultra 3x: 4.74 D of 2.5 D).
        val hold = best ?: sweepHalDiopters?.takeIf { it in 0f..range }
        if (hold != null) {
            manualHold = true
            host.selectedFocusDistanceDiopters = hold
            host.updateRepeatingRequest()
            finish(true)
            return
        }
        // Only the HAL can go back there: run its scan once more and take the result as it is.
        dropManualHold()
        ++runId
        startFrame = null
        lastFrame = -1L
        lastState = null
        try {
            host.updateRepeatingRequest()
            host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            host.sendAfTrigger(CONTROL_AF_TRIGGER_START, runId)
            val currentRun = runId
            timeout?.let(host.handler::removeCallbacks)
            timeout = Runnable {
                timeout = null
                if (currentRun == runId && scanning) finish(false)
            }.also { host.handler.postDelayed(it, SCAN_TIMEOUT_MS) }
        } catch (failure: CameraAccessException) {
            requestFailed(failure)
        } catch (failure: IllegalStateException) {
            requestFailed(failure)
        } catch (failure: IllegalArgumentException) {
            requestFailed(failure)
        }
    }

    private fun holdManually(focusDiopters: Float?) {
        val d = focusDiopters?.takeIf { it.isFinite() && it >= 0f } ?: return
        Log.i(TAG, "Photo AF run=$runId START ignored; holding PASSIVE_FOCUSED ${d}D manually")
        manualHold = true
        host.selectedFocusDistanceDiopters = d
        host.updateRepeatingRequest()
        finish(true)
    }

    /** Drops a fallback manual hold so idle/next tap AF runs again. */
    private fun dropManualHold() {
        if (!manualHold) return
        manualHold = false
        host.selectedFocusDistanceDiopters = null
    }

    private fun finish(sharp: Boolean) {
        completed = true
        focusLocked = sharp
        timeout?.let(host.handler::removeCallbacks)
        timeout = null
        followRegion?.let { followAfterScan(it, sharp); return }
        if (!sharp && host.canSendOneShot()) {
            try {
                // A timeout must stop the sweep too, especially for an indefinite hold.
                host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
            } catch (failure: CameraAccessException) {
                Log.w(TAG, "Photo AF failed-scan cancel: ${host.cameraAccessReason(failure)}")
            } catch (failure: IllegalStateException) {
                Log.w(TAG, "Photo AF failed-scan cancel: ${failure.message}")
            }
        }
        val deadline = if (indefinite) 0L else
            SystemClock.elapsedRealtime() + if (sharp) LOCK_HOLD_MS else FAILURE_HOLD_MS
        host.onFocusLock(sharp, indefinite && sharp, deadline)
        host.onState(if (sharp) {
            if (indefinite) {
                if (aeLockIndefinite) "AE/AF LOCKED ∞" else "FOCUS LOCKED ∞"
            } else "FOCUS LOCKED"
        } else "FOCUS NOT LOCKED")
        if (!indefinite) {
            val currentRun = runId
            val releaser = object : Runnable {
                override fun run() {
                    if (currentRun != runId) return
                    // A still in flight owns the session queue: releasing now would
                    // submit an AF CANCEL capture and rebuild the repeating
                    // request underneath it (field log 2026-12-13: the 10 s lock
                    // hold expired mid-capture). Defer until the capture ends;
                    // the run check above still voids stale timers.
                    if (host.captureBusy()) {
                        host.handler.postDelayed(this, RELEASE_DEFER_MS)
                        return
                    }
                    release = null
                    releaseToContinuous()
                }
            }
            release = releaser
            host.handler.postDelayed(releaser, if (sharp) LOCK_HOLD_MS else FAILURE_HOLD_MS)
        }
    }

    fun releaseToContinuous() {
        if (!active && !aeLockIndefinite) return
        cancelTimers()
        // Cancel in the mode that owns the lock before restoring the idle mode.
        try {
            aeLockIndefinite = false
            if (active && host.canSendOneShot()) host.sendAfTrigger(CONTROL_AF_TRIGGER_CANCEL, runId)
        } catch (failure: CameraAccessException) {
            Log.w(TAG, "Photo AF release: ${host.cameraAccessReason(failure)}")
        } catch (failure: IllegalStateException) {
            Log.w(TAG, "Photo AF release: ${failure.message}")
        } finally {
            clearState()
            dropManualHold()
            host.afRegion = null
            continuousPointActive = false
            host.onFocusLock(false, false, 0L)
            host.updateRepeatingRequest()
            host.onMeteringReleased()
            host.onState("CONTINUOUS AF")
            host.publishPeakingActiveIfChanged()
        }
    }

    fun clearAeLock() { aeLockIndefinite = false }

    fun dropForManualFocus() {
        manualHold = false // the user's own distance replaces ours
        cancelTimers()
        clearState()
        host.onFocusLock(false, false, 0L)
    }

    fun resetForStop() {
        cancelTimers()
        clearState()
        dropManualHold()
    }

    private fun clearState() {
        ++runId
        sweep = null
        passive = null
        trial = null
        chosenContinuous = false
        sweepDone = false
        active = false
        completed = false
        focusAssistanceRequested = false
        focusLocked = false
        aeLockIndefinite = false
        followRegion = null
        startFrame = null
        lastFrame = -1L
        indefinite = false
    }

    fun cancelTimers() {
        timeout?.let(host.handler::removeCallbacks)
        release?.let(host.handler::removeCallbacks)
        timeout = null
        release = null
    }

    private fun requestFailed(failure: Exception) {
        continuousPointActive = false
        Log.w(TAG, "Photo AF request failed: ${failure.message}")
        releaseToContinuous()
        host.onState("FOCUS ERROR")
    }

    companion object {
        private const val TAG = "RawLensCamera"
        const val LOCK_HOLD_MS = 10_000L
        const val FAILURE_HOLD_MS = 1_500L
        const val RELEASE_DEFER_MS = 250L
        const val SCAN_TIMEOUT_MS = 3_500L
        /** Continuous AF that has not started to scan by then will not; a running scan gets the longer time. */
        const val PASSIVE_SCAN_MS = 400L
        const val PASSIVE_LIMIT_MS = 1_500L
        /** About 65 frames: 2.2 s at 30 fps, 4.4 s at 15 fps in dim light. */
        const val SWEEP_TIMEOUT_MS = 6_000L

        internal fun isContinuousProbeFrame(requestedMode: Int?, reportedMode: Int?): Boolean =
            isContinuousMode(requestedMode) && isContinuousMode(reportedMode ?: requestedMode)

        private fun isContinuousMode(mode: Int?): Boolean =
            mode == CONTROL_AF_MODE_CONTINUOUS_PICTURE || mode == CONTROL_AF_MODE_CONTINUOUS_VIDEO

        fun idleMode(modes: IntArray): Int = listOf(CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            CONTROL_AF_MODE_CONTINUOUS_VIDEO, CONTROL_AF_MODE_AUTO, CONTROL_AF_MODE_MACRO,
            CONTROL_AF_MODE_EDOF).firstOrNull { it in modes } ?: CONTROL_AF_MODE_OFF

        fun tapMode(modes: IntArray): Int = listOf(CONTROL_AF_MODE_AUTO,
            CONTROL_AF_MODE_MACRO, CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            CONTROL_AF_MODE_CONTINUOUS_VIDEO).firstOrNull { it in modes } ?: CONTROL_AF_MODE_OFF
    }
}

/**
 * Stable-settled focus distance for still freezes. Some HALs cycle
 * PASSIVE_FOCUSED for a single result at a pinned distance (e.g. 0.02 D at
 * infinity) between scans (Motorola Signature cam 5, 2026-12-13): freezing
 * that transient pins every forward still to infinity while ZSL frames keep
 * HAL AF. Only a distance reported settled on [REQUIRED_RUN] consecutive
 * results (within [EPSILON_D] dioptres) counts, and only while fresh.
 */
internal class SettledFocusTracker {
    private var distance: Float? = null
    private var run = 0
    private var lastMs = 0L

    fun onResult(afState: Int?, focusDistance: Float?, nowMs: Long) {
        val settled = afState == CONTROL_AF_STATE_PASSIVE_FOCUSED ||
            afState == CONTROL_AF_STATE_FOCUSED_LOCKED
        val dist = focusDistance?.takeIf { it.isFinite() && it >= 0f }
        if (!settled || dist == null) {
            distance = null
            run = 0
            return
        }
        val prev = distance
        run = if (prev != null && kotlin.math.abs(prev - dist) <= EPSILON_D) run + 1 else 1
        distance = dist
        lastMs = nowMs
    }

    /** The stable settled distance while fresh (1 s), else null. */
    fun settled(nowMs: Long): Float? =
        distance?.takeIf { run >= REQUIRED_RUN && nowMs - lastMs in 0..MAX_AGE_MS }

    fun reset() {
        distance = null
        run = 0
        lastMs = 0L
    }

    companion object {
        const val REQUIRED_RUN = 3
        const val EPSILON_D = 0.05f
        const val MAX_AGE_MS = 1_000L
    }
}
