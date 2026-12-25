// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.os.SystemClock
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.TextView
import java.io.File

/**
 * Panorama mode (PHOTO / VIDEO / NIGHT / PANORAMA switcher). First shutter press
 * takes the first shot and locks exposure and focus; later shots fire by themselves
 * when the phone is on the next dot and still. Shutter again, Done or a full sweep
 * finishes; the picture is made in the background ([PanoramaJobs]).
 * State lives in MainActivity fields; UI thread only.
 */
private const val KEY_ZSL_BEFORE = "panorama_return_to_zsl"
/** Turn rate (rad/s) that counts as still, and how long it must last. */
private const val STILL_RATE = 0.07
private const val STILL_MS = 180L

private fun MainActivity.overlay(): PanoramaOverlay? = findViewById(R.id.panoramaOverlay)

internal fun MainActivity.initPanoramaUi() {
    overlay()?.apply {
        onCancel = { cancelPanoramaSweep() }
        onUndo = { panoramaSweep?.takeIf { !panoramaSweepBusy }?.let { it.undoDot(); showPanorama() } }
        onDone = { finishPanoramaSweep() }
    }
    PanoramaJobs.listener = { state ->
        overlay()?.working = state.takeIf { it.running }
        if (!state.running) setStatus(state.text)
    }
    overlay()?.working = PanoramaJobs.state
    // Quick panel, Capture tab: same switch as the mode icon.
    findViewById<View>(R.id.panoramaQuick)?.setOnClickListener {
        it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        if (panoramaMode) exitPanoramaMode() else enterPanoramaMode()
    }
}

internal fun MainActivity.enterPanoramaMode() {
    if (panoramaMode || isVideoMode) return
    if (!PanoramaNative.available || !android.os.Process.is64Bit()) { setStatus("PANORAMA NEEDS A 64-BIT PHONE"); return }
    if (!controller.backCameraActive()) { setStatus("PANORAMA USES THE BACK CAMERA"); return }
    exitNightMode()
    if (captureExposureMode == CaptureExposureMode.ZSL) {
        // Every shot is a fresh burst with one locked exposure; the ZSL ring cannot give that.
        lensPreferences().edit().putBoolean(KEY_ZSL_BEFORE, true).apply()
        applyCaptureExposureMode(CaptureExposureMode.AUTO)
    }
    panoramaMode = true
    closeFloatingPanels()
    showPanorama()
    refreshModeSwitcher()
    updateLkrZoomChip()   // the steady viewfinder is for single photos
    setStatus("PANORAMA")
    // Only here, never at app start: a picture the app was closed on is finished when the mode is used again.
    PanoramaJobs.resumePending(this)
}

internal fun MainActivity.exitPanoramaMode() {
    restoreZslAfterPanorama()
    if (!panoramaMode) return
    finishPanoramaSweep()
    panoramaMode = false
    showPanorama()
    refreshModeSwitcher()
    updateLkrZoomChip()   // the steady viewfinder is for single photos
}

/** Also at start: the app may have been closed in panorama mode. */
internal fun MainActivity.restoreZslAfterPanorama() {
    val prefs = lensPreferences()
    if (!prefs.getBoolean(KEY_ZSL_BEFORE, false)) return
    prefs.edit().remove(KEY_ZSL_BEFORE).apply()
    if (captureExposureMode == CaptureExposureMode.AUTO) applyCaptureExposureMode(CaptureExposureMode.ZSL)
}

internal fun MainActivity.showPanorama() {
    val view = overlay() ?: return
    view.visibility = if (panoramaMode && !isVideoMode) View.VISIBLE else View.GONE
    view.show(panoramaSweep, when {
        panoramaExposing -> PanoramaOverlay.Phase.EXPOSING
        panoramaSweepBusy -> PanoramaOverlay.Phase.SAVING
        panoramaSweep != null -> PanoramaOverlay.Phase.AIM
        else -> PanoramaOverlay.Phase.IDLE
    })
    findViewById<TextView>(R.id.panoramaQuick)?.apply {
        text = if (panoramaMode) "PANORAMA\nON" else "PANORAMA\nOFF"
        contentDescription = if (panoramaMode) "Panorama on. Tap to turn off." else "Panorama off. Tap to turn on."
        setQuickTileState(this, panoramaMode)
    }
    findViewById<View>(R.id.shutter)?.contentDescription = if (!panoramaMode) "Capture RAW photo"
        else if (panoramaSweep == null) "Start panorama" else "Finish panorama"
}

/** Shutter in panorama mode: start, then finish. A long press takes the next shot right here, dot or not. */
internal fun MainActivity.panoramaShutter(longPress: Boolean) {
    val sweep = panoramaSweep
    if (sweep == null || longPress) panoramaSweepShot() else finishPanoramaSweep()
}

private fun MainActivity.panoramaSweepShot() {
    if (panoramaSweepBusy) return
    if (controller.flashStillMode() != RawCameraController.FlashStillMode.OFF) { setStatus("PANORAMA: TURN FLASH OFF"); return }
    val sweep = panoramaSweep ?: startPanoramaSweep() ?: return
    panoramaSweepBusy = true
    panoramaExposing = true
    val index = sweep.dotCount + 1
    val pressNanos = SystemClock.elapsedRealtimeNanos()
    val attitude = sweep.attitude()
    val gravity = sweep.gravityUp()
    val file = File(sweep.dir, BurstCrawStore.burstFileName(System.currentTimeMillis()))
    showPanorama()
    // The frames are in: the phone may move while they are written.
    controller.onPanoramaExposed = {
        runOnUiThread {
            if (panoramaSweep === sweep && panoramaExposing) {
                sweep.guide.addShot(attitude, gravity, controller.panoramaSweepOrientation())
                panoramaExposing = false
                findViewById<View>(R.id.shutter)?.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                showPanorama()
            }
        }
    }
    Thread({
        val stats = runCatching { controller.captureForwardBurstCraw(file) }
            .onFailure { Log.w(PanoramaSweep.TAG, "shot $index failed", it) }.getOrNull()
        val saved = stats != null && stats.framesWritten > 1
        if (saved) sweep.addDot(file, stats!!, pressNanos, controller.panoramaSweepOrientation()) else file.delete()
        Log.i(PanoramaSweep.TAG, "shot $index saved=$saved frames=${stats?.framesWritten} ms=${(SystemClock.elapsedRealtimeNanos() - pressNanos) / 1_000_000}")
        runOnUiThread {
            controller.onPanoramaExposed = null
            panoramaSweepBusy = false
            if (panoramaSweep !== sweep) { return@runOnUiThread }
            // Exposed but not written, or never exposed: the guide follows what is on disk.
            if (!saved && sweep.guide.count > sweep.dotCount) sweep.guide.undo()
            if (saved && panoramaExposing) sweep.guide.addShot(attitude, gravity, controller.panoramaSweepOrientation())
            panoramaExposing = false
            if (!saved) {
                if (sweep.dotCount == 0) { cancelPanoramaSweep("SHOT FAILED, TRY AGAIN"); return@runOnUiThread }
                setStatus("SHOT FAILED, TRY AGAIN")
            }
            if (panoramaSweepFinishPending || sweep.guide.isFull) finishPanoramaSweep() else showPanorama()
        }
    }, "PanoramaShot").start()
}

private fun MainActivity.startPanoramaSweep(): PanoramaSweep? {
    val focal = controller.focalPerSensorWidth()
    if (focal <= 0f) { setStatus("PANORAMA: LENS DATA MISSING"); return null }
    if (PanoramaJobs.root(this).usableSpace < MIN_FREE_BYTES) { setStatus("PANORAMA NEEDS 4 GB FREE"); return null }
    val stamp = java.text.SimpleDateFormat("yyyyMMdd_HHmmss_SSS", java.util.Locale.US).format(java.util.Date())
    val dir = File(PanoramaJobs.root(this), "PANO_$stamp")
    if (!dir.mkdirs()) { setStatus("PANORAMA FOLDER FAILED"); return null }
    val sweep = runCatching { PanoramaSweep(applicationContext, dir, controller.realtimeSensorTimestamps(), PanoramaGuide(focal.toDouble())) }
        .onFailure { Log.w(PanoramaSweep.TAG, "sweep start failed", it) }.getOrNull()
    if (sweep == null || !sweep.hasMotion) {
        sweep?.discard()
        dir.deleteRecursively()
        setStatus("PANORAMA NEEDS A GYROSCOPE")
        return null
    }
    controller.beginPanoramaSweep(PanoramaSweep.FRAMES_PER_DOT)
    panoramaSweep = sweep
    watchPanoramaAim(sweep, stillSince = 0L)
    return sweep
}

private const val MIN_FREE_BYTES = 4_000_000_000L

/** Fires the next shot when the phone rests on a dot. */
private fun MainActivity.watchPanoramaAim(sweep: PanoramaSweep, stillSince: Long) {
    window.decorView.postDelayed({
        if (panoramaSweep !== sweep || isDestroyed) return@postDelayed
        var since = stillSince
        if (!panoramaSweepBusy && sweep.guide.count > 0) {
            val forward = PanoramaGuide.forward(sweep.attitude())
            val aimed = sweep.guide.targets().any { V3.angleDegrees(PanoramaGuide.forward(it.attitude), forward) < PanoramaGuide.AIM_DEGREES }
            val now = SystemClock.uptimeMillis()
            if (!aimed || sweep.turnRate() > STILL_RATE) since = 0L
            else if (since == 0L) since = now
            else if (now - since >= STILL_MS) { since = 0L; panoramaSweepShot() }
        } else since = 0L
        watchPanoramaAim(sweep, since)
    }, 33L)
}

internal fun MainActivity.cancelPanoramaSweep(message: String = "PANORAMA CANCELLED") {
    val sweep = panoramaSweep ?: return
    panoramaSweep = null
    panoramaSweepFinishPending = false
    panoramaExposing = false
    controller.endPanoramaSweep()
    showPanorama()
    // A burst still being written loses its folder, then fails and deletes its own file.
    Thread({ sweep.discard() }, "PanoramaDiscard").start()
    setStatus(message)
}

/** Ends the sweep and queues its picture; waits for a shot that is still saving. */
internal fun MainActivity.finishPanoramaSweep() {
    val sweep = panoramaSweep ?: return
    if (panoramaSweepBusy) { panoramaSweepFinishPending = true; return }
    panoramaSweepFinishPending = false
    if (sweep.dotCount < 2) { cancelPanoramaSweep("PANORAMA NEEDS 2 SHOTS"); return }
    panoramaSweep = null
    val info = controller.endPanoramaSweep()
        .put("engine", PanoramaEngine.from(lensPreferences().getString(PanoramaEngine.PREF, null)).name)
        .put("format", captureFormat.name).put("developedFormat", developedFormat.name)
        .put("captureTimeMillis", System.currentTimeMillis())
    currentGpsLocation()?.let {
        info.put("gps", org.json.JSONObject().put("latitude", it.latitude).put("longitude", it.longitude)
            .put("altitude", it.altitudeMeters ?: org.json.JSONObject.NULL).put("time", it.timeMillis))
    }
    showPanorama()
    Thread({
        runCatching { sweep.finish(info) }
            .onSuccess { PanoramaJobs.enqueue(applicationContext, sweep.dir) }
            .onFailure { Log.w(PanoramaSweep.TAG, "sweep finish failed", it); runOnUiThread { setStatus("PANORAMA LOG FAILED") } }
    }, "PanoramaSweepFinish").start()
}
