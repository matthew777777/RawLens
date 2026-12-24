// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.util.Log
import java.util.concurrent.Executors

/** The stored video look, as the next take and the running one use it. */
internal fun MainActivity.videoLook() = VideoLook(
    gainEv = encodedVideoGainPref(),
    tone = VideoLook.loadTone(lensPreferences()),
    saturation = encodedVideoSaturationPref(),
    vibrance = encodedVideoVibrancePref(),
    brilliance = encodedVideoBrilliancePref(),
)

/** Parsing a big cube and baking its intensity in takes too long for the UI thread. */
private object MonitorCube {
    val worker = Executors.newSingleThreadExecutor { r -> Thread(r, "VideoLutLoad").apply { isDaemon = true } }
    /** Id and intensity of [look]. UI thread. */
    var key: String? = null
    var look: PhotoLutLook? = null
    var loading: String? = null
}

/**
 * Show [look] wherever Encoded Video is on screen: the running take (live) and the idle
 * viewfinder. Outside Encoded Video this restores the photo look. UI thread.
 */
internal fun MainActivity.refreshVideoLook(look: VideoLook = videoLook()) {
    encodedVideoRecorder?.let { look.applyTo(it) }
    val camera = controllerIfReady ?: return
    if (!isVideoMode || !encodedVideoEnabled) {
        camera.setVideoLook(null)
        return
    }
    val profile = encodedVideoProfile()
    val library = EncodedVideoLutLibrary(this)
    val selected = if (profile == EncodedVideoProfile.SLOG3) library.selected else EncodedVideoLutLibrary.OFF
    val technical = selected == EncodedVideoLutLibrary.TECHNICAL
    var lut: PhotoLutLook? = null
    if (selected != EncodedVideoLutLibrary.OFF && !technical) {
        val intensity = library.intensity
        val key = "$selected/$intensity"
        // The same cube at its old strength stays up while the new one is baked.
        if (MonitorCube.key?.startsWith("$selected/") == true) lut = MonitorCube.look
        if (MonitorCube.key != key && MonitorCube.loading != key) {
            MonitorCube.loading = key
            val app = applicationContext
            MonitorCube.worker.execute {
                val loaded = runCatching {
                    EncodedVideoLutLibrary(app).load(selected)?.withIntensity(intensity)
                        ?.also { it.rgbaHalfBuffer() }
                        ?.let { PhotoLutLook(it, PhotoLutAdjustments(), name = selected) }
                }.onFailure { Log.w("VideoLook", "Monitor LUT unavailable", it) }.getOrNull()
                runOnUiThread {
                    MonitorCube.key = key
                    MonitorCube.look = loaded
                    if (MonitorCube.loading == key) MonitorCube.loading = null
                    if (!isFinishing && !isDestroyed) refreshVideoLook()
                }
            }
        }
    }
    camera.setVideoLook(VideoVfLook(profile, look, lut, technical))
}
