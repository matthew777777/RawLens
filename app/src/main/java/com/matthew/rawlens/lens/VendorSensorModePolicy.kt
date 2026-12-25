// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Preserve the explicit high-rate Qualcomm mode across request templates.
 * Staged startup matches the reported Motorola Session -> live Request workflow. */
internal object VendorSensorModePolicy {
    const val CURRENT_MODE = "org.codeaurora.qcamera3.sensor_meta_data.current_mode"
    const val ZOOM_RATIO = "android.control.zoomRatio"
    private const val INSENSOR_ZOOM = "org.codeaurora.qcamera3.sessionParameters.EnableInsensorZoom"
    fun deferred(entry: VendorKeyEntry, fps: Int): Boolean = fps > 30 &&
        entry.enabled && entry.name.trim() == CURRENT_MODE &&
        entry.scope == VendorKeyScope.REQUEST && entry.type == VendorKeyType.INT &&
        entry.value.trim().toIntOrNull() == 8

    /**
     * Motorola Signature 6x: the tele's in-sensor zoom starts when a running stream goes from 1x to 2x. With 2x from the
     * first request the sensor stayed in its normal mode, without any zoom (RawLens Probe checks of 2026-12-25).
     */
    private fun zoomsLater(profile: VendorKeyProfile): Boolean = profile.entries.any {
        it.enabled && it.name.trim() == INSENSOR_ZOOM && it.value.trim() == "1" }

    /** Requests this profile must hold back until the first RAW frame. */
    private fun held(entry: VendorKeyEntry, profile: VendorKeyProfile): Boolean = deferred(entry, profile.rawPreviewFps) ||
        entry.enabled && entry.name.trim() == ZOOM_RATIO && entry.scope == VendorKeyScope.REQUEST && zoomsLater(profile)

    fun staged(profile: VendorKeyProfile): Boolean = profile.entries.any { held(it, profile) }

    fun startupProfile(profile: VendorKeyProfile, rawArrived: Boolean): VendorKeyProfile =
        if (rawArrived) profile else profile.copy(entries = profile.entries.filterNot { held(it, profile) })
}
