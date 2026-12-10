// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Follows PhotonCamera's "Quad Resolution" route (dev b2eff82: CaptureController
// getCameraOutputSize / getSupportedRawSizes, VendorTagUtils, per-sensor session type and
// tunable keys) with the OnePlus 13 values a user confirmed give 50 MP there.

package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.params.StreamConfigurationMap
import android.os.Build
import android.util.Size

/**
 * Full-resolution (Quad Bayer, remosaiced by the HAL) RAW on Qualcomm OPPO / OnePlus / realme
 * phones, the way PhotonCamera gets 50 MP on the OnePlus 13:
 *  - session type 32777 (0x8009, a Qualcomm vendor operating mode) instead of 0,
 *  - `org.codeaurora.qcamera3.sessionParameters.EnableIdealRAW` = 1 (byte),
 *    `...EnableXCFAOptimization` = 1 (byte) and `...RawCbSourceType` = 1 (int) on every request
 *    (PhotonCamera's "Capture" init, i.e. request keys, not session parameters),
 *  - the largest RAW_SENSOR size any table lists (regular, high-resolution, maximum-resolution,
 *    vendor StreamConfigurations / raw.size), on a reader with usage 0x100000.
 *
 * Unlike [OppoNativeFullRes] (the sensor's own quad mosaic via the engineer-camera mode) the
 * HAL returns an ordinary Bayer frame here. Gated to the family + a setting; a lens with no
 * hidden full-size RAW keeps its normal session.
 */
internal object QualcommQuadRes {
    /** PhotonCamera "Session Type" on the OnePlus 13 main sensor. */
    const val SESSION_MODE = 32777

    private const val PREFIX = "org.codeaurora.qcamera3.sessionParameters."

    val keys = VendorKeyProfile(listOf(
        VendorKeyEntry(PREFIX + "EnableIdealRAW", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"),
        VendorKeyEntry(PREFIX + "EnableXCFAOptimization", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"),
        VendorKeyEntry(PREFIX + "RawCbSourceType", VendorKeyType.INT, VendorKeyScope.REQUEST, "1"),
    ))

    fun supported(): Boolean = OppoNativeFullRes.family()

    fun enabled(context: Context): Boolean = supported() && preferences(context).getBoolean("enabled", false)

    fun setEnabled(context: Context, enabled: Boolean) {
        preferences(context).edit().putBoolean("enabled", enabled).apply()
    }

    private fun preferences(context: Context) =
        context.getSharedPreferences("qualcomm_quad_res", Context.MODE_PRIVATE)

    /** The lens's own vendor operating mode wins; otherwise PhotonCamera's 32777. */
    fun sessionMode(lensMode: Int): Int = if (lensMode != 0) lensMode else SESSION_MODE

    /**
     * Largest RAW_SENSOR size from every table PhotonCamera's Quad Res path reads, when it is a
     * full-size mode (>= 30 MP); null keeps a lens without one on its normal binned session.
     */
    fun size(characteristics: CameraCharacteristics, map: StreamConfigurationMap): Size? {
        if (characteristics.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) return null
        val regular = map.getOutputSizes(ImageFormat.RAW_SENSOR).orEmpty()
        val sizes = buildList {
            addAll(regular)
            addAll(map.getHighResolutionOutputSizes(ImageFormat.RAW_SENSOR).orEmpty())
            if (Build.VERSION.SDK_INT >= 31) {
                characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                    ?.getOutputSizes(ImageFormat.RAW_SENSOR)?.let { addAll(it) }
                // PhotonCamera: an ULTRA_HIGH_RESOLUTION sensor's max-resolution active array is the
                // RAW target even when no stream table lists it.
                val uhr = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                    ?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR) == true
                if (uhr) {
                    val active = characteristics.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE_MAXIMUM_RESOLUTION)
                    if (active != null && !active.isEmpty) add(Size(active.width(), active.height()))
                    else characteristics.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE_MAXIMUM_RESOLUTION)?.let { add(it) }
                }
            }
            // Android 16 filters vendor characteristics out of getKeys() and the hidden-API
            // exemption is denied there, so PhotonCamera's vendor StreamConfigurations scan finds
            // nothing (OnePlus 13 2026-12-09: Quad Res silently stayed 12.5 MP). The Qualcomm
            // sensor-mode table is read by name and lists the 50 MP mode (8192x6144 there).
            OppoNativeFullRes.tableFullSize(characteristics)?.let { add(it) }
            for (key in characteristics.keys) {
                if (!key.name.contains("StreamConfigurations") && !key.name.contains("raw.size")) continue
                when (val value = runCatching { characteristics.get(key) }.getOrNull()) {
                    is Size -> add(value)
                    is IntArray -> if (key.name.contains("raw.size")) {
                        for (index in 0..(value.size - 2) step 2) add(Size(value[index], value[index + 1]))
                    } else {
                        for (index in 0..(value.size - 4) step 4) {
                            // {format, width, height, direction}: outputs only.
                            if (value[index] == ImageFormat.RAW_SENSOR && value[index + 3] == 0) {
                                add(Size(value[index + 1], value[index + 2]))
                            }
                        }
                    }
                }
            }
        }
        val area = { s: Size -> s.width.toLong() * s.height }
        return sizes.filter { it.width > 0 && it.height > 0 }.maxByOrNull(area)
            ?.takeIf { area(it) >= 30_000_000L }
    }
}
