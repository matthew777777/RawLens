// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.params.StreamConfigurationMap
import android.os.Build
import android.util.Size

internal object XiaomiUltraRaw50 {
    const val SESSION_MODE = 36890

    fun is13Ultra(device: String? = Build.DEVICE): Boolean = device.equals("ishtar", ignoreCase = true)

    /** POCO F7 (onyx): 50 MP main sensor only. No session mode — the full-res readout is selected
     * per still by [VendorSensorModePolicy.CURRENT_MODE] row 0 (PhotonCamera/rawr Xiaomi recipe);
     * mode 0 without that key configured the stream but left the sensor binned (2026-12-13). */
    fun isPocoF7(device: String? = Build.DEVICE): Boolean = device.equals("onyx", ignoreCase = true)

    /**
     * 14 Ultra (aurora: [SESSION_MODE] required, field-proven), 13 Ultra (ishtar: no session mode,
     * its own request keys, [XiaomiRawRequestKeys]) and POCO F7 (onyx: no session mode, row key).
     */
    fun supported(device: String? = Build.DEVICE): Boolean = device?.lowercase() in setOf("aurora", "ishtar", "onyx")

    /** Session mode the phone needs, or [fallback] (the lens's own). Only the 14 Ultra gets [SESSION_MODE]. */
    fun sessionMode(fallback: Int, device: String? = Build.DEVICE): Int = when {
        device.equals("aurora", ignoreCase = true) -> SESSION_MODE
        else -> withoutUltraMode(fallback, device)
    }

    /** Only aurora refuses to configure without [SESSION_MODE]. */
    fun requiresSessionMode(device: String? = Build.DEVICE): Boolean =
        device.equals("aurora", ignoreCase = true)

    /** [fallback] with the 14 Ultra's mode removed on phones that must not get it (13 Ultra, POCO F7). */
    fun withoutUltraMode(fallback: Int, device: String? = Build.DEVICE): Int =
        if ((is13Ultra(device) || isPocoF7(device)) && fallback == SESSION_MODE) 0 else fallback

    fun enabled(context: Context): Boolean =
        supported() && preferences(context).getBoolean("enabled", false)

    /** 14 Ultra logcat: a repeating 8192x6144 RAW target kills the HAL within 0.5 s on every lens. */
    fun stillOnly(size: Size?): Boolean =
        supported() && size != null && size.width.toLong() * size.height >= 47_000_000L

    /**
     * 13 Ultra: named as the camera app, the HAL writes live RAW at 8192x6144 whatever the stream size. A
     * 4096x3072 buffer then aborts it ("grallocBufferSize 25165824 is less than TotalSize 100663296", phone log
     * 2026-12-10), so the camera-app keys belong to full-size sessions only.
     */
    fun cameraAppKeysAllowed(fullSizeSession: Boolean, device: String? = Build.DEVICE): Boolean =
        fullSizeSession || !is13Ultra(device)

    fun setEnabled(context: Context, enabled: Boolean) {
        preferences(context).edit().putBoolean("enabled", enabled).apply()
    }

    private fun preferences(context: Context) =
        context.getSharedPreferences("xiaomi_ultra_raw50", Context.MODE_PRIVATE)

    // PhotonCamera's Quad Bayer path checks the high-resolution and vendor stream tables.
    fun size(characteristics: CameraCharacteristics, map: StreamConfigurationMap): Size? {
        if (characteristics.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) return null
        val sizes = buildList {
            addAll(map.getOutputSizes(ImageFormat.RAW_SENSOR).orEmpty())
            addAll(map.getHighResolutionOutputSizes(ImageFormat.RAW_SENSOR).orEmpty())
            for (key in characteristics.keys) {
                if (!key.name.contains("StreamConfigurations") && !key.name.contains("raw.size")) continue
                when (val value = runCatching { characteristics.get(key) }.getOrNull()) {
                    is Size -> add(value)
                    is IntArray -> for (index in 0..(value.size - 4) step 4) {
                        if (value[index] == ImageFormat.RAW_SENSOR && value[index + 3] == 0) {
                            add(Size(value[index + 1], value[index + 2]))
                        }
                    }
                }
            }
        }
        return sizes.filter { it.width > 0 && it.height > 0 && it.width.toLong() * it.height in 47_000_000L..52_000_000L }
            .maxByOrNull { it.width.toLong() * it.height }
            // The Ultra accepts this reader even where no table lists it (PlainCamX field report).
            // POCO F7: cam0's sensor-mode table lists 8192x6144 (modes 0/1) but its 8 MP ultra-wide
            // does not, so there the fallback is a table-listed >= 30 MP mode only — the ultra-wide
            // keeps its normal session.
            ?: if (isPocoF7()) OppoNativeFullRes.tableFullSize(characteristics) else Size(8192, 6144)
    }

}

internal object XiaomiRawRequestKeys {
    fun supported(): Boolean = Build.MANUFACTURER.equals("Xiaomi", ignoreCase = true)

    private val previewKeys = VendorKeyProfile(listOf(
        VendorKeyEntry("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING, VendorKeyScope.REQUEST, "com.android.camera")
    ))
    private val qualcommStill = VendorKeyProfile(previewKeys.entries +
        VendorKeyEntry("xiaomi.remosaic.enabled", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"))
    private val mediatekStill = VendorKeyProfile(previewKeys.entries +
        VendorKeyEntry("com.mediatek.control.capture.remosaicenable", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "1"))
    // Field report (14 Ultra): mode 36890 + 8192x6144 + remosaic is the required set; no clientName.
    private val ultra = VendorKeyProfile(listOf(
        VendorKeyEntry("xiaomi.remosaic.enabled", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1")))

    // 13 Ultra: PhotonVidCam 67f06087 ("50MP working without changing package name"). The HAL wants the
    // camera app's name and module on the preview and on the still, and both remosaic keys on the still.
    private val ultra13Preview = VendorKeyProfile(previewKeys.entries +
        VendorKeyEntry("xiaomi.app.module", VendorKeyType.INT_ARRAY, VendorKeyScope.REQUEST, "65535"))
    private val ultra13Still = VendorKeyProfile(ultra13Preview.entries + ultra.entries +
        VendorKeyEntry("xiaomi.quadcfa.enabled", VendorKeyType.BYTE, VendorKeyScope.REQUEST, "1"))

    fun previewKeys(ultraPreset: Boolean, device: String? = Build.DEVICE): VendorKeyProfile = when {
        !ultraPreset -> previewKeys
        XiaomiUltraRaw50.is13Ultra(device) -> ultra13Preview
        // POCO F7: named as the camera app on the preview, no module key.
        XiaomiUltraRaw50.isPocoF7(device) -> previewKeys
        else -> VendorKeyProfile()
    }

    private val remosaic = VendorKeyProfile(qualcommStill.entries.drop(1) + mediatekStill.entries.drop(1))

    /** Any phone's full-size still: keys the camera does not know are skipped when applied. */
    fun genericStillKeys(): VendorKeyProfile = remosaic

    fun stillKeys(ultraPreset: Boolean, device: String? = Build.DEVICE): VendorKeyProfile {
        if (ultraPreset) return when {
            XiaomiUltraRaw50.is13Ultra(device) -> ultra13Still
            // POCO F7: generic Qualcomm set + the sensor-mode row that selects the full-res
            // readout (without it the sensor stays binned in the 8192 buffer, 2026-12-13).
            XiaomiUltraRaw50.isPocoF7(device) -> VendorKeyProfile(qualcommStill.entries +
                VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT_ARRAY,
                    VendorKeyScope.REQUEST, "0"))
            else -> ultra
        }
        val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MANUFACTURER else ""
        return when {
            soc.equals("MediaTek", ignoreCase = true) ||
                Build.HARDWARE.startsWith("mt", ignoreCase = true) -> mediatekStill
            soc.equals("Qualcomm", ignoreCase = true) ||
                Build.HARDWARE.equals("qcom", ignoreCase = true) -> qualcommStill
            else -> previewKeys
        }
    }
}
