// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.params.StreamConfigurationMap
import android.os.Build
import android.util.Size

internal object SamsungRawCompatibility {
    private const val MAX_PREVIEW_PIXELS = 30_000_000L
    private const val MIN_LENS_PIXELS = 1_500_000L

    val enabled: Boolean
        get() = Build.BRAND.equals("samsung", ignoreCase = true)

    /**
     * Galaxy phones with Samsung's own chip: asking their camera for RAW 8160x6120 restarted a whole Galaxy M35 and a
     * Galaxy S24, and no other size above the normal one was accepted (RawLens Probe logs, 2026-12-24).
     * One way is safe on the M35: [SamsungShot].
     */
    val exynos: Boolean by lazy {
        enabled && (Build.HARDWARE.orEmpty().let { it.startsWith("s5e", ignoreCase = true) || it.startsWith("exynos", ignoreCase = true) } ||
            Build.VERSION.SDK_INT >= 31 && Build.SOC_MANUFACTURER.equals("samsung", ignoreCase = true))
    }

    /** A Mate 50 lists no RAW for its ultra-wide and tele, but the ultra-wide delivers it (RawLens Probe, 2026-12-25). */
    private val huawei: Boolean
        get() = Build.MANUFACTURER.equals("huawei", ignoreCase = true)

    /** RawLens asks such lenses for RAW by itself. */
    val takesHidden: Boolean
        get() = enabled || huawei

    /** Huawei's tiny extra sensors (0.4 and 0.8 MP on a Mate 50) claim RAW too: asking them stops the camera service. */
    fun tinyHelper(c: CameraCharacteristics): Boolean = huawei && runCatching {
        c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.RAW_SENSOR).isNullOrEmpty() &&
            sensorSize(c)?.let { it.width.toLong() * it.height < MIN_LENS_PIXELS } == true
    }.getOrDefault(false)

    private fun sensorSize(c: CameraCharacteristics): Size? =
        (c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE))
            ?.let { Size(it.width(), it.height()) }

    fun trialSize(characteristics: CameraCharacteristics): Size? {
        if (!takesHidden) return null
        return runCatching {
            characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.let { trialSize(characteristics, it) }
        }.getOrNull()
    }

    // A preview size is a candidate for a RAW_SENSOR buffer. The camera HAL
    // still has to accept the session and deliver a real RAW image.
    fun trialSize(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap
    ): Size? {
        if (!takesHidden || tinyHelper(characteristics)) return null
        return hiddenSize(characteristics, map)
    }

    /** The same on any brand (RawLens Probe): null when the camera describes no Bayer sensor. */
    fun hiddenSize(
        characteristics: CameraCharacteristics,
        map: StreamConfigurationMap
    ): Size? {
        return runCatching {
            val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            if (cfa == null || cfa !in CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB..
                CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_BGGR
            ) return null
            if (characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN) == null ||
                (characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 0) <= 0
            ) return null
            // The sensor's own size: a Mate 50's tele is 4000x3000, its largest JPEG 4096x3072. Samsung keeps what worked there.
            if (!enabled) sensorSize(characteristics)?.takeIf { it.width.toLong() * it.height in 1..MAX_PREVIEW_PIXELS }?.let { return it }
            sequenceOf(ImageFormat.JPEG, ImageFormat.YUV_420_888).firstNotNullOfOrNull { format ->
                map.getOutputSizes(format)
                    ?.filter {
                        it.width > 0 && it.height > 0 &&
                            it.width.toLong() * it.height <= MAX_PREVIEW_PIXELS
                    }
                    ?.maxByOrNull { it.width.toLong() * it.height }
            }
        }.getOrNull()
    }
}
