// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.hardware.HardwareBuffer

/**
 * Consumer usage of the main RAW ImageReader.
 *
 * PhotonCamera (dev + vulkan branches, CaptureController.UpdateCameraCharacteristics) builds its
 * RAW reader with usage 0x00100000 on every brand except oppo/vivo/oneplus/realme/iqoo/nothing/
 * google. That bit is GRALLOC_USAGE_RENDERSCRIPT, which cameraserver treats as a non-flexible
 * consumer (SessionConfigurationUtils::createSurfaceFromGbp), so it skips the stream-map size
 * lookup that fails with "No supported stream configurations with format 0x20" on Samsung
 * phones whose map hides RAW_SENSOR (Galaxy M35). The HAL then decides, and Samsung's accepts.
 */
object RawReaderUsage {
    private const val PREFS = "raw_reader_usage"
    private const val KEY = "mode"

    /** GRALLOC_USAGE_RENDERSCRIPT, as PhotonCamera passes it. */
    const val PHOTON_USAGE = 0x00100000L

    enum class Mode(val label: String) {
        AUTO("Auto"),
        STANDARD("Standard (no usage flags)"),
        PHOTON("PhotonCamera (0x100000)"),
        GPU_DATA_BUFFER("GPU data buffer")
    }

    fun mode(context: Context): Mode =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, null)
            ?.let { name -> Mode.entries.firstOrNull { it.name == name } } ?: Mode.AUTO

    fun setMode(context: Context, mode: Mode) =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, mode.name).apply()

    /**
     * Usage override for the RAW reader, or null to keep the caller's own choice.
     * [rawAdvertised] = the stream map lists RAW_SENSOR for this camera.
     * [baseUsage] = the usage the caller would otherwise pass (kept so GPU import still works).
     */
    /** RAW_SENSOR reader for the video recorders, with the same usage rule as the photo session. */
    fun videoReader(
        context: Context?,
        cameraManager: android.hardware.camera2.CameraManager,
        cameraId: String,
        width: Int,
        height: Int,
        maxImages: Int,
        /** The size is in no public list: only this flag makes the camera take it, as in RawLens Probe. */
        unlisted: Boolean = false,
        /** GLES will read the buffers ([RawGpuCopy]); Adreno refuses them without this flag. */
        gpuData: Boolean = false
    ): android.media.ImageReader {
        val format = android.graphics.ImageFormat.RAW_SENSOR
        if (unlisted) return android.media.ImageReader.newInstance(width, height, format, maxImages, RawSizePreferenceStore.VENDOR_READER_USAGE)
        val usage = context?.let { ctx ->
            val advertised = runCatching {
                cameraManager.getCameraCharacteristics(cameraId)
                    .get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                    ?.getOutputSizes(format)?.isNotEmpty() == true
            }.getOrDefault(true)
            if (gpuData && advertised && mode(ctx) == Mode.AUTO &&
                HardwareBuffer.isSupported(width, height, format, 1, SessionRecoveryPolicy.DATA_READER_USAGE))
                SessionRecoveryPolicy.DATA_READER_USAGE
            else override(mode(ctx), advertised, HardwareBuffer.USAGE_CPU_READ_OFTEN)
        }
        return if (usage != null) android.media.ImageReader.newInstance(width, height, format, maxImages, usage)
        else android.media.ImageReader.newInstance(width, height, format, maxImages)
    }

    fun override(mode: Mode, rawAdvertised: Boolean, baseUsage: Long): Long? = when (mode) {
        Mode.AUTO -> if (rawAdvertised) null else baseUsage or PHOTON_USAGE
        Mode.STANDARD -> null
        Mode.PHOTON -> baseUsage or PHOTON_USAGE
        Mode.GPU_DATA_BUFFER -> HardwareBuffer.USAGE_GPU_DATA_BUFFER
    }
}
