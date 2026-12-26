// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.provider.Settings
import android.view.Surface

/**
 * [LensPhoto.samsungShot]: a full-size RAW beside a full-size JPEG in a session set up like Samsung's own camera. On a Galaxy M35
 * (Exynos 1380, Android 17) this gave 10 of 10 real 8160x6120 RAWs on camera 0, while asking for that RAW alone, or for this on the
 * combined camera 23, restarted the whole phone (RawLens Probe, 2026-12-26). So outputs, order, waits and keys stay exactly as
 * proven: the phone's own exposure and focus, and one photo per session.
 */
internal object SamsungShot {
    /** The preview runs this long, then rests this long before the photo. */
    const val WARM_MS = 1200L
    const val REST_MS = 400L
    const val CAMERA = "0"

    /** Session and every request. */
    val CLIENT = "samsung.android.control.cameraClient" to 4
    /** The photo alone: the sensor reads all its pixels instead of an enlarged 12 MP picture. */
    val still = VendorKeyProfile(listOf(VendorKeyEntry("samsung.android.control.dynamicShotHint", VendorKeyType.INT, VendorKeyScope.REQUEST, "8")))

    /** The only phone and camera where it is known to be safe. */
    fun proven(cameraId: String?, model: String = Build.MODEL.orEmpty()): Boolean = cameraId == CAMERA && model.trim().startsWith("SM-M356")

    /** The outputs of one photo session around [raw]; nobody reads the others. */
    class Streams(photo: LensPhoto, raw: Surface, private val handler: Handler) : AutoCloseable {
        private val readers = ArrayList<ImageReader>()
        val outputs: List<OutputConfiguration>
        val preview: List<Surface>
        val still: List<Surface>

        init {
            fun reader(width: Int, height: Int, format: Int, images: Int): Surface =
                (if (format == ImageFormat.PRIVATE) ImageReader.newInstance(width, height, format, images, HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE)
                else ImageReader.newInstance(width, height, format, images)).also { r ->
                    readers += r
                    r.setOnImageAvailableListener({ while (true) (runCatching { it.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
                }.surface
            try {
                val screen = reader(1440, 1080, ImageFormat.PRIVATE, 4)
                val readable = reader(1440, 1080, ImageFormat.YUV_420_888, 3)
                val jpeg = reader(photo.width, photo.height, ImageFormat.JPEG, 2)
                val yuv = reader(photo.width, photo.height, ImageFormat.YUV_420_888, 2)
                val small = reader(320, 240, ImageFormat.YUV_420_888, 2)
                outputs = listOf(SamsungOutput.of(screen, SamsungOutput.PREVIEW), SamsungOutput.of(readable, SamsungOutput.PREVIEW),
                    SamsungOutput.of(jpeg, SamsungOutput.PICTURE), SamsungOutput.of(yuv, SamsungOutput.PICTURE),
                    SamsungOutput.of(small, SamsungOutput.THUMBNAIL), SamsungOutput.of(raw, SamsungOutput.PICTURE))
                preview = listOf(screen, readable)
                still = listOf(jpeg, raw)
            } catch (e: Exception) { close(); throw e }
        }

        override fun close() {
            readers.forEach { r -> r.setOnImageAvailableListener(null, null); runCatching { r.close() } }
            readers.clear()
        }
    }

    private const val PREFS = "samsung_shot"
    private const val BOOT = "boot"
    private const val TIME = "time"
    private const val STOPPED = "stopped"
    private const val SOON_MS = 300_000L

    private fun boots(context: Context) = Settings.Global.getInt(context.contentResolver, Settings.Global.BOOT_COUNT, 0)

    /** Marks a photo as begun, on the disk: a phone that restarts leaves the mark. */
    fun begin(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putInt(BOOT, boots(context)).putLong(TIME, System.currentTimeMillis()).commit()
    }

    fun end(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().remove(BOOT).remove(TIME).apply()
    }

    /** True for good once a photo restarted this phone. */
    fun stopped(context: Context): Boolean {
        val p = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        if (p.getBoolean(STOPPED, false)) return true
        if (!p.contains(TIME)) return false
        val booted = System.currentTimeMillis() - android.os.SystemClock.elapsedRealtime()
        if (!restarted(p.getInt(BOOT, 0), boots(context), p.getLong(TIME, 0L), booted)) return false
        p.edit().putBoolean(STOPPED, true).commit()
        return true
    }

    /** Pure: did the phone go down during the photo? A restart long after an app that was closed says nothing. */
    fun restarted(bootThen: Int, bootNow: Int, began: Long, bootedAt: Long): Boolean = bootNow != bootThen && bootedAt - began in -10_000L..SOON_MS
}
