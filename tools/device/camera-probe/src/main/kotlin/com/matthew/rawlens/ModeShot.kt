// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * One RAW picture and one dark frame of the sensor mode a camera runs, in one session, at the same ISO. The dark frame is
 * the shortest exposure the camera has: hundreds of times darker than the picture, so its middle code is the black level
 * without anyone covering the lens. The picture is saved as a DNG with that black level.
 */
internal object ModeShot {
    private const val TAG = "ModeShot"
    private const val MODE = "com.qti.sensorbps.mode_index"
    private const val CAPABILITY = "com.qti.sensorbps.capability"
    private const val AE_MS = 1800L
    private const val WAIT_MS = 7000L
    private const val START = 3
    private const val DARK = 5
    private const val LIGHT = 7
    private const val BUFFERS = 4

    data class Exposure(val ns: Long, val iso: Int, /** Diopters; every picture of a test keeps the first one's focus. */ val focus: Float? = null)

    /** A phone whose deeper modes answer to a plain request: camera, and mode number with its size. */
    class Deep(val camera: String, val modes: List<Triple<Int, Int, Int>>)

    /** Xiaomi 14, run of 2026-12-24: these gave codes in steps of 1, its normal mode 2 only 10 bits stored as 14. */
    fun deep(): Deep? = if (Build.DEVICE != "houji") null else
        Deep("0", listOf(Triple(5, 4096, 3072), Triple(20, 4096, 3072), Triple(14, 4096, 2304), Triple(27, 4096, 2304)))

    /** Codes of one colour position of the 2x2 cell. [low] and [high]: all but one in a thousand pixels lie between them. */
    data class Codes(val min: Int, val low: Int, val middle: Int, val high: Int, val max: Int, val noise: Double)

    class Stats(val cell: List<Codes>, /** 16 = 10 bits stored as 14. */ val step: Int) {
        val noise: Double get() = cell.map { it.noise }.average()
    }

    class Shot(/** Sensor mode of every frame in order, "?" = not said. */ val modes: List<String>, val mode: String?, val exposure: Exposure?,
               val width: Int, val height: Int, val light: Stats?, val dark: Stats?, val block: Int, val fill: String,
               val reportedBlack: String, val reportedWhite: Int?, val dng: File?, val error: String?,
               /** Qualcomm's own flags of the mode: they tell a DCG mode from a normal one. */ val capability: String? = null,
               /** Black per cell position, the light left in the dark frame taken out. */ val black: List<Int>? = null) {
        val white: Int get() = whiteOf(light, dark)
    }

    /** Pure: 10-bit codes end at 1023, 12-bit at 4095, 14-bit at 16383; a black level says which even when the picture is dim. */
    fun whiteOf(light: Stats?, dark: Stats?): Int {
        // Two colours ending at the same code are clipped there: a Motorola Signature's DCG mode ends at 15408.
        light?.cell?.map { it.max }?.sortedDescending()?.let { if (it[0] == it[1] && it[0] > 1000) return it[0] }
        val top = listOfNotNull(light, dark).flatMap { it.cell }.maxOfOrNull { it.max } ?: 0
        return listOf(1023, 4095, 16383).firstOrNull { top <= it } ?: 65535
    }

    /** Pure: the shortest exposure still sees some light in the sun; two exposures of one scene tell how much. */
    fun blackOf(light: Stats, lightNs: Long, dark: Stats, darkNs: Long): List<Int> = light.cell.zip(dark.cell) { l, d ->
        if (lightNs <= darkNs) d.middle else Math.round(d.middle - (l.middle - d.middle) * darkNs.toDouble() / (lightNs - darkNs)).toInt()
    }

    /** Pure: codes of a frame of [width] x [height], every second 2x2 cell both ways. */
    fun stats(pixels: ByteBuffer, stride: Int, width: Int, height: Int): Stats {
        val b = pixels.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val count = Array(4) { IntArray(65536) }
        var bits = 0; val first = b.getShort(0).toInt() and 0xffff
        for (y in 0 until height - 1 step 4) for (x in 0 until width - 1 step 4) for (c in 0..3) {
            val v = b.getShort((y + c / 2) * stride + (x + c % 2) * 2).toInt() and 0xffff
            count[c][v]++; bits = bits or (v xor first)
        }
        return Stats(count.map(::codes), if (bits == 0) 1 else bits.takeLowestOneBit())
    }

    private fun codes(count: IntArray): Codes {
        val n = count.sumOf { it.toLong() }
        fun at(share: Double): Int {
            val want = (n * share).toLong().coerceAtMost(n - 1); var seen = 0L
            for (v in count.indices) { seen += count[v]; if (seen > want) return v }
            return count.lastIndex
        }
        val low = at(0.001); val high = at(0.999); val middle = at(0.5)
        // Hot pixels are not read noise.
        var sum = 0.0; var square = 0.0; var used = 0L
        for (v in low..high) { val k = count[v]; sum += v.toDouble() * k; square += v.toDouble() * v * k; used += k }
        val mean = sum / used
        return Codes(count.indexOfFirst { it > 0 }, low, middle, high, count.indexOfLast { it > 0 }, Math.sqrt(maxOf(0.0, square / used - mean * mean)))
    }

    /** Where the picture sits in the buffer. */
    class Area(val width: Int, val height: Int, val stride: Int, val text: String)

    /**
     * Pure: a HAL that runs a half-size mode for a full-size buffer packs that frame, with its own shorter rows, into the
     * first quarter; a wide mode in a 4:3 buffer leaves the last rows empty.
     */
    fun area(pixels: ByteBuffer, stride: Int, width: Int, height: Int): Area {
        val b = pixels.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        fun filled(y: Int): Boolean = (0 until 64).count { b.getShort(y * stride + width / 64 * it * 2).toInt() != 0 } >= 32
        var last = height - 1
        while (last > 0 && !filled(last)) last--
        val rows = (last + 1) and 1.inv()
        return when {
            kotlin.math.abs(rows - height / 4) <= 8 && width >= 6000 -> Area(width / 2, height / 2, stride / 2, "a ${width / 2}x${height / 2} picture packed into the first quarter")
            rows < height - 8 -> Area(width, rows, stride, "$rows of $height rows filled")
            else -> Area(width, height, stride, "buffer full")
        }
    }

    /**
     * [keys] are set from frame [START] on, or with [keysInSession] from the session's start. [exposure] null: the phone
     * chooses it first. [want]: the sensor mode whose frames count, when it appears. [videoSession]: the session type to use
     * with a 1080p video stream running along (0 = an ordinary session, RAW alone). Never throws for a camera that fails.
     */
    @SuppressLint("MissingPermission")
    fun take(context: Context, cameraId: String, width: Int, height: Int, unlisted: Boolean, keys: List<VendorKeyEntry> = emptyList(),
             keysInSession: Boolean = false, exposure: Exposure? = null, want: String? = null, dng: File? = null, videoSession: Int = 0): Shot {
        val thread = HandlerThread("mode-shot").apply { start() }
        val handler = Handler(thread.looper)
        val lost = AtomicReference<String>()
        val modes = ArrayList<String>()
        var device: CameraDevice? = null; var session: CameraCaptureSession? = null; var reader: ImageReader? = null; var video: ImageReader? = null
        var light: Pair<Image, TotalCaptureResult>? = null; var dark: Pair<Image, TotalCaptureResult>? = null
        var used = exposure
        fun failed(why: String) = Shot(modes, null, used, 0, 0, null, null, 0, "", "", null, null, why)
        try {
            val manager = context.getSystemService(CameraManager::class.java)
            val chars = manager.getCameraCharacteristics(cameraId)
            val opened = CountDownLatch(1)
            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { device = d; opened.countDown() }
                override fun onDisconnected(d: CameraDevice) { lost.set("the camera was disconnected"); d.close(); opened.countDown() }
                override fun onError(d: CameraDevice, code: Int) { lost.set("camera error $code"); d.close(); opened.countDown() }
            }, handler)
            if (!opened.await(5, TimeUnit.SECONDS)) return failed("the camera did not open")
            val cam = device ?: return failed(lost.get() ?: "the camera did not open")
            val usage = if (unlisted) RawSizePreferenceStore.VENDOR_READER_USAGE else HardwareBuffer.USAGE_CPU_READ_OFTEN
            val images = ImageReader.newInstance(width, height, ImageFormat.RAW_SENSOR, BUFFERS, usage).also { reader = it }
            if (videoSession != 0) video = ImageReader.newInstance(1920, 1080, ImageFormat.PRIVATE, 4, HardwareBuffer.USAGE_VIDEO_ENCODE).apply {
                setOnImageAvailableListener({ r -> while (true) (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
            }
            val profile = VendorKeyProfile(keys)
            val ready = CountDownLatch(1)
            val config = SessionConfiguration(videoSession, listOfNotNull(images, video).map { OutputConfiguration(it.surface) }, { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; ready.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
                })
            if (keysInSession) VendorKeyApply.buildSessionParameters(cam, profile, chars, { Log.d(TAG, it) }).first?.let(config::setSessionParameters)
            cam.createCaptureSession(config)
            if (!ready.await(5, TimeUnit.SECONDS)) return failed("session timed out")
            val s = session ?: return failed("session refused")

            val results = ConcurrentHashMap<Long, TotalCaptureResult>(); val failures = AtomicInteger()
            val newest = AtomicReference<TotalCaptureResult>()
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(c: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    newest.set(result); result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] = result }
                }
                override fun onCaptureFailed(c: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) { failures.incrementAndGet() }
            }
            fun request() = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(images.surface); video?.let { addTarget(it.surface) } }
            if (used == null) {
                s.setRepeatingRequest(request().build(), callback, handler)
                val end = SystemClock.elapsedRealtime() + AE_MS
                while (SystemClock.elapsedRealtime() < end) images.acquireNextImage()?.close() ?: Thread.sleep(3)
                s.stopRepeating()
                Thread.sleep(300)
                while (true) (images.acquireNextImage() ?: break).close()
                val r = newest.get() ?: return failed(lost.get() ?: "no frame arrived")
                used = Exposure(r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return failed("no exposure time reported"), r.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100,
                    r.get(CaptureResult.LENS_FOCUS_DISTANCE))
                failures.set(0)
            }
            val shot = used!!
            val shortest = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.lower ?: 10_000L
            fun manual(ns: Long, withKeys: Boolean) = request().apply {
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns); set(CaptureRequest.SENSOR_SENSITIVITY, shot.iso)
                shot.focus?.let { set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF); set(CaptureRequest.LENS_FOCUS_DISTANCE, it) }
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(33_333_333L, shot.ns))
                if (withKeys && keys.isNotEmpty()) VendorKeyApply.applyRequestKeys(this, profile, chars, null) { Log.d(TAG, it) }
            }
            val requests = List(START) { manual(shot.ns, keysInSession).build() } + List(DARK) { manual(shortest, true).build() } +
                List(LIGHT) { manual(shot.ns, true).build() }
            s.captureBurst(requests, callback, handler)

            fun modeOf(r: TotalCaptureResult) = SensorModeProbe.keysOf(r, chars).firstOrNull { it.name == MODE }?.let { SensorModeProbe.valueText(r, it) } ?: "?"
            // The last frame of each kind counts, one in the wanted mode before any other.
            fun better(new: TotalCaptureResult, old: Pair<Image, TotalCaptureResult>?) = old == null || want == null || modeOf(new) == want || modeOf(old.second) != want
            var quiet = SystemClock.elapsedRealtime()
            while (modes.size + failures.get() < requests.size && lost.get() == null && SystemClock.elapsedRealtime() - quiet < WAIT_MS) {
                val img = images.acquireNextImage() ?: run { Thread.sleep(3); null } ?: continue
                quiet = SystemClock.elapsedRealtime()
                var r = results[img.timestamp]
                while (r == null && lost.get() == null && SystemClock.elapsedRealtime() - quiet < 2000) { Thread.sleep(3); r = results[img.timestamp] }
                modes += r?.let(::modeOf) ?: "?"
                val ns = r?.get(CaptureResult.SENSOR_EXPOSURE_TIME)
                val isDark = ns != null && ns < shot.ns / 4
                val old = if (isDark) dark else light
                if (r == null || ns == null || !better(r, old)) { img.close(); continue }
                old?.first?.close()
                if (isDark) dark = img to r else light = img to r
            }
            val (img, result) = light ?: return failed(lost.get() ?: if (modes.isEmpty()) "no frame arrived" else "no picture arrived, only ${modes.size} other frames")
            val plane = img.planes[0]
            val area = area(plane.buffer, plane.rowStride, img.width, img.height)
            val lightStats = stats(plane.buffer, area.stride, area.width, area.height)
            val darkStats = dark?.first?.planes?.get(0)?.let { p -> stats(p.buffer, area.stride, area.width, area.height) }
            val block = if (area.width == img.width && area.height == img.height) SensorModeProbe.blockIn(img) else 0
            val darkNs = dark?.second?.get(CaptureResult.SENSOR_EXPOSURE_TIME)
            val black = if (darkStats != null && darkNs != null) blackOf(lightStats, shot.ns, darkStats, darkNs) else null
            if (dng != null) {
                val info = info(chars, result, area, black, whiteOf(lightStats, darkStats), shot, "sensor mode ${modeOf(result)}, ${area.text}", block)
                dng.outputStream().buffered(1 shl 20).use { PlainDng.write(it, plane.buffer, area.stride, info) }
                dark?.first?.takeIf { area.width <= 4200 }?.planes?.get(0)?.let { p ->
                    File(dng.path.removeSuffix(".dng") + "-black.dng").outputStream().buffered(1 shl 20).use { PlainDng.write(it, p.buffer, area.stride, info) }
                }
            }
            return Shot(modes, modeOf(result), shot, area.width, area.height, lightStats, darkStats, block, area.text,
                result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.joinToString("/") { "%.0f".format(java.util.Locale.US, it) } ?: "not said",
                result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL), dng, lost.get(),
                SensorModeProbe.keysOf(result, chars).firstOrNull { it.name == CAPABILITY }?.let { SensorModeProbe.valueText(result, it) }, black)
        } catch (e: Exception) {
            Log.w(TAG, "camera $cameraId ${width}x$height", e)
            return failed(lost.get() ?: e.message ?: e.javaClass.simpleName)
        } finally {
            // Images are only touched on this thread, so nothing reads them while the reader closes.
            light?.first?.close(); dark?.first?.close()
            runCatching { session?.close() }
            runCatching { device?.close() }
            runCatching { reader?.close() }
            SensorModeProbe.closeReaders(handler, video)
            thread.quitSafely()
        }
    }

    internal fun info(chars: CameraCharacteristics, result: TotalCaptureResult, area: Area, dark: List<Int>?, white: Int, e: Exposure, note: String, block: Int = 1): PlainDng.Info {
        val cfa = when (chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)) {
            1 -> listOf(1, 0, 2, 1); 2 -> listOf(1, 2, 0, 1); 3 -> listOf(2, 1, 1, 0); else -> listOf(0, 1, 1, 2)
        }
        val matrix = chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)
        val black = dark ?: List(4) { white / 16 }
        return PlainDng.Info(area.width, area.height, black, white, cfa, Build.MANUFACTURER, Build.MODEL, note, e.ns, e.iso,
            List(9) { matrix?.getElement(it % 3, it / 3)?.toDouble() ?: if (it % 4 == 0) 1.0 else 0.0 },
            chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 21,
            result.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { it.toDouble() } ?: listOf(0.5, 1.0, 0.6), block = block)
    }
}
