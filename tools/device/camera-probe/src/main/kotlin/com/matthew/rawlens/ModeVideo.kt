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
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Range
import android.view.Surface
import java.io.File
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Motorola Signature: do the 14-bit DCG modes run as video, without root? A session is opened without any mode number first,
 * to see which sensor mode the phone prepared for it. Asking for a mode outside the prepared pair crashes the camera service,
 * so that is only done when told to. Then frames run for a few seconds, first only counted, then each copied to memory as a
 * recorder must.
 */
internal object ModeVideo {
    private const val TAG = "ModeVideo"
    private const val MODE = "com.qti.sensorbps.mode_index"
    private const val START_MS = 1800L
    private const val COUNT_MS = 5000L
    private const val COPY_MS = 5000L
    private const val QUIET_MS = 4000L
    private const val BITS = 14
    private const val BUFFERS = 6
    /** One frame is kept as the sample and one is being taken over; the rest may be inside the recorder. */
    private const val RECORD_BUFFERS = 9

    /** [video] = height of a video-encoder stream running along, 0 = RAW alone. [session] = session type. */
    data class Way(val camera: String, val width: Int, val height: Int, val fps: Int, val want: Int, val video: Int = 0, val session: Int = 0,
                   /** Frame rate the session is opened for: it decides which modes the phone prepares. */ val opened: Int = fps) {
        val text get() = "camera $camera, RAW ${width}x$height" + (if (video > 0) " beside ${video}p video" else " alone") +
            (if (session != 0) ", session type 0x%x".format(session) else "") + ", $fps fps" + (if (opened != fps) " in a $opened fps session" else "") + ", mode $want"
    }

    /** Known to run as photos; as video it is the fallback, cut to 16:9. */
    val FALLBACK = Way("2", 8000, 6000, 30, 4)
    /** Mode 5 is 16:9 DCG at 30 fps. A full-width RAW alone is what prepares the 4:3 pair. */
    val WIDE30 = listOf(Way("2", 4000, 3000, 30, 8, 1080, opened = 60), Way("2", 8000, 4500, 30, 5), Way("2", 4000, 3000, 30, 5, 1080, 0x60000), Way("2", 8000, 4500, 30, 5, 1080, 0x60000))
    /** Mode 8 is 16:9 DCG at 60 fps, mode 7 its partner without DCG. An app got this pair from the phone on 2026-11-01. */
    val WIDE60 = listOf(Way("2", 4000, 3000, 60, 8, 1080), Way("2", 4000, 3000, 60, 8, 2160), Way("2", 4000, 3000, 60, 8, 1080, 0x90000),
        Way("2", 8000, 4500, 60, 8), Way("0", 4000, 3000, 60, 8, 1080), Way("0", 4000, 3000, 60, 8, 2160))

    private val PAIRS = listOf(setOf(1, 2), setOf(3, 4), setOf(5, 6), setOf(7, 8))
    /** Pure: may [want] be asked for in a session that runs [now]? */
    fun prepared(now: Int?, want: Int): Boolean = now == want || PAIRS.any { now in it && want in it }

    /**
     * Pure: shutter time and ISO that leave room for [fps], as bright as [seen]. Signature, 2026-12-24: at 60 fps the phone's own
     * control went to 30 ms in mode 8 beside a video stream, so the sensor ran at 33 fps and the test blamed the mode.
     */
    fun fitting(seen: ModeShot.Exposure, fps: Int, maxIso: Int): ModeShot.Exposure {
        val ns = minOf(seen.ns, 950_000_000L / fps)
        return if (ns <= 0) seen else ModeShot.Exposure(ns, (seen.iso * (seen.ns.toDouble() / ns)).toInt().coerceIn(minOf(seen.iso, maxIso), maxIso), seen.focus)
    }

    /** [lost] = frames missing between the first and the last, by the sensor's own clock. */
    data class Rate(val frames: Int, val fps: Double, val lost: Int, val longestMs: Double) {
        fun steady(target: Int) = frames >= target * 2 && fps >= target * 0.97 && lost * 100 <= frames
        val text get() = "%d frames, %.1f fps, %d lost, longest gap %.0f ms".format(Locale.US, frames, fps, lost, longestMs)
    }

    /** Pure: from sensor timestamps in ns. */
    fun rate(stamps: List<Long>, target: Int): Rate {
        val t = stamps.distinct().sorted()
        if (t.size < 2) return Rate(t.size, 0.0, 0, 0.0)
        val gaps = t.zipWithNext { a, b -> b - a }
        // Against the asked rate: a sensor running at half of it loses every second frame of the video.
        return Rate(t.size, (t.size - 1) * 1e9 / (t.last() - t.first()), gaps.sumOf { (Math.round(it * target / 1e9) - 1).coerceAtLeast(0).toInt() }, gaps.max() / 1e6)
    }

    class Take(/** Mode the phone chose by itself. */ val first: String?, /** Mode of every frame after asking, in order. */ val modes: List<String>,
               val counted: Rate?, val copied: Rate?, val copyMs: Double, val failures: Int, val layout: String, val width: Int, val height: Int,
               val light: ModeShot.Stats?, val exposure: ModeShot.Exposure?, val dng: File?, /** Not even asked: it would crash the camera. */ val unprepared: Boolean, val error: String?,
               val recorded: Recorded? = null) {
        /** The right mode for all frames, 14-bit data, steady also while every frame is copied, nothing broke. */
        fun works(w: Way) = error == null && modes.isNotEmpty() && modes.takeLast(w.fps).all { it == "${w.want}" } && light != null && light.step < 16 &&
            light.cell.maxOf { it.max } > 1023 && counted?.steady(w.fps) == true && copied?.steady(w.fps) == true
    }

    /** A real recording: [seconds] into [file], with RawLens's own encoder. The caller deletes the file. */
    class Recording(val file: File, val seconds: Int)

    /** [report] = null: it did not start, for the reason in [error]. */
    class Recorded(val rate: Rate, val slowest: Rate?, val report: ModeRecord.Report?, val error: String?) {
        /** Nothing lost by the camera, everything it gave is in a whole file, and it held to the end. */
        fun works(fps: Int) = error == null && rate.steady(fps) && slowest?.let { it.fps >= fps * 0.97 } != false &&
            report != null && report.error == null && report.whole && report.saved == rate.frames
    }

    @SuppressLint("MissingPermission")
    fun take(context: Context, way: Way, unlisted: Boolean, risky: Boolean, dng: File?, recording: Recording? = null, stopped: () -> Boolean): Take {
        val thread = HandlerThread("mode-video").apply { start() }
        val handler = Handler(thread.looper)
        // Apart from the results: a video buffer handed back late costs the camera a frame, and the test would blame the mode.
        val drain = HandlerThread("mode-video-drain").apply { start() }
        val drainer = Handler(drain.looper)
        val lost = AtomicReference<String>()
        var device: CameraDevice? = null; var session: CameraCaptureSession? = null; var reader: ImageReader? = null; var video: ImageReader? = null
        var kept: Image? = null; var recorder: ModeRecord? = null
        var first: String? = null; var used: ModeShot.Exposure? = null
        val failures = AtomicInteger()
        fun ended(why: String?, unprepared: Boolean = false) = Take(first, emptyList(), null, null, 0.0, failures.get(), "", 0, 0, null, used, null, unprepared, why)
        try {
            val chars: CameraCharacteristics
            val manager = context.getSystemService(CameraManager::class.java)
            chars = manager.getCameraCharacteristics(way.camera)
            val opened = CountDownLatch(1)
            manager.openCamera(way.camera, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { device = d; opened.countDown() }
                override fun onDisconnected(d: CameraDevice) { lost.set("the camera was disconnected"); d.close(); opened.countDown() }
                override fun onError(d: CameraDevice, code: Int) { lost.set("camera error $code"); d.close(); opened.countDown() }
            }, handler)
            if (!opened.await(5, TimeUnit.SECONDS)) return ended("the camera did not open")
            val cam = device ?: return ended(lost.get() ?: "the camera did not open")
            val usage = if (unlisted) RawSizePreferenceStore.VENDOR_READER_USAGE else HardwareBuffer.USAGE_CPU_READ_OFTEN
            val images = ImageReader.newInstance(way.width, way.height, ImageFormat.RAW_SENSOR, if (recording == null) BUFFERS else RECORD_BUFFERS, usage).also { reader = it }
            if (way.video > 0) video = ImageReader.newInstance(way.video * 16 / 9, way.video, ImageFormat.PRIVATE, 5, HardwareBuffer.USAGE_VIDEO_ENCODE).apply {
                setOnImageAvailableListener({ r -> while (true) (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close() }, drainer)
            }
            val fps = Range(way.opened, way.opened)
            fun request() = cam.createCaptureRequest(if (way.video > 0) CameraDevice.TEMPLATE_RECORD else CameraDevice.TEMPLATE_PREVIEW).apply {
                set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps)
            }
            fun targets(b: CaptureRequest.Builder) = b.apply { addTarget(images.surface); video?.let { addTarget(it.surface) } }
            val ready = CountDownLatch(1)
            val outputs = listOfNotNull<Surface>(images.surface, video?.surface).map { OutputConfiguration(it) }
            val config = SessionConfiguration(way.session, outputs, { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { session = s; ready.countDown() }
                override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
            })
            // The frame rate must be known when the phone picks its sensor modes, not only later in the requests.
            config.setSessionParameters(request().build())
            cam.createCaptureSession(config)
            if (!ready.await(5, TimeUnit.SECONDS)) return ended(lost.get() ?: "session timed out")
            val s = session ?: return ended(lost.get() ?: "session refused")

            val results = ConcurrentHashMap<Long, String>(); val newest = AtomicReference<TotalCaptureResult>()
            // Looked up once: listing all keys for every frame is slow.
            var modeKey: CaptureResult.Key<*>? = null; var looked = false
            fun modeOf(r: TotalCaptureResult): String {
                if (!looked) { modeKey = SensorModeProbe.keysOf(r, chars).firstOrNull { it.name == MODE }; looked = true }
                return modeKey?.let { SensorModeProbe.valueText(r, it) } ?: "?"
            }
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(c: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] = modeOf(result) }; newest.set(result)
                }
                override fun onCaptureFailed(c: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) { failures.incrementAndGet() }
                override fun onCaptureBufferLost(c: CameraCaptureSession, r: CaptureRequest, target: Surface, frame: Long) { if (target == images.surface) failures.incrementAndGet() }
            }
            /** Runs frames through [body] for [ms]; false when they stop coming. */
            fun frames(ms: Long, body: (Image) -> Unit): Boolean {
                val end = SystemClock.elapsedRealtime() + ms; var quiet = SystemClock.elapsedRealtime()
                while (SystemClock.elapsedRealtime() < end && lost.get() == null && !stopped()) {
                    val img = images.acquireNextImage()
                    if (img == null) { if (SystemClock.elapsedRealtime() - quiet > QUIET_MS) return false; Thread.sleep(1); continue }
                    quiet = SystemClock.elapsedRealtime()
                    body(img)
                }
                return lost.get() == null
            }
            s.setRepeatingRequest(targets(request()).build(), callback, handler)
            var seen = 0
            frames(START_MS) { seen++; it.close() }
            val r = newest.get()
            if (r == null || seen == 0) return ended(lost.get() ?: "no frame arrived")
            first = r.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] } ?: "?"
            used = ModeShot.Exposure(r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0, r.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0, r.get(CaptureResult.LENS_FOCUS_DISTANCE))
            if (stopped()) return ended("stopped")
            if (!risky && !prepared(first?.toIntOrNull(), way.want)) return ended("the phone runs mode $first here, so mode ${way.want} was not asked for", unprepared = true)

            val profile = VendorKeyProfile(listOf(VendorKeyEntry("org.codeaurora.qcamera3.sensor_meta_data.current_mode", VendorKeyType.INT, VendorKeyScope.REQUEST, "${way.want}")))
            val fixed = used?.takeIf { way.opened >= 50 && it.ns > 0 && it.iso > 0 }
                ?.let { fitting(it, way.fps, chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.upper ?: it.iso) }
            s.setRepeatingRequest(targets(request()).apply {
                if (fixed != null) {
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, fixed.ns); set(CaptureRequest.SENSOR_SENSITIVITY, fixed.iso)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / way.fps)
                }
                VendorKeyApply.applyRequestKeys(this, profile, chars, null) { Log.d(TAG, it) } }.build(), callback, handler)
            // The frames on their way still belong to the first mode, and a mode change may pause the sensor.
            frames(1000) { it.close() }
            failures.set(0)
            val all = ArrayList<Long>(); val counted = ArrayList<Long>(); val copied = ArrayList<Long>()
            var alive = frames(COUNT_MS) { counted += it.timestamp; kept?.close(); kept = it }
            var area: ModeShot.Area? = null; var copyNs = 0L
            val sample = kept
            if (alive && sample != null) {
                val a = sample.planes[0].let { ModeShot.area(it.buffer, it.rowStride, sample.width, sample.height) }; area = a
                // Direct and touched once, like a recorder's own buffers.
                val out = ByteBuffer.allocateDirect(a.stride * a.height)
                // Looking at the picture took time, so the frames waiting now are not counted.
                while (true) (images.acquireNextImage() ?: break).close()
                frames(300) { it.close() }
                alive = frames(COPY_MS) { img ->
                    copied += img.timestamp
                    val from = SystemClock.elapsedRealtimeNanos()
                    val src = img.planes[0].buffer.duplicate(); src.position(0); src.limit(minOf(src.capacity(), out.capacity())); out.clear(); out.put(src)
                    copyNs += SystemClock.elapsedRealtimeNanos() - from
                    kept?.close(); kept = img
                }
            }
            var recorded: Recorded? = null
            val shape = area
            if (alive && recording != null && shape != null && !stopped()) {
                val stamps = ArrayList<Long>(); var trouble: String? = null
                try {
                    val top = newest.get()?.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] }
                    check(top == "${way.want}") { "the sensor is in mode $top" }
                    val rec = ModeRecord(recording.file, shape.width, shape.height / 4 * 4, shape.stride, chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: 0,
                        BITS, RECORD_BUFFERS - 2).also { recorder = it }
                    // Opening the file took time: only frames from now on count.
                    while (true) (images.acquireNextImage() ?: break).close()
                    frames(300) { it.close() }
                    var going = true
                    alive = frames(recording.seconds * 1000L) { img -> if (going) { stamps += img.timestamp; going = rec.offer(img, stopped) } else img.close() }
                    if (!alive) trouble = lost.get() ?: "the frames stopped"
                } catch (e: Exception) {
                    Log.w(TAG, "recording", e); trouble = e.message ?: "$e"
                }
                val report = recorder?.finish()
                recorded = Recorded(rate(stamps, way.fps), ModeRecord.slowest(stamps, way.fps), report, trouble ?: if (stopped()) "stopped" else null)
                all += stamps
            }
            val broke = lost.get() ?: if (!alive) "the frames stopped" else if (stopped()) "stopped" else null
            all.addAll(0, counted + copied)
            if (broke == null) { runCatching { s.stopRepeating() }; Thread.sleep(300) }
            val modes = all.map { results[it] ?: "?" }
            val img = kept ?: return ended(broke ?: "no frame arrived after asking for mode ${way.want}")
            val plane = img.planes[0]
            val a = area ?: ModeShot.area(plane.buffer, plane.rowStride, img.width, img.height)
            val light = ModeShot.stats(plane.buffer, a.stride, a.width, a.height)
            val last = newest.get(); val e = ModeShot.Exposure(last.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0, last.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0)
            val file = dng?.takeIf { broke == null || lost.get() != null }?.also { f ->
                val info = ModeShot.info(chars, last, a, List(4) { 64 }, ModeShot.whiteOf(light, null), e, "video frame, sensor mode ${results[img.timestamp] ?: "?"}, ${a.text}")
                f.outputStream().buffered(1 shl 20).use { PlainDng.write(it, plane.buffer, a.stride, info) }
            }
            return Take(first, modes, rate(counted, way.fps), rate(copied, way.fps), if (copied.isEmpty()) 0.0 else copyNs / 1e6 / copied.size,
                failures.get(), a.text, a.width, a.height, light, e, file, false, broke, recorded)
        } catch (e: Exception) {
            Log.w(TAG, way.text, e)
            return ended(lost.get() ?: e.message ?: e.javaClass.simpleName)
        } finally {
            // Its threads still read frames, which are gone once the reader is closed.
            runCatching { recorder?.finish() }
            kept?.close()
            runCatching { session?.close() }
            runCatching { device?.close() }
            runCatching { reader?.close() }
            SensorModeProbe.closeReaders(drainer, video)
            drain.quitSafely(); thread.quitSafely()
        }
    }
}
