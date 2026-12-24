// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import java.io.File
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * What one camera really does once open: vendor defaults of the request templates, stream
 * combinations, vendor keys in live results, the RAW buffer as delivered and how many RAW frames
 * can be held. [check] throws to stop between steps.
 */
internal class CameraTests(private val context: Context, private val cam: CameraApiScan.Camera, private val dir: File,
                           private val say: (String, ProbeSession.Tone) -> Unit, private val check: () -> Unit) {
    private val manager = context.getSystemService(CameraManager::class.java)
    private val chars = manager.getCameraCharacteristics(cam.id)
    private val names = CameraApiScan.tagNames(chars, cam.values.keys)
    private lateinit var handler: Handler
    private lateinit var device: CameraDevice
    @Volatile private var lost: String? = null

    private fun note(text: String, tone: ProbeSession.Tone = ProbeSession.Tone.PLAIN) = say("camera ${cam.id}: $text", tone)

    /** Quick facts of the camera, before the lens search. */
    fun run() {
        // Opens the camera by itself: with ours open, each would throw the other out.
        runCatching { nativeTemplates() }.onFailure { if (it is java.util.concurrent.CancellationException) throw it else note("NDK templates: $it", ProbeSession.Tone.WARN) }
        quickFacts()
    }

    private fun quickFacts() = opened {
        step("request templates") { templates() }
        step("stream combinations") { combinations() }
        step("live frames") { live() }
    }

    /** Burst depth: slow, and no lens depends on it, so it comes last. */
    fun runBuffers() = opened {
        for (format in listOf(ImageFormat.RAW_SENSOR, ImageFormat.RAW10, ImageFormat.YUV_420_888))
            step("${name(format)} buffers") { buffers(format) }
    }

    private fun opened(steps: () -> Unit) {
        val thread = HandlerThread("camera-tests").apply { start() }
        handler = Handler(thread.looper)
        try {
            check()
            device = open()
            try {
                steps()
            } finally {
                runCatching { device.close() }
                // HALs refuse an immediate reopen now and then.
                Thread.sleep(300)
            }
        } finally {
            thread.quitSafely()
        }
    }

    private fun step(what: String, body: () -> Unit) {
        check()
        lost?.let { error("the HAL closed the camera: $it") }
        try { body() } catch (e: java.util.concurrent.CancellationException) { throw e } catch (e: Throwable) { note("$what: $e", ProbeSession.Tone.WARN) }
    }

    @SuppressLint("MissingPermission")
    private fun open(): CameraDevice {
        val opened = CountDownLatch(1)
        val result = AtomicReference<CameraDevice>()
        manager.openCamera(cam.id, object : CameraDevice.StateCallback() {
            override fun onOpened(d: CameraDevice) { result.set(d); opened.countDown() }
            override fun onDisconnected(d: CameraDevice) { lost = "disconnected"; d.close(); opened.countDown() }
            override fun onError(d: CameraDevice, error: Int) { lost = "error $error"; d.close(); opened.countDown() }
        }, handler)
        check(opened.await(5, TimeUnit.SECONDS)) { "camera did not open" }
        lost?.let { error(it) }
        return result.get()
    }

    private fun nativeTemplates() = File(dir, "camera-${cam.id}-templates-ndk.txt").bufferedWriter().use { out ->
        for ((which, label) in TEMPLATES) {
            check()
            val tags = NativeTags.ofTemplate(cam.id, which)
            out.appendLine("== $label${if (tags == null) ": not available" else ""}")
            tags?.let { CameraApiScan.writeTags(it, names, out) }
        }
    }

    private fun templates() {
        var vendor = 0
        File(dir, "camera-${cam.id}-templates.txt").bufferedWriter().use { out ->
            for ((which, label) in TEMPLATES) {
                out.appendLine("== $label")
                val r = runCatching { device.createCaptureRequest(which).build() }.getOrElse { out.appendLine("refused: $it"); null } ?: continue
                for (k in r.keys.sortedBy { it.name }) out.appendLine("${k.name} = ${CameraApiScan.tokens(r.get(k) ?: continue).joinToString(" ")}")
                vendor = maxOf(vendor, r.keys.count { !it.name.startsWith("android.") })
            }
        }
        note("templates set up to $vendor vendor keys")
    }

    private val hiddenRaw = SensorModeProbe.hiddenRaw(chars)
    private fun reader(size: Size, format: Int, images: Int): ImageReader =
        if (format == ImageFormat.RAW_SENSOR && hiddenRaw != null) ImageReader.newInstance(size.width, size.height, format, images, SensorModeProbe.HIDDEN_RAW_USAGE)
        else ImageReader.newInstance(size.width, size.height, format, images)
    private fun sizes(format: Int): List<Size> = runCatching {
        chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(format)
    }.getOrNull().orEmpty().ifEmpty { if (format == ImageFormat.RAW_SENSOR) listOfNotNull(hiddenRaw).toTypedArray() else emptyArray() }.sortedByDescending { it.width.toLong() * it.height }
    private fun largest(format: Int): Size? = sizes(format).firstOrNull()
    private fun preview(): Size? = sizes(ImageFormat.YUV_420_888).let { all -> all.firstOrNull { it.width <= 1440 } ?: all.lastOrNull() }

    private fun combinations() {
        val small = preview() ?: return note("no YUV sizes: stream combinations not tested", ProbeSession.Tone.WARN)
        fun ask(label: String, outputs: List<Pair<Size, Int>>, maximum: Boolean = false) {
            val readers = outputs.map { (s, f) -> reader(s, f, 1) }
            try {
                val configs = readers.map { OutputConfiguration(it.surface) }
                if (maximum && Build.VERSION.SDK_INT >= 31) configs.forEach { it.addSensorPixelModeUsed(1) }
                val answer = runCatching { device.isSessionConfigurationSupported(SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    configs, { handler.post(it) }, IGNORE)) }
                note("$label: ${answer.fold({ if (it) "yes" else "no" }, { "no answer (${it.javaClass.simpleName})" })}")
            } finally { readers.forEach(ImageReader::close) }
        }
        val yuv = small to ImageFormat.YUV_420_888
        val raw = largest(ImageFormat.RAW_SENSOR)?.let { it to ImageFormat.RAW_SENSOR }
        val jpeg = largest(ImageFormat.JPEG)?.let { it to ImageFormat.JPEG }
        raw?.let { ask("preview + RAW ${it.first}", listOf(yuv, it)) }
        largest(ImageFormat.RAW10)?.let { ask("preview + RAW10 $it", listOf(yuv, it to ImageFormat.RAW10)) }
        if (raw != null && jpeg != null) ask("preview + RAW + JPEG ${jpeg.first}", listOf(yuv, raw, jpeg))
        largest(ImageFormat.YUV_420_888)?.let { ask("preview + YUV $it", listOf(yuv, it to ImageFormat.YUV_420_888)) }
        // Sizes the camera hides from the normal list: a "yes" here is worth a lens.
        val hidden = cam.device.maxResRawSizes + cam.device.vendorRawSizes.keys
        for (s in hidden.filter { it !in cam.device.rawSizes }) ask("hidden RAW $s", listOf(Size(s.width, s.height) to ImageFormat.RAW_SENSOR), s in cam.device.maxResRawSizes)
    }

    private fun session(readers: List<ImageReader>): CameraCaptureSession? {
        val ready = CountDownLatch(1)
        val session = AtomicReference<CameraCaptureSession>()
        device.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, readers.map { OutputConfiguration(it.surface) },
            { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { session.set(s); ready.countDown() }
                override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
            }))
        ready.await(5, TimeUnit.SECONDS)
        return session.get()
    }

    private fun request(template: Int, vararg readers: ImageReader): CaptureRequest =
        device.createCaptureRequest(template).apply { readers.forEach { addTarget(it.surface) } }.build()

    private fun live() {
        val size = preview() ?: return note("no YUV sizes: live frames not tested", ProbeSession.Tone.WARN)
        val yuv = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
        val raw = largest(ImageFormat.RAW_SENSOR)?.let { reader(it, ImageFormat.RAW_SENSOR, 2) }
        yuv.setOnImageAvailableListener({ r -> runCatching { r.acquireLatestImage()?.close() } }, handler)
        val text = AtomicReference<String>()
        val gotRaw = CountDownLatch(1)
        raw?.setOnImageAvailableListener({ r ->
            runCatching { r.acquireNextImage()?.use { img -> if (text.get() == null) text.set(runCatching { describe(img) }.getOrElse { "$it" }) } }
            gotRaw.countDown()
        }, handler)
        val s = session(listOfNotNull(yuv, raw))
        try {
            if (s == null) { note("preview + RAW session refused", ProbeSession.Tone.WARN); return }
            val last = AtomicReference<TotalCaptureResult>()
            var results = 0
            val callback = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(c: CameraCaptureSession, q: CaptureRequest, r: TotalCaptureResult) { last.set(r); results++ }
            }
            s.setRepeatingRequest(request(CameraDevice.TEMPLATE_PREVIEW, yuv), callback, handler)
            Thread.sleep(2000)
            note("preview $size: $results results in 2 s")
            last.get()?.let { result(it, "preview") }
            if (raw != null) {
                s.stopRepeating()
                last.set(null)
                s.capture(request(CameraDevice.TEMPLATE_STILL_CAPTURE, yuv, raw), callback, handler)
                gotRaw.await(5, TimeUnit.SECONDS)
                for (i in 0 until 20) if (last.get() == null) Thread.sleep(50)
                last.get()?.let { result(it, "still") }
                note(text.get() ?: "no RAW frame within 5 s", if (text.get() == null) ProbeSession.Tone.WARN else ProbeSession.Tone.PLAIN)
            }
        } finally {
            runCatching { s?.close() }; Thread.sleep(200); SensorModeProbe.closeReaders(handler, yuv, raw)
        }
    }

    private fun result(r: TotalCaptureResult, label: String) {
        val keys = SensorModeProbe.keysOf(r, chars)
        val listed = keys.count { !it.name.startsWith("android.") }
        var native: List<NativeTags.Tag>? = null
        File(dir, "camera-${cam.id}-result-$label.txt").bufferedWriter().use { out ->
            for (k in keys.sortedBy { it.name }) out.appendLine("${k.name} = ${CameraApiScan.tokens(runCatching { r.get(k) }.getOrNull() ?: continue).joinToString(" ")}")
            out.appendLine("\n== vendor tags by number (NDK)")
            native = NativeTags.of(r)
            if (native == null) out.appendLine("not available") else CameraApiScan.writeTags(native, names, out)
        }
        note("$label result: $listed vendor keys listed, ${native?.size ?: "?"} present")
    }

    /** The buffer layout and code range, which decide the real bit depth and padding. */
    private fun describe(img: Image): String {
        val p = img.planes[0]
        val b = p.buffer.order(ByteOrder.LITTLE_ENDIAN)
        val white = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        fun at(x: Int, y: Int): Int? = (y * p.rowStride + x * 2).let { if (it + 1 < b.limit()) b.getShort(it).toInt() and 0xffff else null }
        val sum = LongArray(4); val count = IntArray(4); val low = IntArray(4)
        var min = 65535; var max = 0; var above = 0
        for (y in 0 until img.height - 1 step maxOf(2, img.height / 256 * 2)) for (x in 0 until img.width - 1 step maxOf(2, img.width / 256 * 2))
            for (c in 0..3) {
                val v = at(x + c % 2, y + c / 2) ?: continue
                sum[c] += v.toLong(); count[c]++; low[v and 3]++
                min = minOf(min, v); max = maxOf(max, v); if (v > white) above++
            }
        val total = count.sum().coerceAtLeast(1)
        // Rows of zeros at the bottom are padding: a smaller mode in a larger buffer.
        var empty = 0
        while (empty < img.height - 1 && (0 until img.width step 16).all { (at(it, img.height - 1 - empty) ?: 0) == 0 }) empty++
        val depth = when {
            above > total / 100 && max >= 1 shl 14 -> "packed or not plain 16-bit"
            above > total / 100 -> "codes above the declared white level: deeper RAW"
            low[1] + low[2] + low[3] == 0 -> "low 2 bits always 0: shallower data scaled up"
            else -> "plain 16-bit, fits the white level"
        }
        return "RAW ${img.width}x${img.height} row ${p.rowStride} pixel ${p.pixelStride}, codes $min..$max of $white, " +
            "cell means ${(0..3).joinToString(" ") { "%.0f".format(sum[it].toDouble() / count[it].coerceAtLeast(1)) }}, " +
            "$empty empty rows at the end, $depth"
    }

    /**
     * How many frames a burst can keep: what configures, how many can be held at once, and the rate
     * while the last N stay held. Capped at 60, below Android's 64 buffer slots, where some phones abort the app.
     */
    private fun buffers(format: Int) {
        val size = largest(format) ?: return note("no ${name(format)} output")
        val bytes = size.width.toLong() * size.height * ImageFormat.getBitsPerPixel(format) / 8
        fun affordable(): Int {
            val m = ActivityManager.MemoryInfo().also { context.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
            return ((m.availMem / 2 - m.threshold) / bytes).coerceIn(0, 60).toInt()
        }
        // Asked only for what fits: a HAL that reserves every buffer at once can take the whole phone down (Galaxy, 1.23).
        val hidden = format == ImageFormat.RAW_SENSOR && hiddenRaw != null
        val top = minOf(affordable(), if (hidden) HIDDEN_IMAGES else MAX_IMAGES)
        if (top < 3) { note("${name(format)} $size: memory allows only $top images, not tested"); return }
        var works = 0; var fails = top + 1
        while (fails - works > 1) {
            check()
            lost?.let { error("asking for a deep buffer closed the camera ($it), burst depth unknown") }
            val n = if (works == 0 && fails > top) top else (works + fails) / 2
            val reader = reader(size, format, n)
            val s = runCatching { session(listOf(reader)) }.getOrNull()
            if (s != null) works = n else fails = n
            runCatching { s?.close() }; Thread.sleep(100); reader.close()
        }
        val target = minOf(works, affordable())
        if (target < 3) { note("${name(format)} $size: configures with $works images, memory allows $target"); return }
        val held = stream(size, format, target, target, 12_000)
        note("${name(format)} $size: configures with $works images, held ${held.first} of $target asked")
        if (held.first < target) { note("${name(format)}: stream stalled, longer tests skipped", ProbeSession.Tone.WARN); return }
        // From the top: full speed with 32 held means full speed with fewer.
        for (n in listOf(32, 24, 16, 8, 4).filter { it + 2 <= target }) {
            check()
            val fps = stream(size, format, n + 2, n, 2000).second
            note("${name(format)}: %.1f fps with the last $n frames held (%.1f with free buffers)".format(fps, held.second))
            if (fps >= held.second * 0.9f) break
        }
    }

    /** Keeps the newest [keep] frames open for [ms], or until [keep] = [images] are all held. Returns held and fps. */
    private fun stream(size: Size, format: Int, images: Int, keep: Int, ms: Long): Pair<Int, Float> {
        val reader = reader(size, format, images)
        val held = ArrayDeque<Image>(); val stamps = ArrayList<Long>()
        var closing = false; var last = System.nanoTime()
        reader.setOnImageAvailableListener({ r ->
            synchronized(held) {
                if (closing || held.size >= images) return@synchronized
                val img = runCatching { r.acquireNextImage() }.getOrNull() ?: return@synchronized
                held.addLast(img); stamps += img.timestamp; last = System.nanoTime()
                if (images > keep && held.size > keep) held.removeFirst().close()
            }
        }, handler)
        val s = session(listOf(reader))
        try {
            s ?: return 0 to 0f
            s.setRepeatingRequest(request(CameraDevice.TEMPLATE_PREVIEW, reader), null, handler)
            val end = System.nanoTime() + ms * 1_000_000
            while (System.nanoTime() < end) {
                Thread.sleep(50)
                val stop = synchronized(held) { (images == keep && held.size >= keep) || System.nanoTime() - last > 3_000_000_000L }
                if (stop) break
            }
            return synchronized(held) { held.size to SensorModeProbe.measuredFps(stamps) }
        } finally {
            synchronized(held) { closing = true; held.forEach(Image::close); held.clear() }
            runCatching { s?.abortCaptures() }; runCatching { s?.close() }; Thread.sleep(300); SensorModeProbe.closeReaders(handler, reader)
        }
    }

    private fun name(format: Int) = when (format) { ImageFormat.RAW_SENSOR -> "RAW"; ImageFormat.RAW10 -> "RAW10"; else -> "YUV" }

    private companion object {
        const val MAX_IMAGES = 60
        /** RAW the phone does not list goes past Android's own checks: no deep buffers there. */
        const val HIDDEN_IMAGES = 12
        val TEMPLATES = mapOf(1 to "PREVIEW", 2 to "STILL_CAPTURE", 3 to "RECORD", 4 to "VIDEO_SNAPSHOT", 5 to "ZERO_SHUTTER_LAG", 6 to "MANUAL")
        val IGNORE = object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(s: CameraCaptureSession) = Unit
            override fun onConfigureFailed(s: CameraCaptureSession) = Unit
        }
    }
}
