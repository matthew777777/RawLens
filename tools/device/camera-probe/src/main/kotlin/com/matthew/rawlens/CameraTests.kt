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
import android.hardware.camera2.CaptureResult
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
        step("hidden sizes") { hiddenSizes() }
        step("live frames") { live() }
        step("black level") { blackLevel() }
        if (Build.MANUFACTURER.equals("Sony", true)) { step("sensor name") { sensorName() }; step("long shutter") { longShutter() } }
    }

    /** Only the photo sizes the camera hides, for a device test. */
    fun runHiddenSizes() = opened { step("hidden sizes") { hiddenSizes() } }

    /** Only [FullRaw]'s request, up to [times] photos; stops at the first one without a RAW. Returns how many RAW photos came. */
    fun runFullRaw(times: Int): Int {
        var came = 0
        opened { step("full-size RAW") {
            while (came < times) {
                note("photo ${came + 1} of $times")
                if (!hiddenSizes(fullRaw = true)) break
                came++
            }
        } }
        return came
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
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        // RAW also from the list of slow sizes; previews and JPEGs keep to the fast ones.
        if (format in CameraApiScan.RAW_FORMATS) SensorModeProbe.listedSizes(map, format) else map?.getOutputSizes(format)?.toList()
    }.getOrNull().orEmpty().ifEmpty { if (format == ImageFormat.RAW_SENSOR) listOfNotNull(hiddenRaw) else emptyList() }.sortedByDescending { it.width.toLong() * it.height }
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
        for (s in hidden.filter { it !in cam.device.rawSizes }) ask("hidden RAW $s", listOf(Size(s.width, s.height) to if (s in cam.device.maxResRaw10) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR), s in cam.device.maxResRawSizes)
    }

    /** Real sessions, nothing is taken: which part of a full-size photo does the camera refuse? The question above answers "yes" to everything. */
    private fun hiddenSizes(/** Only the full-size RAW beside a JPEG, also where it is risky. */ fullRaw: Boolean = false): Boolean {
        var rawCame = false
        val s = cam.device.vendorRawSizes.keys.filter { it !in cam.device.rawSizes }.maxByOrNull { it.width.toLong() * it.height } ?: return false
        val full = Size(s.width, s.height)
        val normal = largest(ImageFormat.RAW_SENSOR) ?: return false
        val marks = SamsungOutput.available
        if (!fullRaw) note("outputs can carry Samsung's marks: ${if (marks) "yes" else "no"}")
        else if (!marks) { note("this phone does not let the app mark its outputs, the request cannot be made", ProbeSession.Tone.FAIL); return false }
        val screenSize = Size(1440, 1080); val thumb = Size(320, 240)
        val yuv = ImageFormat.YUV_420_888; val raw = ImageFormat.RAW_SENSOR; val jpeg = ImageFormat.JPEG
        // Without marks: only what is accepted. With them: the outputs of Samsung's own 64 MP mode, read from a dump of it (Galaxy S21+).
        // cameraClient 4 is what opened such a session for other apps there.
        val client = VendorKeyProfile(listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map { VendorKeyEntry("samsung.android.control.cameraClient", VendorKeyType.INT, it, "4") }, 0)
        class Setup(val label: String, val outputs: List<Pair<Size, Int>>, /** Taken in the photo; all when null. */ val shot: List<Pair<Size, Int>>? = null,
            /** See [fullShot]. */ val fullSensor: Boolean = false, /** The preview stops before the photo. */ val still: Boolean = false)
        val jpegFull = full to jpeg; val yuvFull = full to yuv; val small = thumb to yuv; val rawNormal = normal to raw; val rawFull = full to raw
        // Without it a Galaxy S21+ takes 16 MP and enlarges it ("Binning Shot" in its log); 8 was found by trying values on one (lab phone, 2026-12-24).
        // Its driver has room for two pictures of such a photo: a third one is written past the end and the RAW is lost.
        // It looks for the key only when a JPEG or YUV of that size is taken too, and even then the driver cancels the RAW itself ("Equal to flush").
        val fullShot = VendorKeyProfile(listOf(VendorKeyEntry("samsung.android.control.dynamicShotHint", VendorKeyType.INT, VendorKeyScope.REQUEST, "8")), 0)
        val setups = if (!marks) listOf(Setup("RAW $normal", listOf(rawNormal)), Setup("JPEG $full", listOf(jpegFull)), Setup("RAW $full", listOf(full to raw)),
            Setup("JPEG + RAW $full", listOf(jpegFull, full to raw)))
        else listOf(
            Setup("as Samsung", listOf(jpegFull, yuvFull, small), listOf(jpegFull, small)),
            Setup("RAW $normal", listOf(rawNormal)),
            Setup("as Samsung, full sensor", listOf(jpegFull, yuvFull, small), listOf(jpegFull, small), fullSensor = true),
            Setup("as Samsung, full sensor, YUV $full taken", listOf(jpegFull, yuvFull, small), listOf(yuvFull, small), fullSensor = true),
            // The S21+ driver cancels every one of these RAWs itself; another Galaxy may not.
            Setup("full sensor, RAW $full + JPEG taken, preview stopped", listOf(jpegFull, yuvFull, small, rawFull), listOf(jpegFull, rawFull), fullSensor = true, still = true))
        // Galaxy M35, 2026-12-26: the last one gave a real 50 MP RAW on camera 0 and restarted the whole phone on camera 23.
        val risky = if (fullRaw) setups.dropLast(1) else if (SamsungRawCompatibility.exynos) setups.filter { rawFull in it.outputs } else emptyList()
        if (risky.isNotEmpty() && !fullRaw) note("RAW $full is not asked for: it can restart the whole phone on Galaxies with Samsung's own chip")
        for (setup in setups - risky.toSet()) {
            check()
            val readers = ArrayList<ImageReader>()
            var stuck = false
            try {
                val screen = ImageReader.newInstance(screenSize.width, screenSize.height, ImageFormat.PRIVATE, 4, android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE).also(readers::add)
                val readable = if (!marks) null else ImageReader.newInstance(screenSize.width, screenSize.height, yuv, 3).also(readers::add)
                readable?.setOnImageAvailableListener({ r -> while (true) (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
                val pictures = setup.outputs.associateWith { (size, format) ->
                    (if (format == raw) reader(size, format, 1) else ImageReader.newInstance(size.width, size.height, format, 2)).also(readers::add) }
                val answer = runCatching {
                    val configs = readers.map { r -> if (!marks) OutputConfiguration(r.surface) else SamsungOutput.of(r.surface,
                        when { r === screen || r === readable -> SamsungOutput.PREVIEW; r.width == thumb.width -> SamsungOutput.THUMBNAIL; else -> SamsungOutput.PICTURE }) }
                    val parameters = if (!marks) null else VendorKeyApply.buildSessionParameters(device, client, chars, {}).first ?: return@runCatching "the key is not taken"
                    session(configs, parameters)?.let { open ->
                        try {
                            if (!marks) "accepted" else photo(open, screen, pictures.filterKeys { setup.shot == null || it in setup.shot }.values.toList(), client, readable, if (setup.fullSensor) fullShot else null, setup.still)
                                .let { stuck = it.split(" arrived").size - 1 < (setup.shot ?: setup.outputs).size; "accepted, $it" }
                        } finally { runCatching { open.close() } }
                    } ?: "refused"
                }.getOrElse { stuck = true; "error (${it.message})" }
                if (rawFull in setup.outputs && "RAW $full arrived" in answer) rawCame = true
                note("session ${setup.label}: $answer", if (answer.startsWith("accepted") && !stuck) ProbeSession.Tone.OK else ProbeSession.Tone.PLAIN)
            } finally { SensorModeProbe.closeReaders(handler, *readers.toTypedArray()) }
            // A camera that hangs takes nothing more, whatever is asked.
            if (stuck) reopen()
        }
        return rawCame
    }

    private fun reopen() {
        runCatching { device.close() }
        for (wait in listOf(1500L, 4000L, 8000L)) {
            Thread.sleep(wait); check(); lost = null
            runCatching { open() }.onSuccess { device = it; return }
        }
        lost = lost ?: "it did not open again after hanging"
        error("the camera did not open again")
    }

    /** One photo to all of [targets] beside the preview: what arrives within 8 seconds? */
    private fun photo(session: CameraCaptureSession, screen: ImageReader, targets: List<ImageReader>, keys: VendorKeyProfile, readable: ImageReader? = null, extra: VendorKeyProfile? = null, stopPreview: Boolean = false): String {
        val events = java.util.concurrent.ConcurrentLinkedQueue<String>()
        val previews = java.util.concurrent.atomic.AtomicInteger()
        val arrived = CountDownLatch(targets.size)
        screen.setOnImageAvailableListener({ r -> while (true) { (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close(); previews.incrementAndGet() } }, handler)
        targets.forEach { it.setOnImageAvailableListener({ r ->
            runCatching { r.acquireNextImage() }.getOrNull()?.use { img ->
                val pixels = runCatching { img.planes[0].buffer }.getOrNull()
                events += "${name(img.format)} ${img.width}x${img.height} arrived (${pixels?.remaining() ?: "unreadable,"} bytes)"
                // Goes into the logs ZIP: the only way to see whether the size is real.
                if (img.format == ImageFormat.JPEG && pixels != null) runCatching {
                    val bytes = ByteArray(pixels.remaining()).also(pixels::get)
                    File(dir, "camera-${cam.id}-${img.width}x${img.height}${if (extra == null) "" else "-full"}.jpg").writeBytes(bytes)
                }
                if (img.format == ImageFormat.RAW_SENSOR && pixels != null && extra != null) runCatching {
                    val file = File(dir, "camera-${cam.id}-${img.width}x${img.height}.raw16")
                    if (!file.exists()) java.io.FileOutputStream(file).channel.use { it.write(pixels.duplicate()) }
                }
                if (img.format == ImageFormat.RAW_SENSOR && pixels != null) events += "RAW content: " + runCatching { describe(img) }.getOrElse { "$it" }
                arrived.countDown()
            }
        }, handler) }
        fun request(template: Int, to: List<ImageReader>) = device.createCaptureRequest(template).apply {
            to.forEach { addTarget(it.surface) }
            VendorKeyApply.applyRequestKeys(this, keys, chars, null) {}
            if (extra != null && template == CameraDevice.TEMPLATE_STILL_CAPTURE) VendorKeyApply.applyRequestKeys(this, extra, chars, null) {}
        }.build()
        session.setRepeatingRequest(request(CameraDevice.TEMPLATE_PREVIEW, listOfNotNull(screen, readable)), null, handler)
        Thread.sleep(1200)
        if (stopPreview) { session.stopRepeating(); Thread.sleep(400) }
        session.capture(request(CameraDevice.TEMPLATE_STILL_CAPTURE, targets), object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: android.hardware.camera2.TotalCaptureResult) { events += "photo result came (ISO ${result.get(CaptureResult.SENSOR_SENSITIVITY)}, ${(result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1_000_000} ms)" }
            override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: android.hardware.camera2.CaptureFailure) {
                events += "photo failed, reason ${failure.reason}"; repeat(targets.size) { arrived.countDown() }
            }
            override fun onCaptureBufferLost(s: CameraCaptureSession, r: CaptureRequest, target: android.view.Surface, frame: Long) { events += "a buffer was lost" }
        }, handler)
        arrived.await(8, TimeUnit.SECONDS)
        runCatching { session.stopRepeating() }
        Thread.sleep(150)
        return "preview images ${previews.get()}, ${events.distinct().joinToString().ifEmpty { STUCK }}"
    }

    private fun session(readers: List<ImageReader>): CameraCaptureSession? = session(readers.map { OutputConfiguration(it.surface) })

    @JvmName("sessionOf")
    private fun session(outputs: List<OutputConfiguration>, parameters: CaptureRequest? = null): CameraCaptureSession? {
        val ready = CountDownLatch(1)
        val session = AtomicReference<CameraCaptureSession>()
        device.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs,
            { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { session.set(s); ready.countDown() }
                override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
            }).apply { parameters?.let(::setSessionParameters) })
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

    /** RAW photos beside a small preview, once the exposure has settled. [body] takes one: keys, exposure and ISO in; frame codes and the result out. */
    private fun shots(body: (exposure: Long?, iso: Int, shoot: (List<VendorKeyEntry>, Long, Int) -> Pair<ModeShot.Stats, TotalCaptureResult>?) -> Unit) {
        val size = preview() ?: return
        val full = largest(ImageFormat.RAW_SENSOR) ?: return
        val yuv = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
        val raw = reader(full, ImageFormat.RAW_SENSOR, 2)
        yuv.setOnImageAvailableListener({ r -> runCatching { r.acquireLatestImage()?.close() } }, handler)
        val s = session(listOf(yuv, raw))
        try {
            if (s == null) return note("preview + RAW session refused", ProbeSession.Tone.WARN)
            val seen = AtomicReference<TotalCaptureResult>()
            s.setRepeatingRequest(request(CameraDevice.TEMPLATE_PREVIEW, yuv), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(c: CameraCaptureSession, q: CaptureRequest, r: TotalCaptureResult) { seen.set(r) }
            }, handler)
            Thread.sleep(1000)
            s.stopRepeating()
            body(seen.get()?.get(CaptureResult.SENSOR_EXPOSURE_TIME), seen.get()?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100) { keys, ns, iso ->
                val stats = AtomicReference<ModeShot.Stats>(); val result = AtomicReference<TotalCaptureResult>(); val done = CountDownLatch(2)
                raw.setOnImageAvailableListener({ r ->
                    runCatching { r.acquireNextImage()?.use { img -> stats.set(ModeShot.stats(img.planes[0].buffer, img.planes[0].rowStride, img.width, img.height)) } }
                    done.countDown()
                }, handler)
                val q = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(raw.surface)
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns); set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(33_333_333L, ns))
                    if (keys.isNotEmpty()) VendorKeyApply.applyRequestKeys(this, VendorKeyProfile(keys), chars, null) { Log.d("CameraTests", it) }
                }
                s.capture(q.build(), object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(c: CameraCaptureSession, q: CaptureRequest, r: TotalCaptureResult) { result.set(r); done.countDown() }
                    override fun onCaptureFailed(c: CameraCaptureSession, q: CaptureRequest, f: android.hardware.camera2.CaptureFailure) { done.countDown(); done.countDown() }
                }, handler)
                done.await(6 + ns / 1_000_000_000L, TimeUnit.SECONDS)
                stats.get()?.let { a -> result.get()?.let { a to it } }
            }
        } finally {
            runCatching { s?.close() }; Thread.sleep(200); SensorModeProbe.closeReaders(handler, yuv, raw)
        }
    }

    /** Phones can name a wrong black level (an Xperia 1 V lists 0): the shortest exposure shows the real one without covering the lens. */
    private fun blackLevel() = shots { exposure, iso, shoot ->
        val shortest = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)?.lower ?: return@shots note("black level: no shutter range, not measured")
        val ns = exposure?.takeIf { it > shortest * 4 } ?: return@shots note("black level: too bright to measure, or no exposure time")
        val light = shoot(emptyList(), ns, iso); val dark = shoot(emptyList(), shortest, iso)
        if (light == null || dark == null) return@shots note("black level: no RAW frame", ProbeSession.Tone.WARN)
        val real = ModeShot.blackOf(light.first, light.second.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: ns, dark.first, dark.second.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: shortest)
        val told = dark.second.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.toList()
            ?: chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { p -> List(4) { p.getOffsetForIndex(it % 2, it / 2).toFloat() } }
        val white = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: 1023
        val wrong = blackIsWrong(real, told, white)
        note("black level measured ${real.joinToString("/")}, the phone says ${told?.joinToString("/") { "%.0f".format(java.util.Locale.US, it) } ?: "nothing"}, white $white" +
            if (wrong) ": they do not agree" else "", if (wrong) ProbeSession.Tone.WARN else ProbeSession.Tone.PLAIN)
    }

    private fun sensorName() {
        for (k in chars.keys) if (k.name.endsWith("sensorName")) (runCatching { chars.get(k) }.getOrNull() as? ByteArray)?.let {
            note("sensor ${String(it, Charsets.US_ASCII).trim { c -> c <= ' ' }}") }
    }

    /** Sony's own list names 30 s where Android's says 1 s or less: is a longer shutter taken, the normal way or with Sony's own key? */
    private fun longShutter() = shots { _, _, shoot ->
        val range = chars.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) ?: return@shots
        val iso = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower ?: 100
        note("long shutter: Android's limit here is ${range.upper / 1_000_000} ms")
        for (ms in listOf(500L, 2000L)) for (own in listOf(false, true)) {
            check()
            val keys = if (own) listOf(VendorKeyEntry("com.sonymobile.sensor.exposureTimeHint", VendorKeyType.LONG, VendorKeyScope.REQUEST, "${ms * 1_000_000}")) else emptyList()
            val got = shoot(keys, ms * 1_000_000, iso)
            note("long shutter $ms ms${if (own) " with Sony's key" else ""}: " + if (got == null) "no photo" else
                "the phone says ${(got.second.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1_000_000} ms, middle codes ${got.first.cell.joinToString("/") { "${it.middle}" }}")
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
            return fitting(m.availMem, m.threshold, bytes)
        }
        // Asked only for what fits: a HAL that reserves every buffer at once can take the whole phone down (Galaxy, 1.23).
        val hidden = format == ImageFormat.RAW_SENSOR && hiddenRaw != null
        val top = minOf(affordable(), if (hidden) HIDDEN_IMAGES else MAX_IMAGES)
        if (top < 3) { note("${name(format)} $size: memory allows only $top images, not tested (${freeMb()} MB free)"); return }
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

    private fun name(format: Int) = when (format) { ImageFormat.RAW_SENSOR -> "RAW"; ImageFormat.RAW10 -> "RAW10"; ImageFormat.JPEG -> "JPEG"
        ImageFormat.RAW12 -> "RAW12"; ImageFormat.RAW_PRIVATE -> "maker's RAW"; else -> "YUV" }

    private fun freeMb() = ActivityManager.MemoryInfo().also { context.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }.availMem shr 20

    internal companion object {
        /** Images of [bytes] that fit in half of the free memory, staying half above the level where Android starts closing apps. */
        fun fitting(free: Long, low: Long, bytes: Long): Int = (minOf(free / 2, free - low * 3 / 2) / bytes).coerceIn(0, 60).toInt()

        /** Pure: a level off by more than 1/64 of the range tints dark parts visibly. */
        fun blackIsWrong(measured: List<Int>, told: List<Float>?, white: Int): Boolean =
            told != null && measured.zip(told).any { (a, b) -> kotlin.math.abs(a - b) > white / 64f }

        private const val STUCK = "nothing at all from the photo"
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
