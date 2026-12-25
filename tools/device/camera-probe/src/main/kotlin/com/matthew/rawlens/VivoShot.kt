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
import android.util.Size
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Full-size photos of vivo's rear cameras, each way on each camera even when it crashed the camera service on another one.
 * The caller holds [VivoCameraGate] before the camera opens until it is closed.
 */
internal object VivoShot {
    private const val TAG = "VivoShot"
    private const val OPEN_MS = 5000L
    private const val AE_MS = 1800L
    private const val DECISION_MS = 1500L
    private const val PHOTO_MS = 10_000L
    /** The first photo after a sensor switch may be the empty one. */
    private const val PHOTOS = 3
    /** Side of the saved centre piece: a whole 200 MP frame is 400 MB. */
    private const val PIECE = 2048

    fun offered(): Boolean = VivoCameraGate.supported()

    class Rear(val id: String, val raw: Size, val mm: Int, /** Sensor size and pixels: the same for a lens and its teleconverter entry. */ val sensor: String)

    /** Rear cameras with a lens of their own, by number. Numbers in [skip] are not read. */
    fun rear(context: Context, skip: Set<String>): List<Rear> {
        val manager = context.getSystemService(CameraManager::class.java)
        return (0..9).map { "$it" }.filter { it !in skip }.mapNotNull { id ->
            runCatching {
                val c = manager.getCameraCharacteristics(id)
                val raw = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height }
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK || c.physicalCameraIds.isNotEmpty() || raw == null) null else {
                    val size = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)!!
                    val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 0f
                    Rear(id, raw, Math.round(focal * 43.27 / Math.hypot(size.width.toDouble(), size.height.toDouble())).toInt(), "$size $raw")
                }
            }.getOrNull()
        }
    }

    /** Pure: the widest entry of every sensor; the others are the same sensor behind a teleconverter. */
    fun ownSensors(all: List<Rear>): List<Rear> = all.groupBy { it.sensor }.values.map { same -> same.minBy { it.mm } }.sortedBy { it.id.toIntOrNull() ?: Int.MAX_VALUE }

    /** Pure: [times] the normal size, then the sizes known from the X200 Ultra and X300 Ultra. */
    fun sizes(raw: Size2, times: Int): List<Size2> =
        listOf(Size2(raw.width * times, raw.height * times), Size2(4096 * times, 3072 * times), Size2(4080 * times, 3072 * times)).distinct().take(2)
    data class Size2(val width: Int, val height: Int) { override fun toString() = "${width}x$height" }

    class Way(val name: String, val keys: List<VendorKeyEntry>, /** Of the photo's reader. */ val usage: Long)

    /**
     * Pure: RawLens's X300 Ultra way (photo inside the running viewfinder session, after a decision frame) with other buffer flags,
     * best chance first. On an X300 Pro (1.34) it gave empty photos with GPU_DATA, and every photo without the viewfinder crashed
     * the camera service; its front camera gives 50 MP with 0x100000.
     */
    fun ways(times: Int): List<Way> {
        val photo = VivoCameraGate.highResKeys.entries.map { if (times > 2 && it.name == "vivo.control.ai_highresolution") it.copy(name = "vivo.control.ultra_highresolution") else it }
        val vendor = RawSizePreferenceStore.VENDOR_READER_USAGE
        return listOf(Way("buffer flag 0x100000", photo, vendor), Way("buffer flag 0x100000 + CPU", photo, vendor or HardwareBuffer.USAGE_CPU_READ_OFTEN),
            Way("buffer flag CPU", photo, HardwareBuffer.USAGE_CPU_READ_OFTEN), Way("buffer flag GPU_DATA", photo, HardwareBuffer.USAGE_GPU_DATA_BUFFER),
            Way("buffer flag 0x100000, no ProRaw key", photo.filterNot { it.name == "vivo.control.is_ProRaw_on" }, vendor))
    }

    /** Main and tele: on the ultra-wide every way crashed the camera service (1.34). */
    fun worthTrying(rear: Rear): Boolean = rear.mm in 20..140

    class Shot(/** The phone refused the session: another size may still open. */ val refused: Boolean, val error: String?, val frames: Int = 0, val size: Size2? = null,
               val stats: ModeShot.Stats? = null, val block: Int = 0, /** Which parts of the buffer hold pixels. */ val fill: String? = null,
               /** 1 = the same view as the normal picture, 2 or 4 = its centre, 0 = could not be compared. */ val view: Int = 0,
               val exposure: String = "", val dng: File? = null) {
        /** Not one pixel was written: even black is about 60 on these sensors. */
        val empty: Boolean get() = stats != null && stats.cell.all { it.max == 0 }
        /** What each photo of the try held. */
        var photos: String = ""
        val works: Boolean get() = stats != null && fill == "buffer full" && view == 1 && stats.cell.any { it.max - it.min >= 16 }
    }

    /** Pure: start of the centre piece in whole 16-pixel steps, so the colour filter keeps its phase. */
    fun pieceStart(length: Int, piece: Int): Int = ((length - piece) / 2).coerceAtLeast(0) / 16 * 16

    private fun savePiece(img: Image, stats: ModeShot.Stats, chars: CameraCharacteristics, result: CaptureResult?, note: String, file: File, side: Int) {
        val plane = img.planes[0]
        val w = minOf(side, img.width); val h = minOf(side, img.height)
        val at = pieceStart(img.height, h) * plane.rowStride + pieceStart(img.width, w) * 2
        val pixels: ByteBuffer = plane.buffer.duplicate().apply { position(at) }.slice()
        val cfa = when (chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)) {
            1 -> listOf(1, 0, 2, 1); 2 -> listOf(1, 2, 0, 1); 3 -> listOf(2, 1, 1, 0); else -> listOf(0, 1, 1, 2)
        }
        val matrix = chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)
        val white = ModeShot.whiteOf(stats, null)
        val info = PlainDng.Info(w, h, List(4) { (white + 1) / 16 }, white, cfa, Build.MANUFACTURER, Build.MODEL, note,
            result?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L, result?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100,
            List(9) { matrix?.getElement(it % 3, it / 3)?.toDouble() ?: if (it % 4 == 0) 1.0 else 0.0 },
            chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 21,
            result?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { it.toDouble() } ?: listOf(0.5, 1.0, 0.6), block = SensorModeProbe.blockIn(img))
        file.outputStream().buffered(1 shl 20).use { PlainDng.write(it, pixels, plane.rowStride, info) }
    }

    /** The normal picture, to compare full-size ones with; also shows that the camera is alive. */
    class Normal(val view: SensorModeProbe.View?, val error: String?)

    /** One camera with everything that has to be closed again. */
    @SuppressLint("MissingPermission")
    private class Camera(context: Context, id: String) : AutoCloseable {
        val thread = HandlerThread("vivo-shot").apply { start() }
        val handler = Handler(thread.looper)
        val lost = AtomicReference<String>()
        val readers = ArrayList<ImageReader>()
        val chars: CameraCharacteristics
        val device: CameraDevice
        var session: CameraCaptureSession? = null
        private val opened = AtomicReference<CameraDevice>()

        init {
            try {
                val manager = context.getSystemService(CameraManager::class.java)
                chars = manager.getCameraCharacteristics(id)
                val ready = CountDownLatch(1)
                manager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(d: CameraDevice) { opened.set(d); ready.countDown() }
                    override fun onDisconnected(d: CameraDevice) { lost.set("the camera was disconnected"); d.close(); ready.countDown() }
                    override fun onError(d: CameraDevice, code: Int) { lost.set("camera error $code"); d.close(); ready.countDown() }
                }, handler)
                ready.await(OPEN_MS, TimeUnit.MILLISECONDS)
                device = opened.get()?.takeIf { lost.get() == null } ?: throw IllegalStateException(lost.get() ?: "the camera did not open")
            } catch (e: Exception) { close(); throw e }
        }

        fun reader(width: Int, height: Int, format: Int, buffers: Int, usage: Long) = ImageReader.newInstance(width, height, format, buffers, usage).also { readers += it }

        /** False = refused. */
        fun configure(outputs: List<ImageReader>, keys: VendorKeyProfile): Boolean {
            val done = CountDownLatch(1)
            val config = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs.map { OutputConfiguration(it.surface) }, { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; done.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { done.countDown() }
                })
            if (keys.entries.isNotEmpty()) VendorKeyApply.buildSessionParameters(device, keys, chars, { Log.d(TAG, it) }).first?.let(config::setSessionParameters)
            device.createCaptureSession(config)
            done.await(OPEN_MS, TimeUnit.MILLISECONDS)
            return session != null
        }

        fun request(template: Int, targets: List<ImageReader>, keys: VendorKeyProfile): CaptureRequest.Builder = device.createCaptureRequest(template).apply {
            targets.forEach { addTarget(it.surface) }
            if (keys.entries.isNotEmpty()) VendorKeyApply.applyRequestKeys(this, keys, chars, null) { Log.d(TAG, it) }
        }

        override fun close() {
            runCatching { session?.close() }
            runCatching { opened.get()?.close() }
            // The camera closes on its own time; vivo's permission must outlive it.
            SensorModeProbe.closeReaders(handler, *readers.toTypedArray())
            thread.quitSafely()
        }
    }

    /** Reads every image on the camera thread and keeps the newest result. */
    private class Watch : CameraCaptureSession.CaptureCallback() {
        val newest = AtomicReference<TotalCaptureResult>()
        val completed = AtomicInteger(); val failed = AtomicInteger()
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) { newest.set(result); completed.incrementAndGet() }
        override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) { failed.incrementAndGet() }
    }

    private fun drain(reader: ImageReader, handler: Handler, onImage: (Image) -> Unit = {}) = reader.setOnImageAvailableListener({ r ->
        while (true) {
            val img = runCatching { r.acquireNextImage() }.getOrNull() ?: break
            try { onImage(img) } catch (e: RuntimeException) { Log.w(TAG, "frame not readable", e) } finally { img.close() }
        }
    }, handler)

    fun normal(context: Context, rear: Rear, dng: File): Normal = try {
        Camera(context, rear.id).use { cam ->
            val raw = cam.reader(rear.raw.width, rear.raw.height, ImageFormat.RAW_SENSOR, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN)
            val seen = AtomicReference<SensorModeProbe.View>(); val watch = Watch(); val last = AtomicBoolean(); val done = CountDownLatch(1)
            drain(raw, cam.handler) { img ->
                if (last.compareAndSet(true, false)) {
                    seen.set(SensorModeProbe.view(img)?.first)
                    val p = img.planes[0]
                    savePiece(img, ModeShot.stats(p.buffer, p.rowStride, img.width, img.height), cam.chars, watch.newest.get(), "normal, centre", dng, PIECE / 2)
                    done.countDown()
                }
            }
            if (!cam.configure(listOf(raw), VendorKeyProfile())) Normal(null, "session refused") else {
                cam.session!!.setRepeatingRequest(cam.request(CameraDevice.TEMPLATE_PREVIEW, listOf(raw), VendorKeyProfile()).build(), watch, cam.handler)
                Thread.sleep(AE_MS)
                last.set(true)
                if (done.await(3, TimeUnit.SECONDS)) Normal(seen.get(), null) else Normal(null, cam.lost.get() ?: "no frame arrived")
            }
        }
    } catch (e: Exception) { Log.w(TAG, "camera ${rear.id}", e); Normal(null, e.message ?: "$e") }

    /** One try. Never throws for a camera that fails. */
    fun take(context: Context, rear: Rear, way: Way, size: Size2, normal: SensorModeProbe.View?, dng: File): Shot {
        val keys = VendorKeyProfile(way.keys)
        var refused = true
        return try {
            Camera(context, rear.id).use { cam ->
                val photo = cam.reader(size.width, size.height, ImageFormat.RAW_SENSOR, if (size.width > 10_000) 2 else 4, way.usage)
                val watch = Watch(); val frames = AtomicInteger(); val shot = AtomicReference<Shot>()
                val readable = AtomicReference<String>(); val seen = java.util.concurrent.CopyOnWriteArrayList<String>()
                drain(photo, cam.handler) { img ->
                    try {
                        val s = measure(img, cam.chars, watch.newest.get(), normal, way, dng, keep = { new -> shot.get()?.let { it.empty || new } ?: true })
                        seen += if (s.empty) "empty" else "pixels"
                        // The last photo counts, but an empty one never replaces a photo with pixels.
                        if (shot.get()?.empty != false || !s.empty) shot.set(s)
                    } catch (e: RuntimeException) { readable.set("the photo came but could not be read: $e") }
                    finally { frames.incrementAndGet() }
                }
                if (!viewfinderPhotos(cam, rear, photo, keys, watch, frames) { refused = false }) return Shot(cam.lost.get() == null, cam.lost.get() ?: "session refused")
                shot.get()?.also { it.photos = seen.joinToString() }
                    ?: Shot(false, readable.get() ?: cam.lost.get() ?: "no photo arrived (${frames.get()} frames, ${watch.failed.get()} failed)", frames.get())
            }
        } catch (e: Exception) {
            Log.w(TAG, "camera ${rear.id} $size ${way.name}", e)
            Shot(refused, e.message ?: "$e")
        }
    }

    /**
     * As RawCameraController does for the X300 Ultra: normal RAW, a small companion stream and the photo output in one session;
     * then companion-only frames at the lowest ISO make the camera software choose full size, and [PHOTOS] photos follow one by one with nothing repeating.
     * False = session refused. [photos] counts the pictures that arrived.
     */
    private fun viewfinderPhotos(cam: Camera, rear: Rear, photo: ImageReader, keys: VendorKeyProfile, watch: Watch, photos: AtomicInteger, configured: () -> Unit): Boolean {
        val raw = cam.reader(rear.raw.width, rear.raw.height, ImageFormat.RAW_SENSOR, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN)
        val yuv = cam.chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.YUV_420_888).orEmpty().filter { it.width >= 320 && it.height >= 240 }
        val area = compareBy<Size> { it.width.toLong() * it.height }
        val small = yuv.filter { kotlin.math.abs(it.width.toLong() * rear.raw.height - it.height.toLong() * rear.raw.width) <= it.width.toLong() * rear.raw.height / 100 }
            .minWithOrNull(area) ?: yuv.minWithOrNull(area) ?: Size(640, 480)
        val companion = cam.reader(small.width, small.height, ImageFormat.YUV_420_888, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN)
        drain(raw, cam.handler); drain(companion, cam.handler)
        if (!cam.configure(listOf(raw, companion, photo), keys)) return false
        configured()
        val session = cam.session!!
        session.setRepeatingRequest(cam.request(CameraDevice.TEMPLATE_PREVIEW, listOf(raw, companion), keys).build(), watch, cam.handler)
        Thread.sleep(AE_MS)
        val seen = watch.newest.get() ?: throw IllegalStateException(cam.lost.get() ?: "the viewfinder beside it gives no frame")
        val ns = seen.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
        val iso = seen.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100
        fun CaptureRequest.Builder.manual(gain: Int) = apply {
            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns); set(CaptureRequest.SENSOR_SENSITIVITY, gain)
            set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(ns, 33_333_333L))
        }
        val still = keys.mergedWith(VivoCameraGate.uiModule)
        val decided = CountDownLatch(1)
        session.setRepeatingRequest(cam.request(CameraDevice.TEMPLATE_PREVIEW, listOf(companion), still)
            .manual(cam.chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower ?: 100).apply {
                cam.chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.filter { it.upper <= 30 }?.maxByOrNull { it.upper - it.lower }
                    ?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            }.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) = decided.countDown()
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) = decided.countDown()
            }, cam.handler)
        decided.await(DECISION_MS, TimeUnit.MILLISECONDS)
        session.stopRepeating()
        val shots = Watch()
        repeat(PHOTOS) { n ->
            val before = photos.get()
            session.capture(cam.request(CameraDevice.TEMPLATE_STILL_CAPTURE, listOf(photo, raw), still.mergedWith(VivoCameraGate.stillKeys(System.currentTimeMillis())))
                .manual(iso).build(), shots, cam.handler)
            val end = SystemClock.elapsedRealtime() + PHOTO_MS
            while (photos.get() == before && shots.failed.get() == 0 && cam.lost.get() == null && SystemClock.elapsedRealtime() < end) Thread.sleep(20)
            shots.newest.get()?.let { result ->
                val mode = result.keys.filter { "sensorMode" in it.name }.joinToString { k ->
                    val value = runCatching { result.get(k) }.getOrNull()
                    "${k.name.substringAfterLast('.')}=${(value as? IntArray)?.contentToString() ?: value}" }
                Log.i(TAG, "photo ${n + 1}: ${(result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1000} us, ISO ${result.get(CaptureResult.SENSOR_SENSITIVITY)}, ${mode.ifEmpty { "no mode named" }}")
            }
            if (photos.get() == before) { watch.failed.addAndGet(shots.failed.get()); return true }
        }
        return true
    }

    private fun measure(img: Image, chars: CameraCharacteristics, result: CaptureResult?, normal: SensorModeProbe.View?, way: Way, dng: File, /** Whether a photo with (true) or without pixels goes to the DNG. */ keep: (Boolean) -> Boolean): Shot {
        val plane = img.planes[0]
        val stats = ModeShot.stats(plane.buffer, plane.rowStride, img.width, img.height)
        val seen = SensorModeProbe.view(img)
        val view = if (normal != null && seen != null) seen.first.cropOf(normal) else 0
        val fill = SensorModeProbe.filled(img)
        val exposure = result?.let { "${(it.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1000} us, ISO ${it.get(CaptureResult.SENSOR_SENSITIVITY)}" }.orEmpty()
        if (keep(stats.cell.all { it.max == 0 }.not())) savePiece(img, stats, chars, result, "${way.name}, centre of ${img.width}x${img.height}", dng, PIECE)
        return Shot(false, null, 1, Size2(img.width, img.height), stats, seen?.second ?: 0, fill, view, exposure, dng)
    }
}
