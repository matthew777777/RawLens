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
    private const val BESIDE_MS = 1000L
    /** The first photo after a sensor switch may be the empty one. */
    private const val PHOTOS = 3
    /** Side of the saved centre piece: a whole 200 MP frame is 400 MB. */
    private const val PIECE = 2048
    private const val UI_MODULE = "com.vivo.current_ui_module"
    /** Parts of the names of result values that may tell which mode the sensor ran in. */
    private val TELLING = listOf("sensorMode", "raw_capture_type", "fullsize", "DngType", "highresolution", "emosaic")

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

    /** What the session holds beside the full-size RAW. In all but [VIEWFINDER] only the small YUV picture runs before the photo. */
    enum class Outputs { /** RawLens's way. */ VIEWFINDER, /** vivo's own camera: preview, full-size YUV, normal RAW. */ VIVO, VIVO_NO_FULL_YUV, PREVIEW_ONLY,
        /** The outputs of vivo's camera on an X300 Pro: preview, full RAW, full JPEG, normal RAW. The preview never stops. */ RUNNING_JPEG }

    class Way(val name: String, val keys: List<VendorKeyEntry>, /** Of the photo's reader. */ val usage: Long, /** The settings this way is about. */ val fresh: Set<String> = emptySet(),
                    val outputs: Outputs = Outputs.VIEWFINDER, /** On the photo's request only. */ val stillKeys: List<VendorKeyEntry> = emptyList()) {
        /** Settings the phone took, and what it said about each photo. */
        val taken: MutableSet<String> = java.util.concurrent.ConcurrentSkipListSet()
        val facts: MutableList<String> = java.util.concurrent.CopyOnWriteArrayList()
    }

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

    /** X200 Pro and X300 Pro: [ways] gave only empty photos or crashes in every run up to 1.95, so they are not repeated there. */
    private val oldWaysFail = setOf("V2413", "V2413A", "V2502A")

    /**
     * Pure: three settings both phones list and nobody has tried. Their values are unknown, so small numbers: each alone, then together.
     * raw_capture_type reads 0 in every normal photo, so 0 is left out.
     */
    fun newWays(times: Int): List<Way> {
        val first = ways(times).first()
        val full = "vivo.control.advance_fullsize"; val type = "vivo.control.raw_capture_type"; val dng = "vivo.parameter.highResolutionDngType"
        fun way(vararg values: Pair<String, Int>) = Way(
            values.joinToString(" + ") { "${it.first.substringAfterLast('.')} ${it.second}" },
            first.keys + values.flatMap { (name, value) -> VendorKeyScope.entries.map { VendorKeyEntry(name, VendorKeyType.INT, it, "$value") } },
            first.usage, values.map { it.first }.toSet())
        return listOf(way(full to 1), way(type to 1), way(type to 2), way(dng to 1), way(dng to 2), way(full to 1, type to 1, dng to 1))
    }

    fun waysFor(model: String, times: Int): List<Way> = recordedWays(times) + (if (model.uppercase() in oldWaysFail) emptyList() else ways(times)) + vivoWays(times) + newWays(times)

    /**
     * Pure: the 50 MP tele photo of vivo's own camera, as the camera service of an X300 Pro listed it (tester, two recordings of
     * 2026-12-26: normal 50 MP and SuperRAW). The preview carries the same keys as the photo; whether the session does is unknown.
     * Reader usage there: CPU read. is_pro_mode, isCapture and currentModeEx were only watched in the SuperRAW one. In SuperRAW Android counted
     * no picture on any photo output, so that way is last. The main camera, the X200 Pro and 200 MP were not seen; 200 MP is left out.
     */
    fun recordedWays(times: Int): List<Way> {
        if (times != 2) return emptyList()
        val shared = listOf(UI_MODULE to "16", "vivo.control.streamsUsage" to "2,1,0", "vivo.control.session.uiSwitch_state" to "0",
            "vivo.control.ai_highresolution" to "1", "vivo.control.advance_fullsize" to "1")
        val pro = listOf("vivo.control.is_pro_mode" to "1", "vivo.control.isCapture" to "0")
        val mode = VendorKeyEntry("vivo.control.currentModeEx", VendorKeyType.LONG, VendorKeyScope.REQUEST, "256")
        fun way(name: String, usage: Long, own: List<Pair<String, String>>, withMode: Boolean = true): Way {
            val photo = (shared + own).map { (key, value) -> VendorKeyEntry(key, if (',' in value) VendorKeyType.INT_ARRAY else VendorKeyType.INT, VendorKeyScope.REQUEST, value) }
            val keys = photo.map { it.copy(scope = VendorKeyScope.SESSION) } + photo + if (withMode) listOf(mode) else emptyList()
            return Way("X300 Pro's own photo$name", keys, usage, keys.map { it.name }.toSet(), Outputs.RUNNING_JPEG)
        }
        val cpu = HardwareBuffer.USAGE_CPU_READ_OFTEN; val echo = "vivo.control.echo.mode" to "1"
        return listOf(way("", cpu, pro + echo), way(", without the Pro mode keys", cpu, listOf(echo), withMode = false), way(", no buffer flag", 0L, pro + echo),
            way(", buffer flag 0x100000", RawSizePreferenceStore.VENDOR_READER_USAGE, pro + echo),
            way(", SuperRAW", cpu, pro + listOf("vivo.control.echo.mode" to "2", "vivo.control.is_ProRaw_on" to "1")))
    }

    /**
     * Pure: what vivo's own camera sends for a 50 / 200 MP RAW on an X300 Ultra, and a second set with advance_fullsize. Key names, values
     * and outputs as recorded by rawr (GPL-3.0, docs/vivo-fullres.md and tools/vivo_fullres_probe). That phone has a Qualcomm chip.
     */
    fun vivoWays(times: Int): List<Way> {
        val big = times > 2
        fun keys(vararg values: Pair<String, String>) = values.flatMap { (name, value) -> VendorKeyScope.entries.map {
            VendorKeyEntry(name, if (',' in value) VendorKeyType.INT_ARRAY else VendorKeyType.INT, it, value) } }
        val size = arrayOf("vivo.control.ultra_highresolution" to if (big) "1" else "0") + if (big) emptyArray() else arrayOf("vivo.control.ai_highresolution" to "1")
        val own = keys(*size, "vivo.control.is_pro_mode" to "1", "vivo.control.is_ProRaw_on" to "2", UI_MODULE to "74", "vivo.control.echo.mode" to "2",
            "vivo.control.camera_scenery_pro" to "1", "vivo.control.scenery.subfunction" to "5", "vivo.control.session.uiSwitch_state" to "2",
            "vivo.control.streamsUsage" to if (big) "4,1,0,5" else "5,0,1,0,5,0")
        val still = listOf("onlyDng" to 1, "isCapture" to 0, "sensorMode" to 0, "isUpscale" to if (big) 1 else 0, "isPAPNeeded" to 1).map { (name, value) ->
            VendorKeyEntry("vivo.control.$name", if (name == "isPAPNeeded") VendorKeyType.BYTE else VendorKeyType.INT, VendorKeyScope.REQUEST, "$value") }
        val told = setOf("vivo.control.echo.mode", "vivo.control.session.uiSwitch_state", "vivo.control.streamsUsage", UI_MODULE)
        val vendor = RawSizePreferenceStore.VENDOR_READER_USAGE
        val full = keys(*size, UI_MODULE to "16", "vivo.control.is_pro_mode" to "1", "vivo.control.echo.mode" to "1", "vivo.control.eis.config.enable" to "0",
            "vivo.control.advance_fullsize" to "1", "vivo.control.reprocessMode" to "0", "vivo.control.streamsUsage" to "7") +
            VendorKeyEntry("vivo.control.currentModeEx", VendorKeyType.LONG, VendorKeyScope.REQUEST, "256")
        return listOf(Way("vivo's own request", own, 0L, told, Outputs.VIVO, still),
            Way("vivo's own request, buffer flag 0x100000", own, vendor, told, Outputs.VIVO, still),
            Way("vivo's own request, no full-size YUV", own, 0L, told, Outputs.VIVO_NO_FULL_YUV, still),
            Way("advance_fullsize set", full, 0L, setOf("vivo.control.advance_fullsize", "vivo.control.streamsUsage", "vivo.control.currentModeEx"), Outputs.PREVIEW_ONLY))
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
    class Normal(val view: SensorModeProbe.View?, val error: String?, /** What the phone's own exposure chose. */ val exposure: ModeShot.Exposure? = null)

    /** One camera with everything that has to be closed again. */
    @SuppressLint("MissingPermission")
    private class Camera(context: Context, id: String) : AutoCloseable {
        val thread = HandlerThread("vivo-shot").apply { start() }
        val handler = Handler(thread.looper)
        val lost = AtomicReference<String>()
        /** Names of the maker settings the phone took. */
        val taken: MutableSet<String> = java.util.concurrent.ConcurrentSkipListSet()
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
            if (keys.entries.isNotEmpty()) VendorKeyApply.buildSessionParameters(device, keys, chars, { Log.d(TAG, it) }).let { (parameters, report) ->
                parameters?.let(config::setSessionParameters); taken += report.applied
            }
            device.createCaptureSession(config)
            done.await(OPEN_MS, TimeUnit.MILLISECONDS)
            return session != null
        }

        fun request(template: Int, targets: List<ImageReader>, keys: VendorKeyProfile): CaptureRequest.Builder = device.createCaptureRequest(template).apply {
            targets.forEach { addTarget(it.surface) }
            if (keys.entries.isNotEmpty()) taken += VendorKeyApply.applyRequestKeys(this, keys, chars, null) { Log.d(TAG, it) }.applied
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
                if (done.await(3, TimeUnit.SECONDS)) Normal(seen.get(), null, watch.newest.get()?.let(::exposureOf)) else Normal(null, cam.lost.get() ?: "no frame arrived")
            }
        }
    } catch (e: Exception) { Log.w(TAG, "camera ${rear.id}", e); Normal(null, e.message ?: "$e") }

    /** One try. Never throws for a camera that fails. */
    fun take(context: Context, rear: Rear, way: Way, size: Size2, normal: Normal?, dng: File): Shot {
        val keys = VendorKeyProfile(way.keys)
        var refused = true
        return try {
            Camera(context, rear.id).use { cam ->
                val photo = cam.reader(size.width, size.height, ImageFormat.RAW_SENSOR, if (size.width > 10_000) 2 else 4, way.usage)
                val watch = Watch(); val frames = AtomicInteger(); val shot = AtomicReference<Shot>()
                val latest = AtomicReference<Shot>(); val readable = AtomicReference<String>(); val seen = java.util.concurrent.CopyOnWriteArrayList<String>()
                drain(photo, cam.handler) { img ->
                    try {
                        latest.set(null)
                        val s = measure(img, cam.chars, watch.newest.get(), normal?.view, way, dng, keep = { new -> shot.get()?.let { it.empty || new } ?: true })
                        latest.set(s)
                        seen += if (s.empty) "empty" else "pixels"
                        // The last photo counts, but an empty one never replaces a photo with pixels.
                        if (shot.get()?.empty != false || !s.empty) shot.set(s)
                    } catch (e: RuntimeException) { readable.set("the photo came but could not be read: $e") }
                    finally { frames.incrementAndGet() }
                }
                if (!try { viewfinderPhotos(cam, rear, photo, keys, watch, frames, way, normal?.exposure, latest::get) { refused = false } } finally { way.taken += cam.taken }) return Shot(cam.lost.get() == null, cam.lost.get() ?: "session refused")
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
    private fun viewfinderPhotos(cam: Camera, rear: Rear, photo: ImageReader, keys: VendorKeyProfile, watch: Watch, photos: AtomicInteger, way: Way, metered: ModeShot.Exposure?, latest: () -> Shot?, configured: () -> Unit): Boolean {
        val raw = cam.reader(rear.raw.width, rear.raw.height, ImageFormat.RAW_SENSOR, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN)
        val photosBegun = AtomicBoolean()
        val yuv = cam.chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(ImageFormat.YUV_420_888).orEmpty().filter { it.width >= 320 && it.height >= 240 }
        val area = compareBy<Size> { it.width.toLong() * it.height }
        val small = yuv.filter { kotlin.math.abs(it.width.toLong() * rear.raw.height - it.height.toLong() * rear.raw.width) <= it.width.toLong() * rear.raw.height / 100 }
            .minWithOrNull(area) ?: yuv.minWithOrNull(area) ?: Size(640, 480)
        val own = way.outputs != Outputs.VIEWFINDER
        val view = if (own) yuv.firstOrNull { it.width == 1440 && it.height == 1080 } ?: small else small
        val fullYuv = if (way.outputs == Outputs.VIVO) cam.reader(photo.width, photo.height, ImageFormat.YUV_420_888, 1, HardwareBuffer.USAGE_CPU_READ_OFTEN).also { drain(it, cam.handler) } else null
        val companion = cam.reader(view.width, view.height, ImageFormat.YUV_420_888, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN)
        val running = way.outputs == Outputs.RUNNING_JPEG
        val picture = AtomicReference<String>()
        val jpeg = if (running) cam.reader(photo.width, photo.height, ImageFormat.JPEG, 2, HardwareBuffer.USAGE_CPU_READ_OFTEN).also { r -> drain(r, cam.handler) { picture.set(jpegText(it)) } } else null
        // Is the normal RAW taken together with the photo empty too?
        val beside = AtomicReference<String>()
        drain(raw, cam.handler) { img ->
            if (photosBegun.get()) beside.set(img.planes[0].let { ModeShot.stats(it.buffer, it.rowStride, img.width, img.height) }.let { s -> "${s.cell.minOf { it.min }}..${s.cell.maxOf { it.max }}" })
        }
        drain(companion, cam.handler)
        // vivo's order: streamsUsage names the outputs by their place.
        val outputs = if (own) listOfNotNull(companion, photo, fullYuv, jpeg, raw.takeIf { way.outputs != Outputs.PREVIEW_ONLY }) else listOf(raw, companion, photo)
        if (!cam.configure(outputs, keys)) return false
        configured()
        val session = cam.session!!
        session.setRepeatingRequest(cam.request(CameraDevice.TEMPLATE_PREVIEW, if (own) listOf(companion) else listOf(raw, companion), keys).build(), watch, cam.handler)
        Thread.sleep(AE_MS)
        val seen = watch.newest.get() ?: throw IllegalStateException(cam.lost.get() ?: "the viewfinder beside it gives no frame")
        val ns = seen.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
        val iso = seen.get(CaptureResult.SENSOR_SENSITIVITY) ?: 100
        fun CaptureRequest.Builder.manual(gain: Int) = apply {
            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns); set(CaptureRequest.SENSOR_SENSITIVITY, gain)
            set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(ns, 33_333_333L))
        }
        // vivo's own sets name their module themselves.
        val still = if (own) keys else keys.mergedWith(VivoCameraGate.uiModule)
        val decided = CountDownLatch(1)
        if (!running) session.setRepeatingRequest(cam.request(CameraDevice.TEMPLATE_PREVIEW, listOf(companion), still)
            .manual(cam.chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower ?: 100).apply {
                cam.chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.filter { it.upper <= 30 }?.maxByOrNull { it.upper - it.lower }
                    ?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            }.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) = decided.countDown()
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) = decided.countDown()
            }, cam.handler)
        if (!running) {
            decided.await(DECISION_MS, TimeUnit.MILLISECONDS)
            session.stopRepeating()
        }
        photosBegun.set(true)
        val shots = Watch()
        repeat(PHOTOS) { n ->
            val before = photos.get()
            session.capture(cam.request(CameraDevice.TEMPLATE_STILL_CAPTURE, listOfNotNull(photo, jpeg, raw.takeIf { it in outputs }), still.mergedWith(VendorKeyProfile(way.stillKeys)).mergedWith(VivoCameraGate.stillKeys(System.currentTimeMillis())))
                .apply { if (!running) manual(iso) }.build(), shots, cam.handler)
            val end = SystemClock.elapsedRealtime() + PHOTO_MS
            while (photos.get() == before && shots.failed.get() == 0 && cam.lost.get() == null && SystemClock.elapsedRealtime() < end) Thread.sleep(20)
            shots.newest.get()?.let { result ->
                val mode = result.keys.filter { k -> TELLING.any { it in k.name } }.joinToString { k ->
                    val value = runCatching { result.get(k) }.getOrNull()
                    "${k.name.substringAfterLast('.')}=${(value as? IntArray)?.contentToString() ?: value}" }
                // It comes on its own, often just after the photo.
                val until = SystemClock.elapsedRealtime() + BESIDE_MS
                while (raw in outputs && beside.get() == null && cam.lost.get() == null && SystemClock.elapsedRealtime() < until) Thread.sleep(20)
                while (jpeg != null && picture.get() == null && cam.lost.get() == null && SystemClock.elapsedRealtime() < until) Thread.sleep(20)
                way.facts += "photo ${n + 1}: ${mode.ifEmpty { "no mode named" }}, normal RAW beside it: ${beside.getAndSet(null) ?: "none"}" +
                    if (jpeg == null) "" else ", JPEG: ${picture.getAndSet(null) ?: "none"}"
                Log.i(TAG, "photo ${n + 1}: ${(result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1000} us, ISO ${result.get(CaptureResult.SENSOR_SENSITIVITY)}, ${mode.ifEmpty { "no mode named" }}")
            }
            if (photos.get() == before) { watch.failed.addAndGet(shots.failed.get()); return true }
        }
        // The photos above ran at a fixed 10 ms, ISO 100 on the X300 Pro. RawLens names its own exposure: does that work, and up to which ISO?
        if (running && metered != null && latest()?.empty == false) for (e in exposures(metered)) {
            val before = photos.get(); val one = Watch()
            session.capture(cam.request(CameraDevice.TEMPLATE_STILL_CAPTURE, listOfNotNull(photo, jpeg, raw), still.mergedWith(VivoCameraGate.stillKeys(System.currentTimeMillis()))).apply {
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, e.ns); set(CaptureRequest.SENSOR_SENSITIVITY, e.iso)
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(e.ns, 33_333_333L))
            }.build(), one, cam.handler)
            val end = SystemClock.elapsedRealtime() + PHOTO_MS
            while ((photos.get() == before || one.newest.get() == null) && one.failed.get() == 0 && cam.lost.get() == null && SystemClock.elapsedRealtime() < end) Thread.sleep(20)
            val asked = "asked for ${e.ns / 1000} us, ISO ${e.iso}: "
            if (photos.get() == before) { way.facts += asked + (cam.lost.get() ?: "no photo"); return true }
            val got = one.newest.get()?.let(::exposureOf); val s = latest()
            val mode = one.newest.get()?.let { r -> r.keys.firstOrNull { it.name == "vivo.control.sensorMode" }?.let { (runCatching { r.get(it) }.getOrNull() as? IntArray)?.firstOrNull() } }
            way.facts += asked + "viewfinder ISO ${watch.newest.get()?.get(CaptureResult.SENSOR_SENSITIVITY) ?: "?"}, got ${got?.let { "${it.ns / 1000} us, ISO ${it.iso}" } ?: "no data"}, sensorMode ${mode ?: "not said"}, " +
                if (s?.stats == null || s.empty) "EMPTY" else "${s.fill}, colour blocks ${s.block}, middle ${s.stats.cell.maxOf { it.middle }}, highest ${s.stats.cell.maxOf { it.max }}"
        }
        return true
    }

    private fun exposureOf(r: CaptureResult): ModeShot.Exposure? =
        ModeShot.Exposure(r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return null, r.get(CaptureResult.SENSOR_SENSITIVITY) ?: return null).takeIf { it.ns > 0 && it.iso > 0 }

    /** Pure: the same brightness at rising ISO, as far as a hand can hold it, then the phone's own choice: the last good photo is the one that is saved. */
    fun exposures(metered: ModeShot.Exposure): List<ModeShot.Exposure> = listOf(100, 200, 400, 800, 1600, 3200, 6400).map { iso ->
        ModeShot.Exposure((metered.ns.toDouble() * metered.iso / iso).toLong().coerceIn(100_000L, 100_000_000L), iso) } + metered

    /** Whether a JPEG holds a picture: an empty RAW beside a good JPEG says the sensor did run at full size. */
    private fun jpegText(img: Image): String {
        val bytes = img.planes[0].buffer.let { b -> ByteArray(b.remaining()).also(b::get) }
        val small = android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size, android.graphics.BitmapFactory.Options().apply { inSampleSize = 32 })
            ?: return "${bytes.size / 1024} KB, not readable"
        val pixels = IntArray(small.width * small.height).also { small.getPixels(it, 0, small.width, 0, 0, small.width, small.height) }
        small.recycle()
        val green = pixels.map { it shr 8 and 0xff }
        return "${bytes.size / 1024} KB, " + if (green.max() - green.min() < 8) "one flat colour" else "holds a picture"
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
