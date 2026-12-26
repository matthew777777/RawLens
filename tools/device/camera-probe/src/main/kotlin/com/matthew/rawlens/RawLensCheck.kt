// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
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
import android.util.Range
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Takes a photo and a short burst with every lens of this phone's built-in RawLens profile, asking the camera for the same things
 * in the same order as RawLens's RawCameraController does: viewfinder session, focus, photo session, still. The profile is
 * RawLens's own file. The controller's recovery steps, the merge and the development are not part of it.
 */
internal object RawLensCheck {
    private const val TAG = "RawLensCheck"
    private const val VIEWFINDER_MS = 2500L
    /** More time for the focus, when it needs it. */
    private const val FOCUS_MS = 2500L
    private val AF_READY = setOf(CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED, CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
    private const val PHOTO_MS = 10_000L
    private const val RETRY_MS = 6_000L
    private const val FIRST_FRAME_MS = 3500L
    private const val RESTING_FRAMES = 3
    private const val FULL_BURST = 3
    private const val BURST = 4
    private const val MODE = "com.qti.sensorbps.mode_index"
    /** Side of the piece of each photo that goes into the ZIP. */
    private const val PIECE_W = 2048
    private const val PIECE_H = 1536

    /** This phone's profiles with the routes it lists, as RawLens loads them. */
    fun profiles(context: Context): List<DeviceLensProfiles.Profile> = DeviceLensProfiles.matching().map { p ->
        DeviceLensProfiles.resolve(p) { DeviceLensProfiles.routeListed(context, it) }
    }

    fun offered(): Boolean = DeviceLensProfiles.matching().isNotEmpty()

    private const val REFUSED = "the viewfinder session was refused"
    private const val NO_ZOOM = "the in-sensor zoom did not start"
    private const val NOT_FULL = "not a full photo"
    private const val NOT_BACK = "the viewfinder did not come back"

    /** What the lens search does otherwise than RawLens in a photo session of its own. */
    enum class Way(val text: String) {
        BARE("no photo keys on the preview"), NO_FOCUS("no focus distance"), THREE("3 preview buffers instead of 4"), AUTO("the phone's own exposure"),
        SPARE("no focus mode, focus trigger, shot type or frame time on the photo"), QUICK("the photo as soon as the exposure is ready")
    }
    /** How the camera may come back from a photo session whose preview frames hang. */
    enum class Return(val text: String, val flush: Boolean) {
        SILENT("the preview beside the photo never started", false), ONE("all photos in one session", true),
        FLUSH("waiting frames thrown away after the photo", true)
    }

    /**
     * Pure: which ways back are worth a try. A lens with a plain preview already throws the waiting frames away, which works but
     * takes 5 s on the Xiaomi 15, so there only a quicker way is of interest, also when the lens works.
     */
    fun waysBack(photo: LensPhoto?, problem: String?): List<Return> = when {
        photo?.separateSession != true || photo.preview == null -> emptyList()
        photo.plainPreview && !photo.burstInSession && (problem == null || returnFailed(problem)) -> listOf(Return.SILENT, Return.ONE)
        returnFailed(problem) -> Return.entries
        else -> emptyList()
    }

    /** Pure: the photo came, but the viewfinder after it did not (Xiaomi 15, 14 mm and front, 2026-12-25). */
    fun returnFailed(problem: String?): Boolean = problem != null && NOT_BACK in problem

    class Retry(val ways: Set<Way>, /** No viewfinder before the photo. */ val alone: Boolean) {
        val text: String get() = if (ways.size == Way.entries.size - 1) "all but: " + (Way.entries - ways).joinToString { it.text }
            else if (ways.size == Way.entries.size) "all as in the lens search" + if (alone) ", no viewfinder before it" else ", after the viewfinder"
            else "only " + ways.joinToString { it.text }
    }

    /**
     * Pure: the next try for a full-size photo that never came, from which earlier ones brought a photo; null = nothing more to learn.
     * A Xiaomi 15 gave its 14 mm and front photos in the lens search and not here (2026-12-25): first everything as there, then one
     * difference at a time until one is enough. When none is, everything but one at a time: a try that fails names a needed one.
     */
    fun nextRetry(came: List<Boolean>): Retry? {
        val all = Way.entries.toSet()
        return when {
            came.isEmpty() -> Retry(all, true)
            !came[0] -> null
            came.size == 1 -> Retry(all, false)
            !came[1] || came.drop(2).take(all.size).any { it } -> null
            came.size < 2 + all.size -> Retry(setOf(Way.entries[came.size - 2]), false)
            else -> Way.entries.getOrNull(came.size - 2 - all.size)?.let { Retry(all - it, false) }
        }
    }
    private val AE_RESULTS = setOf(CaptureResult.CONTROL_AE_STATE_CONVERGED, CaptureResult.CONTROL_AE_STATE_LOCKED,
        CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED, CaptureResult.CONTROL_AE_STATE_PRECAPTURE)

    /** 16-bit codes of a frame. */
    class Pixels(val data: ByteBuffer, val stride: Int, val width: Int, val height: Int)

    /** What a photo looks like, for [faults]. */
    data class Seen(
        val fill: String, /** 1 Bayer, 2 Quad, 4 = 4x4, 0 = not measured. */ val block: Int,
        val low: Int, val middle: Int, val high: Int, /** Two colours end at the same highest code. */ val clippedAt: Int?,
        val black: Double, val white: Double, /** 1 = same view as the viewfinder, 2 / 4 = only its centre, 0 = unknown. */ val crop: Int,
    )

    /** Pure: an exposure this long and sensitive is the room's darkness, not a camera stuck at a short one (Sharp: 269 us, ISO 50). */
    fun darkRoom(e: ModeShot.Exposure): Boolean = e.ns.toDouble() * e.iso >= 25_000_000.0 * 1600

    /** Pure: autofocus reported nothing but "off" or "not in focus" and the lens never moved. RawCameraController.noteThreeAProbe's rule. */
    fun focusDead(afStates: Set<Int>, distances: Set<Float>): Boolean = afStates.isNotEmpty() && distances.isNotEmpty() &&
        afStates.all { it == CaptureResult.CONTROL_AF_STATE_INACTIVE || it == CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED } &&
        distances.max() - distances.min() <= 0.02f

    /** Pure: [lens] asks for an f-number and the phone reports another one. */
    fun wrongAperture(lens: DeviceLensProfiles.Lens, reported: Float?): String? {
        val wanted = lens.entries.firstOrNull { it.name == ReportedSettings.XIAOMI_APERTURE }?.value ?: return null
        return if (ReportedSettings.apertureReached("f/$wanted", reported?.toString()) == false) "the aperture stayed at f/$reported, the lens asks for f/$wanted" else null
    }

    /** Pure: [lens] asks for a sensor mode and the phone reports another one: the photo may be an ordinary one. */
    fun otherMode(lens: DeviceLensProfiles.Lens, reported: String?): String? {
        val wanted = lens.entries.firstOrNull { it.name == VendorSensorModePolicy.CURRENT_MODE }?.value ?: return null
        val now = reported?.trim()?.takeIf { it.toIntOrNull() != null } ?: return null
        return if (now == wanted) null else "the lens asks for sensor mode $wanted, the phone reports mode $now: it may be the same picture as without it"
    }

    /** Pure: nothing but noise around black. */
    fun almostBlack(s: Seen): Boolean =
        s.high > s.black * 0.9 && s.middle - s.black < (s.white - s.black) * 0.01 && s.high - s.black < (s.white - s.black) * 0.05

    /** Pure: most of the picture is at black, however bright a lamp in it is. */
    fun mostlyBlack(s: Seen): Boolean = s.high > s.black * 0.9 && s.middle - s.black < (s.white - s.black) * 0.01

    /** Pure: what is wrong with a photo RawLens would save as [lens]'s; empty = nothing. [dark]: see [darkRoom]; [searching]: the phone's exposure never settled; [still]: it never changed. */
    fun faults(lens: DeviceLensProfiles.Lens, s: Seen, dark: Boolean = false, searching: Boolean = false, still: Boolean = false): List<String> = buildList {
        val photo = lens.photo
        if (s.high == 0) { add("the photo is empty, every pixel is 0"); return@buildList }
        if (s.fill != "buffer full") add("$NOT_FULL: ${s.fill}")
        val wanted = photo?.block ?: if (lens.quad) 2 else 1
        if (s.block != 0 && !lens.quadCheck && s.block != wanted) add("colour blocks ${s.block}x${s.block}, the profile expects ${wanted}x$wanted")
        if (s.block == 1 && lens.quad && lens.entries.any { it.name == VendorSensorModePolicy.ZOOM_RATIO }) add("$NO_ZOOM: colour blocks 1x1, the same picture as without zoom")
        if (s.middle < s.black * 0.9) add("black level ${"%.0f".format(java.util.Locale.US, s.black)} is above the picture (middle code ${s.middle}): it would come out black")
        if (s.high > s.white * 1.02) add("codes up to ${s.high}, but the white level is ${"%.0f".format(java.util.Locale.US, s.white)}: bright parts would be cut off")
        else if (s.clippedAt != null && s.clippedAt > s.white * 1.02) add("bright parts end at ${s.clippedAt}, but the white level is ${"%.0f".format(java.util.Locale.US, s.white)}: they would be cut off")
        if (s.clippedAt != null && s.clippedAt < s.white * 0.5) add("bright parts end at ${s.clippedAt}, but the white level is ${"%.0f".format(java.util.Locale.US, s.white)}: the photo would come out dark")
        if (almostBlack(s) && !dark)
            add("the photo is almost black (codes ${s.low}..${s.high}, black is ${"%.0f".format(java.util.Locale.US, s.black)})")
        else if (searching && mostlyBlack(s) && !dark)
            add("the photo is far too dark: the phone's own exposure never settled in this viewfinder")
        // The most exposed colour is white in half of the picture; a camera that measures the light does not do that.
        if (still && s.middle >= s.white * 0.98) add("the photo is far too bright: the phone's own exposure never moved in this viewfinder")
        if (photo != null && s.crop > 1) add("the photo shows only the centre of the viewfinder, ${s.crop}x")
    }

    /** Pure: [e] made [factor] times brighter (or darker): time first, up to 1/30 s, then ISO. */
    fun brighter(e: ModeShot.Exposure, factor: Double, iso: IntRange): ModeShot.Exposure {
        val light = e.ns.toDouble() * e.iso * factor
        val ns = (light / iso.first).toLong().coerceIn(100_000L, 33_333_333L)
        return e.copy(ns = ns, iso = (light / ns).toInt().coerceIn(iso.first, iso.last))
    }

    /** Pure: how much brighter the next picture must be, from the [middle] code of this one; the middle belongs at a tenth of the range. */
    fun missingLight(middle: Int, black: Double, white: Double): Double =
        ((white - black) * 0.1 / maxOf(0.5, middle - black)).coerceIn(1.0 / 16, 16.0)

    /** Pure: black and white RawLens uses: the photo's own, the lens's, what the phone says for this frame, what it says for the camera. */
    fun levels(lens: DeviceLensProfiles.Lens, frame: Pair<Double, Double>?, camera: Pair<Double, Double>): Pair<Double, Double> {
        lens.photo?.levels?.let { return it.first.toDouble() to it.second.toDouble() }
        return (lens.black ?: frame?.first ?: camera.first) to (lens.white ?: frame?.second ?: camera.second)
    }

    /** Pure: the part of the buffer that is the photo, as FullSizeRaw cuts it: [photo]'s layout, then its rows. */
    fun cut(p: Pixels, lens: DeviceLensProfiles.Lens): Pixels {
        val photo = lens.photo
        val rows = maxOf(photo?.rows ?: 0, lens.rows)
        return when {
            photo?.packedHalf == true -> Pixels(p.data, p.stride / 2, p.width / 2, p.height / 2)
            photo?.cornerHalf == true -> Pixels(p.data, p.stride, p.width / 2, p.height / 2)
            rows in 1 until p.height -> Pixels(p.data, p.stride, p.width, rows)
            else -> p
        }
    }

    class Outcome(val lens: DeviceLensProfiles.Lens, val notes: List<String>, /** Null: everything that can be told here is right. */ val problem: String?,
                  val photos: Int, val asked: Int, val crashed: Boolean)

    /** Saves the whole photo and its centre: name, pixels, levels, camera, result. */
    fun interface Save { fun photo(lens: DeviceLensProfiles.Lens, whole: Pixels, info: PlainDng.Info) }

    /** The centre of [p], on a whole colour cell of every known filter. */
    fun piece(p: Pixels): Pixels {
        val w = minOf(PIECE_W, p.width); val h = minOf(PIECE_H, p.height)
        val x = (p.width - w) / 2 / 8 * 8; val y = (p.height - h) / 2 / 8 * 8
        val b = p.data.duplicate().apply { position(y * p.stride + x * 2) }.slice()
        return Pixels(b, p.stride, w, h)
    }

    /** Never throws for a camera that fails. [stopped] ends it early. */
    fun check(context: Context, lens: DeviceLensProfiles.Lens, gate: VivoCameraGate?, save: Save,
              /** Look for another way when a photo is missing. */ search: Boolean = true, stopped: () -> Boolean): Outcome {
        val notes = ArrayList<String>()
        if (lens.photo?.rootMode != null) return Outcome(lens, notes, "needs root, not tested", 0, 0, false)
        val held = lens.photo != null && gate != null
        if (held && !gate!!.acquire(lens.photo!!.live)) notes += "the phone did not give vivo's camera permission"
        val manager = context.getSystemService(CameraManager::class.java)
        var photos = 0; var asked = 0
        var problem: String? = null
        var run: Run? = null
        try {
            var now = Run(context, lens, notes, save, stopped).also { run = it }
            // As RawLens: a live photo the camera refuses goes to a photo session of its own.
            for (live in if (lens.photo?.live == true) listOf(true, false) else listOf(false)) {
                now.live = live
                problem = now.all()
                if (problem == null || !live || stopped()) break
                notes += "the photo beside the viewfinder failed ($problem); RawLens then uses a photo session of its own"
                now.close(); now = Run(context, lens, notes, save, stopped).also { run = it }
            }
        } catch (e: Exception) {
            Log.w(TAG, "lens ${lens.name}", e)
            problem = run?.lost?.get() ?: e.message ?: e.javaClass.simpleName
        } finally {
            run?.let { photos = it.photos; asked = it.asked; it.close() }
            if (search && problem != null && (photos == 0 || NOT_FULL in problem) && run?.photoMissing == true && !stopped())
                runCatching {
                    if (!retries(context, lens, notes, save, stopped, run!!) && NOT_FULL in problem) bySearch(context, lens, notes, stopped)
                }.onFailure { Log.w(TAG, "retries", it) }
            val back = waysBack(lens.photo, problem)
            if (back.isNotEmpty() && !stopped()) runCatching { returns(back, context, lens, notes, save, stopped) }.onFailure { Log.w(TAG, "returns", it) }
            if (held) gate!!.release()
        }
        val up = SensorModeProbe.awaitCameras(manager, lens.cameraId.substringBefore('/'))
        if (!up) problem = (problem?.let { "$it; " } ?: "") + "the phone's camera service stopped and had to restart"
        return Outcome(lens, notes, problem, photos, asked, !up)
    }

    const val MOTO_SIGNATURE = "motorola_signature"
    /** The only known reason on this phone, see DeviceLensProfiles.motoFullPhoto. */
    const val MOTO_RESTART = "Motorola's own camera, or another camera app, was open since the last restart: that blocks full size. Restart the phone and run this again before opening any other camera"
    fun quarterFull(problem: String?) = problem != null && NOT_FULL in problem

    /** The verdict stays as it is; this only finds out what would bring the photo. False: no way did. */
    private fun retries(context: Context, lens: DeviceLensProfiles.Lens, notes: MutableList<String>, save: Save, stopped: () -> Boolean, failed: Run): Boolean {
        val manager = context.getSystemService(CameraManager::class.java)
        val came = ArrayList<Boolean>()
        while (!stopped()) {
            val next = nextRetry(came) ?: break
            if (!SensorModeProbe.awaitCameras(manager, lens.cameraId.substringBefore('/'))) { notes += "the camera did not come back for another try"; break }
            val said = ArrayList<String>()
            var got = false
            val why = try { Run(context, lens, said, save, stopped).use { r -> r.retry(next, failed, save = true !in came).also { got = r.photos > 0 && it?.contains(NOT_FULL) != true } } }
                catch (e: Exception) { Log.w(TAG, "retry", e); e.message ?: e.javaClass.simpleName }
            if (stopped() && !got) break
            came += got
            notes += "another way ${came.size} (${next.text}): " + if (!got) why ?: "no photo" else "a photo came" + (why?.let { ", but $it" } ?: "")
            said.firstOrNull { it.startsWith("photo: ") }?.let { notes += "other way's $it" }
        }
        return true in came
    }

    /**
     * Pure: [lens]'s photo as tries of the lens search itself. On the Motorola Signature the search got the whole picture shortly after
     * [QUAD_SESSION] in all four cases (on camera 2 another try crashed the
     * camera service in between), and the same request taken here did not: is it that try, or the moment (2026-12-26)?
     */
    fun searchTries(lens: DeviceLensProfiles.Lens, afterQuad: Boolean): List<SensorModeProbe.Attempt> {
        val p = lens.photo ?: return emptyList()
        val size = MtkImgsensorElf.Size(p.width, p.height)
        fun quadKey(name: String, type: VendorKeyType) = VendorKeyEntry("org.codeaurora.qcamera3.sessionParameters.$name", type, VendorKeyScope.REQUEST, "1")
        // The same keys as RootSensorScan's OnePlus Quad Res route.
        val quad = RootSensorScan.Route(QUAD_SESSION, listOf(quadKey("EnableIdealRAW", VendorKeyType.BYTE),
            quadKey("EnableXCFAOptimization", VendorKeyType.BYTE), quadKey("RawCbSourceType", VendorKeyType.INT)), operatingMode = 32777)
        val photo = RootSensorScan.Route("photo", p.scoped(VendorKeyScope.SESSION).entries + p.scoped(VendorKeyScope.REQUEST).entries,
            operatingMode = p.sessionMode, useCase = p.useCase, beside = true)
        val routes = if (afterQuad) listOf(quad, photo) else listOf(photo)
        val c = RootSensorScan.Candidate("RawLens check", 0, "$size", "", routes, emptyList(), listOf(lens.cameraId), size, 0, sizeOffered = false)
        return routes.map { SensorModeProbe.Attempt(c, it, lens.cameraId, size, unlistedSize = true) }
    }

    /** The verdict stays as it is; the lens search's own code takes the photo, alone and then after the try that came before its successes. */
    private fun bySearch(context: Context, lens: DeviceLensProfiles.Lens, notes: MutableList<String>, stopped: () -> Boolean) {
        for (afterQuad in listOf(false, true)) {
            if (stopped()) return
            val tries = SensorModeProbe.run(context, searchTries(lens, afterQuad)) {}
            tries.forEach { notes += "taken by the lens search itself, ${it.attempt.route.text}: ${it.verdict}, ${it.note}" }
            if (tries.lastOrNull()?.verdict == SensorModeProbe.Verdict.WORKS) return
        }
    }
    private const val QUAD_SESSION = "a try with session type 32777"

    /** The verdict stays as it is; every way back is tried with a whole burst, so the quickest one that holds can be chosen. */
    private fun returns(ways: List<Return>, context: Context, lens: DeviceLensProfiles.Lens, notes: MutableList<String>, save: Save, stopped: () -> Boolean) {
        val manager = context.getSystemService(CameraManager::class.java)
        for ((n, way) in ways.withIndex()) {
            if (stopped()) return
            if (!SensorModeProbe.awaitCameras(manager, lens.cameraId.substringBefore('/'))) { notes += "the camera did not come back for another try"; return }
            var photos = 0; var times = emptyList<Long>()
            val why = try { Run(context, lens, ArrayList(), save, stopped).use { r ->
                try { r.andBack(way) } finally { photos = r.photos; times = r.backMs } } }
                catch (e: Exception) { Log.w(TAG, "return", e); e.message ?: e.javaClass.simpleName }
            notes += "way back ${n + 1} (${way.text}): $photos of $FULL_BURST photos, back in ${times.joinToString("/").ifEmpty { "-" }} ms" + (why?.let { ", then $it" } ?: ", WORKS")
        }
    }

    private class Watch : CameraCaptureSession.CaptureCallback() {
        val results = ConcurrentHashMap<Long, TotalCaptureResult>()
        val newest = AtomicReference<TotalCaptureResult>()
        val started: MutableSet<Long> = ConcurrentHashMap.newKeySet()
        val failed = AtomicInteger(); val done = AtomicInteger()
        @Volatile var each: ((TotalCaptureResult) -> Unit)? = null
        override fun onCaptureStarted(s: CameraCaptureSession, r: CaptureRequest, timestamp: Long, frame: Long) { started += timestamp }
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
            result.get(CaptureResult.SENSOR_TIMESTAMP)?.let { results[it] = result }
            // The viewfinder runs for a while: only the last results matter.
            if (results.size > 120) results.keys.minOrNull()?.let(results::remove)
            newest.set(result); done.incrementAndGet(); each?.invoke(result)
        }
        override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, f: CaptureFailure) { failed.incrementAndGet() }
    }

    /** One lens, one open camera. Everything but the callbacks runs on the caller's thread. */
    @SuppressLint("MissingPermission")
    private class Run(context: Context, val lens: DeviceLensProfiles.Lens, val notes: MutableList<String>, val save: Save, val stopped: () -> Boolean) : AutoCloseable {
        val lost = AtomicReference<String>()
        var live = false
        var photos = 0; var asked = 0
        private val photo = lens.photo
        private val thread = HandlerThread("rawlens-check").apply { start() }
        private val handler = Handler(thread.looper)
        private val readers = ArrayList<ImageReader>()
        private val physical: String?
        private val chars: CameraCharacteristics
        private val device: CameraDevice
        private var session: CameraCaptureSession? = null
        private var raw: ImageReader? = null
        private var photoReader: ImageReader? = null
        private var photoPreview: ImageReader? = null
        private var samsung: SamsungShot.Streams? = null
        private var jpegBeside: JpegBeside? = null
        private var seenView: SensorModeProbe.View? = null
        private var exposure = ModeShot.Exposure(0, 0)
        private var focus: Float? = null
        private var sessionFocus: Float? = null
        private var focusLocked = false
        private var saved = false
        private var company = false
        /** The phone's own exposure never said it was ready. */
        private var searching = false
        /** The phone's own exposure kept one value all the time. */
        private var still = false
        private var ways = emptySet<Way>()
        private var wayBack: Return? = null
        /** How long each change from the photo session to the viewfinder took. */
        val backMs = ArrayList<Long>()
        /** The running session is the photo's own. */
        private var photoOpen = false
        /** The photo's own session ran and nothing came out of it. */
        var photoMissing = false; private set
        /** Exposure measured from the RAW, on a phone whose own exposure does not run here. */
        private var measured: ModeShot.Exposure? = null

        init {
            val manager = context.getSystemService(CameraManager::class.java)
            val direct = '/' !in lens.cameraId || runCatching { manager.getCameraCharacteristics(lens.cameraId) }.isSuccess
            val open = if (direct) lens.cameraId else lens.cameraId.substringBefore('/')
            physical = if (direct) null else lens.cameraId.substringAfter('/')
            chars = manager.getCameraCharacteristics(physical ?: open)
            val got = AtomicReference<CameraDevice>(); val opened = CountDownLatch(1)
            try {
                manager.openCamera(open, object : CameraDevice.StateCallback() {
                    override fun onOpened(d: CameraDevice) { got.set(d); opened.countDown() }
                    override fun onDisconnected(d: CameraDevice) { lost.compareAndSet(null, "the camera was disconnected"); d.close(); opened.countDown() }
                    override fun onError(d: CameraDevice, code: Int) { lost.compareAndSet(null, "camera error $code"); d.close(); opened.countDown() }
                }, handler)
                check(opened.await(6, TimeUnit.SECONDS) && lost.get() == null) { lost.get() ?: "the camera did not open" }
                device = got.get()!!
            } catch (e: Exception) { thread.quitSafely(); throw e }
        }

        /** The lens's own keys, with those a full-size photo adds ([RawCameraController]'s fullSizeVendorKeys). */
        private val keys: VendorKeyProfile get() {
            val own = VendorKeyProfile(lens.sessionKeys.map { (n, v) -> VendorKeyEntry(n, VendorKeyType.INT, VendorKeyScope.SESSION, "$v") } +
                lens.requestKeys.map { (n, v) -> VendorKeyEntry(n, VendorKeyType.INT, VendorKeyScope.REQUEST, "$v") } + lens.entries,
                operatingMode = lens.operatingMode, rawPreviewFps = lens.rawPreviewFps)
            if (photo == null) return own
            return own.copy(entries = own.entries.filterNot { it.name == DeviceLensProfiles.FORCE_MODE })
                .mergedWith(if (live && photo.liveKeys) photo.liveProfile() else photo.profile())
        }

        private fun reader(width: Int, height: Int, format: Int, buffers: Int, usage: Long, drained: Boolean = false): ImageReader =
            ImageReader.newInstance(width, height, format, buffers, usage).also { r ->
                readers += r
                if (drained) r.setOnImageAvailableListener({ while (true) (runCatching { it.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
            }

        private fun drained(s: LensStream, buffers: Int = 4) = reader(s.width, s.height, s.format, buffers, when {
            s.format != ImageFormat.PRIVATE -> HardwareBuffer.USAGE_CPU_READ_OFTEN
            s.videoEncode -> HardwareBuffer.USAGE_VIDEO_ENCODE
            else -> HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE }, drained = true)

        /** The frame rate that belongs to the lens's sensor mode. */
        private fun ownRate(): Range<Int>? = if (lens.rawPreviewFps <= 0) null else chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.filter { it.upper == lens.rawPreviewFps }?.maxByOrNull { it.lower }

        private fun photoReader(p: LensPhoto) = reader(p.width, p.height, p.format, p.buffers, when {
            p.jpegBeside -> 0L
            p.vendorUsage -> RawSizePreferenceStore.VENDOR_READER_USAGE or (if (p.cpuUsage) HardwareBuffer.USAGE_CPU_READ_OFTEN else 0L)
            p.cpuReadable -> HardwareBuffer.USAGE_CPU_READ_OFTEN
            else -> HardwareBuffer.USAGE_GPU_DATA_BUFFER })

        private fun bound(s: Surface, useCase: Long) = OutputConfiguration(s).apply {
            this@Run.physical?.let(::setPhysicalCameraId)
            if (useCase != 0L && Build.VERSION.SDK_INT >= 33) runCatching { setStreamUseCase(useCase) }.onFailure { note("stream use case $useCase refused") }
        }

        private fun note(text: String) { if (text !in notes) notes += text }
        private fun log(text: String) { Log.i(TAG, "${lens.name}: $text") }

        /** Closes the running session first, as RawLens does. Null: refused. */
        private fun open(outputs: List<OutputConfiguration>, mode: Int, parameters: CaptureRequest?): CameraCaptureSession? {
            session?.let { old ->
                if (photoOpen && (wayBack?.flush ?: (photo?.plainPreview == true))) runCatching { old.abortCaptures() }.onFailure { log("abort: $it") } else runCatching { old.stopRepeating() }
                runCatching { old.close() }
            }
            session = null; photoOpen = false
            val got = AtomicReference<CameraCaptureSession>(); val ready = CountDownLatch(1)
            val config = SessionConfiguration(mode, outputs, { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) { got.set(s); ready.countDown() }
                override fun onConfigureFailed(s: CameraCaptureSession) { ready.countDown() }
            })
            parameters?.let(config::setSessionParameters)
            try { device.createCaptureSession(config) } catch (e: Exception) { log("session refused: $e"); return null }
            ready.await(8, TimeUnit.SECONDS)
            return got.get().also { session = it }
        }

        private fun waitFor(ms: Long, done: () -> Boolean): Boolean {
            val end = SystemClock.elapsedRealtime() + ms
            while (SystemClock.elapsedRealtime() < end) {
                lost.get()?.let { throw IllegalStateException(it) }
                if (done()) return true
                Thread.sleep(4)
            }
            return false
        }

        private fun mapSizes(format: Int): List<android.util.Size> = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP).let { map ->
            if (format in CameraApiScan.RAW_FORMATS) SensorModeProbe.listedSizes(map, format) else map?.getOutputSizes(format).orEmpty().toList() }

        /** RAW-only viewfinder as RawLens runs it; beside a small preview when the phone gives nothing alone. Returns what went wrong. */
        fun viewfinder(first: Boolean, onOpen: () -> Unit = {}): String? {
            var why = runViewfinder(first, onOpen)
            if ((why == NO_FRAME || why == REFUSED) && !live && !company && lens.companion == null) {
                company = true
                why = runViewfinder(first)
                if (why == null) note("the viewfinder needs a preview stream beside it")
            }
            return why
        }

        private fun runViewfinder(first: Boolean, onOpen: () -> Unit = {}): String? {
            val keys = keys
            val format = if (lens.rawFormat == "RAW10") ImageFormat.RAW10 else ImageFormat.RAW_SENSOR
            val (w, h) = lens.rawSize?.split('x')?.map(String::toInt)
                ?: mapSizes(format).maxByOrNull { it.width.toLong() * it.height }?.let { listOf(it.width, it.height) } ?: return "the phone lists no RAW size"
            val outputs = ArrayList<OutputConfiguration>(); val targets = ArrayList<Surface>(); var startOnly: Surface? = null
            val frames: ImageReader?
            if (live) {
                val p = photo!!
                val size = (chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)?.getOutputSizes(SurfaceTexture::class.java).orEmpty())
                    .filter { it.width <= 1920 && it.width * 3 == it.height * 4 }.maxByOrNull { it.width } ?: android.util.Size(1440, 1080)
                val preview = reader(size.width, size.height, ImageFormat.PRIVATE, 4, HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE, drained = true)
                outputs += bound(preview.surface, p.preview?.useCase ?: 0L); targets += preview.surface
                photoReader = photoReader ?: reader(p.width, p.height, p.format, p.buffers, HardwareBuffer.USAGE_GPU_DATA_BUFFER)
                outputs += bound(photoReader!!.surface, p.useCase)
                frames = null
            } else {
                val hidden = lens.unlistedSize || mapSizes(format).none { it.width == w && it.height == h }
                val r = raw ?: reader(w, h, format, 8, if (hidden) RawSizePreferenceStore.VENDOR_READER_USAGE else HardwareBuffer.USAGE_CPU_READ_OFTEN).also { raw = it }
                outputs += bound(r.surface, 0L); targets += r.surface
                frames = r
                val spec = lens.companion
                val small = when {
                    spec != null -> drained(spec).surface.also { outputs += bound(it, spec.useCase) }
                    photo != null && !photo.separateSession && photo.vivoStill -> companion(w, h).also { companionSurface = it; outputs += OutputConfiguration(it) }
                    company -> reader(640, 480, ImageFormat.YUV_420_888, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN, drained = true).surface.also { outputs += bound(it, 0L) }
                    else -> null
                }
                small?.let { if (company || spec?.running == true) targets += it else startOnly = it }
                if (photo != null) {
                    val p = photoReader ?: photoReader(photo).also { photoReader = it }
                    if (!photo.separateSession) outputs += if (photo.useCase != 0L) bound(p.surface, photo.useCase) else OutputConfiguration(p.surface)
                }
            }
            val (parameters, report) = VendorKeyApply.buildSessionParameters(device, keys, chars, ::log)
            if (report.skipped.isNotEmpty()) note("viewfinder: the phone does not know ${report.skipped.distinct().joinToString()}")
            val must = photo?.sessionKeyNames.orEmpty()
            if (must.any { it !in report.applied }) return "the phone does not take the photo's session keys (${must.filter { it !in report.applied }.joinToString()})"
            val wanted = XiaomiUltraRaw50.withoutUltraMode(lens.operatingMode)
            val opened = VendorSessionAttempt.sequence(wanted, parameters != null).filter { it.parameters || must.isEmpty() }.firstOrNull { a ->
                open(outputs, a.operatingMode, parameters.takeIf { a.parameters }) != null }
                ?: return REFUSED
            onOpen()
            if (opened.operatingMode != wanted) note("viewfinder: session type $wanted refused, runs as an ordinary session")
            if (parameters != null && !opened.parameters) note("viewfinder: the session keys were refused")
            val watch = Watch(); viewfinder = watch
            // RawCameraController.noteHalAeVerdict's rule: an exposure that moves or reports a result is alive.
            val pairs = ConcurrentHashMap.newKeySet<Pair<Long, Int>>(); val states = ConcurrentHashMap.newKeySet<Int>()
            val afStates = ConcurrentHashMap.newKeySet<Int>(); val distances = ConcurrentHashMap.newKeySet<Float>()
            watch.each = { r ->
                if (of(r, CaptureResult.CONTROL_AE_MODE) != CaptureResult.CONTROL_AE_MODE_OFF) {
                    of(r, CaptureResult.SENSOR_EXPOSURE_TIME)?.let { t -> of(r, CaptureResult.SENSOR_SENSITIVITY)?.let { pairs += t to it } }
                    of(r, CaptureResult.CONTROL_AE_STATE)?.let { states += it }
                }
                of(r, CaptureResult.CONTROL_AF_STATE)?.let { afStates += it }
                of(r, CaptureResult.LENS_FOCUS_DISTANCE)?.takeIf { it.isFinite() }?.let { distances += it }
            }
            fun repeat(started: Boolean, fixed: ModeShot.Exposure? = null) {
                val use = VendorSensorModePolicy.startupProfile(keys, started)
                session!!.setRepeatingRequest(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                    targets.forEach(::addTarget)
                    if (!started) startOnly?.let(::addTarget)
                    set(CaptureRequest.CONTROL_AF_MODE, continuousAf())
                    ownRate()?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                    fixed?.let {
                        set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                        set(CaptureRequest.SENSOR_EXPOSURE_TIME, it.ns); set(CaptureRequest.SENSOR_SENSITIVITY, it.iso)
                        set(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L)
                    }
                    VendorKeyApply.applyRequestKeys(this, use, chars, physical, ::log)
                }.build(), watch, handler)
            }
            repeat(false)
            if (frames == null) {
                if (!waitFor(FIRST_FRAME_MS) { watch.newest.get() != null }) return NO_FRAME
                if (first) waitFor(VIEWFINDER_MS) { false }
            } else {
                frames.newest(FIRST_FRAME_MS)?.close() ?: return NO_FRAME
                repeat(true)
                val stamps = ArrayList<Long>()
                val end = SystemClock.elapsedRealtime() + if (first) VIEWFINDER_MS else 500L
                while (SystemClock.elapsedRealtime() < end && !stopped()) frames.newest(200)?.use { stamps += it.timestamp }
                if (first) {
                    val fps = SensorModeProbe.measuredFps(stamps)
                    val frame = frames.newest(FIRST_FRAME_MS) ?: return "the viewfinder stopped after ${stamps.size} frames"
                    frame.use {
                        val fill = SensorModeProbe.filled(it)
                        seenView = SensorModeProbe.view(it)?.first
                        note("viewfinder: ${it.width}x${it.height}, %.0f fps, ${modeOf(watch.newest.get())}, $fill".format(java.util.Locale.US, fps))
                    }
                }
            }
            // People wait for the focus before they press; the photo of a camera that is still searching says nothing about the lens.
            if (first && frames != null && continuousAf() != CaptureRequest.CONTROL_AF_MODE_OFF && !focusDead(afStates, distances)) {
                fun focused() = watch.newest.get()?.let { of(it, CaptureResult.CONTROL_AF_STATE) } in AF_READY
                val end = SystemClock.elapsedRealtime() + FOCUS_MS
                while (!focused() && SystemClock.elapsedRealtime() < end && !stopped()) frames.newest(100)?.close()
                if (!focused()) note("autofocus found nothing sharp within ${(VIEWFINDER_MS + FOCUS_MS) / 1000} s")
            }
            val r = watch.newest.get() ?: return "the viewfinder reports nothing"
            exposure = ModeShot.Exposure(of(r, CaptureResult.SENSOR_EXPOSURE_TIME) ?: return "no exposure time reported", of(r, CaptureResult.SENSOR_SENSITIVITY) ?: 100)
            val alive = pairs.size > 1 || states.any { it in AE_RESULTS }
            if (first) { searching = states.isNotEmpty() && states.none { it in AE_RESULTS }; still = pairs.size == 1 }
            if (first && frames != null) {
                note("exposure: ${exposure.ns / 1000} us, ISO ${exposure.iso}, " + (if (pairs.size > 1) "it moved" else "it never moved") +
                    ", states ${states.sorted().joinToString("/").ifEmpty { "not said" }}")
                if ((chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f) > 0f && focusDead(afStates, distances))
                    note("autofocus did nothing in this viewfinder, the photo may be out of focus")
                // RawLens notices this one by the picture, see [StuckExposure].
                val lowest = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower ?: 100
                val short = exposure.ns.toDouble() * exposure.iso / lowest <= 10_000_000.0
                val stuck = alive && searching && short && middleOf(frames)?.let { missingLight(it, blackLevel(), whiteLevel()) >= 8.0 } == true
                if ((!alive || stuck) && manualSensor()) {
                    note((if (stuck) "the phone's own exposure got stuck far too dark" else "the phone's own exposure does not run") + " beside this RAW. RawLens then measures the light from the RAW, so this check does too")
                    var e = exposure
                    for (n in 1..5) {
                        repeat(true, e)
                        val end = SystemClock.elapsedRealtime() + 500L
                        while (SystemClock.elapsedRealtime() < end && !stopped()) frames.newest(100)?.close()
                        val middle = middleOf(frames) ?: break
                        val factor = missingLight(middle, blackLevel(), whiteLevel())
                        if (factor in 0.7..1.4 || stopped()) break
                        val iso = chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
                        val next = brighter(e, factor, (iso?.lower ?: 100)..(iso?.upper ?: 3200))
                        if (next == e) break
                        e = next
                    }
                    measured = e; searching = false; still = false
                    note("measured from the RAW: ${e.ns / 1000} us, ISO ${e.iso}")
                }
            }
            measured?.let { exposure = it }
            focus = of(r, CaptureResult.LENS_FOCUS_DISTANCE)?.takeIf { it.isFinite() && manualSensor() }
            return null
        }
        private fun middleOf(frames: ImageReader): Int? = frames.newest(FIRST_FRAME_MS)?.use { img ->
            val p = pixels(img); ModeShot.stats(p.data, p.stride, p.width, p.height).cell.maxOf { it.middle } }
        private fun blackLevel(): Double = lens.black ?: chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { b -> IntArray(4).also { b.copyTo(it, 0) }.average() } ?: 64.0
        private fun whiteLevel(): Double = lens.white ?: chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble() ?: 1023.0
        private var companionSurface: Surface? = null
        private var viewfinder: Watch? = null

        private fun manualSensor() = CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in
            (chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0))

        /** On a physical route its own values, as RawLens reads them. */
        private fun <T> of(r: TotalCaptureResult, key: CaptureResult.Key<T>): T? =
            physical?.let { id -> @Suppress("DEPRECATION") r.physicalCameraResults[id]?.get(key) } ?: r.get(key)

        private fun modeOf(r: TotalCaptureResult?): String = modeNumber(r)?.let { "sensor mode $it" } ?: "sensor mode not said"
        private fun modeNumber(r: TotalCaptureResult?): String? = r?.let { result ->
            SensorModeProbe.keysOf(result, chars).firstOrNull { it.name == MODE }?.let { SensorModeProbe.valueText(result, it) } }

        /** What the camera says about light and heat; Motorola may choose the sensor mode by it. */
        private fun light(r: TotalCaptureResult?): String = r?.let { result -> SensorModeProbe.keysOf(result, chars).filter { it.name.startsWith(MOTO_INFO) && it.name.removePrefix(MOTO_INFO) in MOTO_VALUES }
            .mapNotNull { k -> val v = runCatching { result.get(k) }.getOrNull() ?: return@mapNotNull null
                "${k.name.removePrefix(MOTO_INFO)} ${(v as? FloatArray)?.joinToString() ?: SensorModeProbe.valueText(result, k) ?: v}" } }?.takeIf { it.isNotEmpty() }?.joinToString(prefix = ", ").orEmpty()

        private fun continuousAf(): Int = (chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)).let { modes ->
            listOf(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE, CaptureRequest.CONTROL_AF_MODE_AUTO).firstOrNull { it in modes } ?: CaptureRequest.CONTROL_AF_MODE_OFF }

        private fun companion(rawW: Int, rawH: Int): Surface {
            val sizes = mapSizes(ImageFormat.YUV_420_888).filter { it.width >= 320 && it.height >= 240 }
            val area = compareBy<android.util.Size> { it.width.toLong() * it.height }
            val s = sizes.filter { kotlin.math.abs(it.width.toLong() * rawH - it.height.toLong() * rawW) <= it.width.toLong() * rawH / 100 }.minWithOrNull(area)
                ?: sizes.minWithOrNull(area) ?: android.util.Size(640, 480)
            return reader(s.width, s.height, ImageFormat.YUV_420_888, 4, HardwareBuffer.USAGE_CPU_READ_OFTEN, drained = true).surface
        }

        /** The next image within [ms]. */
        private fun ImageReader.newest(ms: Long, until: () -> Boolean = { false }): Image? {
            var got: Image? = null
            waitFor(ms) { got = acquireNextImage(); got != null || until() }
            return got
        }

        /** Null when everything arrived and looks right. */
        fun all(): String? {
            viewfinder(true)?.let { return it }
            if (stopped()) return "stopped"
            if (photo == null) return plain()
            if (photo.burstInSession) return full(FULL_BURST) ?: (if (stopped() || !photo.separateSession || live) null else viewfinder(false)?.let { "after the photos $NOT_BACK: $it" })
            // One photo per session, the viewfinder back in between.
            var why = full(1)
            var n = 1
            while (why == null && n < FULL_BURST && !stopped()) {
                if (photo.separateSession && !live) viewfinder(false)?.let { return "after photo $n $NOT_BACK: $it" }
                else runCatching { session?.let { viewfinder(false) } }.getOrNull()?.let { return "after photo $n $NOT_BACK: $it" }
                why = full(1)?.let { "photo ${n + 1} of the burst: $it" }
                n++
            }
            return why
        }

        /** One photo in the way of [r]; exposure from [failed] when no viewfinder measures it. */
        fun retry(r: Retry, failed: Run, save: Boolean): String? {
            ways = r.ways; saved = !save
            if (!r.alone) viewfinder(true)?.let { return it }
            else { exposure = failed.exposure; focus = failed.focus }
            photoReader = photoReader ?: photoReader(photo!!)
            return if (stopped()) "stopped" else full(1)
        }

        /** A burst of single photos, the viewfinder back after each one. */
        fun andBack(way: Return): String? {
            wayBack = way; saved = true
            viewfinder(true)?.let { return it }
            val each = if (way == Return.ONE) FULL_BURST else 1
            for (n in each..FULL_BURST step each) {
                if (stopped()) return "stopped"
                full(each)?.let { return if (each > 1) it else "photo $n: $it" }
                val start = SystemClock.elapsedRealtime()
                viewfinder(false, onOpen = { backMs += SystemClock.elapsedRealtime() - start })?.let { return "after photo $n $NOT_BACK: $it" }
            }
            return null
        }

        /** An ordinary lens: one still, then a burst, while the viewfinder runs. */
        private fun plain(): String? {
            val r = raw ?: return "no viewfinder"
            for (count in listOf(1, BURST)) {
                if (stopped()) return "stopped"
                val watch = Watch(); asked += count
                val stills = List(count) { device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                    addTarget(r.surface)
                    set(CaptureRequest.CONTROL_AF_MODE, continuousAf())
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure.ns); set(CaptureRequest.SENSOR_SENSITIVITY, exposure.iso)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, exposure.ns)
                    // RawLens names the lens's own rate on every request: a 60 fps mode asked for a photo at the ordinary
                    // rate took the OnePlus 13's camera service down.
                    ownRate()?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                    VendorKeyApply.applyRequestKeys(this, keys, chars, physical, ::log)
                }.build() }
                if (count == 1) session!!.capture(stills[0], watch, handler) else session!!.captureBurst(stills, watch, handler)
                var looked = 0
                // A picture can come before the phone says that its photo began: it counts once that is known.
                val passed = HashSet<Long>()
                fun got() = looked + passed.count { it in watch.started }
                val end = SystemClock.elapsedRealtime() + PHOTO_MS
                while (got() + watch.failed.get() < count && SystemClock.elapsedRealtime() < end) {
                    val img = r.newest(1000) ?: continue
                    img.use { if (it.timestamp in watch.started) { looked++; judge(it, watch)?.let { bad -> return bad } } else passed += it.timestamp }
                }
                if (got() < count) {
                    note("missing photo: ${watch.started.size} of $count began, data came for ${watch.done.get()}, ${watch.failed.get()} failed, ${passed.size} viewfinder frames in between")
                    return if (count == 1) "the photo did not arrive" else "the burst lost ${count - got()} of $count photos"
                }
            }
            return null
        }

        /** [frames] full-size photos in one go, the way of [LensPhoto]. */
        private fun full(frames: Int): String? {
            val p = photo!!
            asked += frames
            sessionFocus = null; focusLocked = false; photoMissing = false
            if (live) lockFocus()
            else if (p.separateSession) photoSession(p)?.let { return it }
            else if (p.vivoStill && companionSurface != null) decision(p)
            val s = session ?: return "no session"
            if (!p.separateSession) s.stopRepeating()
            val reader = photoReader!!
            while (true) (reader.acquireNextImage() ?: break).close()
            photoMissing = p.separateSession && !live && p.preview != null
            val lead = Watch(); val watch = Watch()
            repeat(p.dropFrames) { s.capture(still(p), lead, handler) }
            var drop = p.dropFrames
            for (n in 1..frames) {
                // Viewfinder frames nobody took would leave no free buffer for a still that also goes there.
                raw?.let { while (true) (it.acquireNextImage() ?: break).close() }
                s.capture(still(p), watch, handler)
                while (true) {
                    val img = reader.newest((if (ways.isEmpty()) PHOTO_MS else RETRY_MS) + exposure.ns / 1_000_000) { watch.failed.get() > 0 } ?: return when {
                        watch.failed.get() > 0 -> "the camera failed photo $n"
                        else -> "photo $n did not arrive" + if (watch.done.get() >= n) ", only its data" else ""
                    }
                    val leading = img.use {
                        if (drop - lead.failed.get() > 0) { drop--; true } else { judge(it, watch)?.let { bad -> return bad }; false }
                    }
                    if (!leading) break
                }
                if (stopped()) return "stopped"
            }
            if (frames > 1) note("focus of the $frames photos: ${photoFocus.takeLast(frames).joinToString()}")
            return null
        }
        private val photoFocus = ArrayList<String>()

        /** Up to 1.5 s for a locked focus, then the photo goes out anyway. */
        private fun lockFocus() {
            val vf = viewfinder ?: return
            val mode = continuousAf().takeIf { it != CaptureRequest.CONTROL_AF_MODE_OFF } ?: return
            val target = readers.lastOrNull { it.imageFormat == ImageFormat.PRIVATE }?.surface ?: return
            fun ask(trigger: Int) = session!!.capture(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(target)
                set(CaptureRequest.CONTROL_AF_MODE, mode); set(CaptureRequest.CONTROL_AF_TRIGGER, trigger)
                VendorKeyApply.applyRequestKeys(this, keys, chars, physical, ::log)
            }.build(), vf, handler)
            ask(CaptureRequest.CONTROL_AF_TRIGGER_START)
            focusLocked = waitFor(1500) { vf.newest.get()?.get(CaptureResult.CONTROL_AF_STATE).let {
                it == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED || it == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED } }
            if (!focusLocked) note("the focus did not lock before the photo")
        }

        /** vivo: companion-only frames at the lowest ISO make the camera choose full size. */
        private fun decision(p: LensPhoto) {
            val watch = Watch()
            session!!.setRepeatingRequest(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(companionSurface!!)
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure.ns)
                set(CaptureRequest.SENSOR_SENSITIVITY, chars.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)?.lower ?: 100)
                set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposure.ns, 33_333_333L))
                chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.filter { it.upper <= 30 }?.maxByOrNull { it.upper - it.lower }
                    ?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                set(CaptureRequest.CONTROL_AF_MODE, continuousAf())
                photoKeys(this, p.scoped(VendorKeyScope.REQUEST))
            }.build(), watch, handler)
            waitFor(2000) { watch.done.get() + watch.failed.get() > 0 }
        }

        private fun photoKeys(b: CaptureRequest.Builder, profile: VendorKeyProfile) {
            val report = VendorKeyApply.applyRequestKeys(b, profile, chars, physical.takeIf { photo?.logicalKeys != true }, ::log)
            if (report.skipped.isNotEmpty()) note("photo: the phone does not know ${report.skipped.distinct().joinToString()}")
        }

        /** Opens the photo's own session and waits until RawLens would take the photo. */
        private fun photoSession(p: LensPhoto): String? {
            if (p.samsungShot) return samsungSession(p)
            val held = if (p.holdFocus && Way.NO_FOCUS !in ways) focus else null
            sessionFocus = held
            val outputs = mutableListOf(bound(photoReader!!.surface, p.useCase).also {
                if (p.maxResolution && Build.VERSION.SDK_INT >= 31) it.addSensorPixelModeUsed(CaptureRequest.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
            })
            val spec = p.preview ?: p.idleStream
            val beside = spec?.let { photoPreview ?: drained(it, if (Way.THREE in ways) 3 else 4).also { r -> photoPreview = r } }
            beside?.let { outputs.add(if (p.jpegBeside) 0 else outputs.size, bound(it.surface, spec.useCase)) }
            if (p.jpegBeside) {
                val r = raw ?: return "no viewfinder"
                outputs += (jpegBeside ?: JpegBeside(p, r.width, r.height, handler).also { jpegBeside = it }).surfaces.map { bound(it, 0L) }
            }
            val (parameters, report) = VendorKeyApply.buildSessionParameters(device, keys.mergedWith(p.scoped(VendorKeyScope.SESSION))
                .let { if (p.slowFps == 0) it else it.copy(rawPreviewFps = p.slowFps) }, chars, ::log,
                if (p.previewRequests) CameraDevice.TEMPLATE_PREVIEW else CameraDevice.TEMPLATE_STILL_CAPTURE)
            if (report.skipped.isNotEmpty()) note("photo session: the phone does not know ${report.skipped.distinct().joinToString()}")
            val wanted = p.sessionMode.takeIf { it >= VendorSessionAttempt.VENDOR_START } ?: 0
            if (open(outputs, wanted, parameters) == null) {
                if (wanted == 0 || open(outputs, 0, parameters) == null) return "the photo session was refused"
                note("photo: session type $wanted refused, taken in an ordinary session")
            }
            photoOpen = true
            if (p.preview == null || wayBack == Return.SILENT) { if (p.settleMs > 0) waitFor(p.settleMs) { false }; return null }
            val watch = Watch(); val resting = AtomicInteger(); val ready = CountDownLatch(1)
            watch.each = { r ->
                val state = r.get(CaptureResult.CONTROL_AF_STATE)
                if (Way.QUICK in ways && r.get(CaptureResult.CONTROL_AE_STATE).let { it == CaptureResult.CONTROL_AE_STATE_CONVERGED ||
                        it == CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED }) ready.countDown()
                if (Way.QUICK in ways) Unit
                else if (p.jpegBeside) {
                    if (JpegBeside.ready(r, chars)) { if (resting.incrementAndGet() >= JpegBeside.READY_FRAMES) ready.countDown() } else resting.set(0)
                } else if (held != null) {
                    if (r.get(CaptureResult.LENS_STATE) == CaptureResult.LENS_STATE_STATIONARY) { if (resting.incrementAndGet() >= RESTING_FRAMES) ready.countDown() }
                    else resting.set(0)
                } else {
                    if (Way.NO_FOCUS !in ways) r.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { sessionFocus = it }
                    if (state == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || state == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED) ready.countDown()
                }
            }
            session!!.setRepeatingRequest(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(beside!!.surface)
                if (held != null) { set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF); set(CaptureRequest.LENS_FOCUS_DISTANCE, held) }
                else if (Way.SPARE !in ways) { set(CaptureRequest.CONTROL_AF_MODE, continuousAf()); set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_IDLE) }
                slowRange(p)?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                if (Way.BARE !in ways) photoKeys(this, p.previewProfile())
                if (p.jpegBeside) { JpegBeside.lowIsoPreview(this, chars); JpegBeside.keepFocusing(this) }
            }.build(), watch, handler)
            val start = SystemClock.elapsedRealtime()
            waitFor(p.settleMs) { ready.count == 0L }
            if (p.jpegBeside) note("photo session: " + (if (ready.count == 0L) "in focus after ${SystemClock.elapsedRealtime() - start} ms" else "NOT in focus after ${p.settleMs} ms") +
                (watch.newest.get()?.let { r -> ", focus ${r.get(CaptureResult.LENS_FOCUS_DISTANCE)}, state ${r.get(CaptureResult.CONTROL_AF_STATE)}, ISO ${r.get(CaptureResult.SENSOR_SENSITIVITY)}" } ?: ", no preview frame"))
            return null
        }

        /** [RawCameraController]'s openSamsungShot. */
        private fun samsungSession(p: LensPhoto): String? {
            if (!SamsungOutput.available) return "this phone does not let an app mark its outputs"
            // The last session is closed by now and the viewfinder ran in between.
            samsung?.close()
            val streams = SamsungShot.Streams(p, photoReader!!.surface, handler).also { samsung = it }
            val (parameters, report) = VendorKeyApply.buildSessionParameters(device, p.scoped(VendorKeyScope.SESSION), chars, ::log)
            if (parameters == null || report.skipped.isNotEmpty()) return "the phone does not take the photo's session keys"
            val s = open(streams.outputs, 0, parameters) ?: return "the photo session was refused"
            photoOpen = true
            s.setRepeatingRequest(device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                streams.preview.forEach(::addTarget)
                photoKeys(this, p.scoped(VendorKeyScope.REQUEST))
            }.build(), null, handler)
            waitFor(SamsungShot.WARM_MS) { false }
            s.stopRepeating()
            waitFor(SamsungShot.REST_MS) { false }
            return null
        }

        /** [RawCameraController]'s slowPhotoRange. */
        private fun slowRange(p: LensPhoto): Range<Int>? {
            val fps = if (p.separateSession) p.slowFps else lens.rawPreviewFps
            if (fps !in 1..15) return null
            val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
            return keys.copy(rawPreviewFps = fps).rawPreviewRange(ranges.map { it.lower..it.upper })?.let { Range(it.first, it.last) }
        }

        /** [RawCameraController]'s fullSizeStill. */
        private fun still(p: LensPhoto): CaptureRequest {
            if (p.samsungShot) return device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                samsung!!.still.forEach(::addTarget)
                photoKeys(this, p.scoped(VendorKeyScope.REQUEST).mergedWith(SamsungShot.still))
            }.build()
            val asPreview = p.previewRequests && p.separateSession
            return device.createCaptureRequest(if (asPreview) CameraDevice.TEMPLATE_PREVIEW else CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(photoReader!!.surface)
                if (!p.separateSession && p.vivoStill) raw?.let { addTarget(it.surface) }
                if (p.preview?.videoEncode == true) photoPreview?.let { addTarget(it.surface) }
                if (p.jpegBeside) jpegBeside!!.surfaces.forEach(::addTarget)
                if (p.maxResolution && Build.VERSION.SDK_INT >= 31) set(CaptureRequest.SENSOR_PIXEL_MODE, CaptureRequest.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
                val spare = Way.SPARE in ways
                val shortest = if (p.separateSession && p.width.toLong() * p.height > 100_000_000L) 142_857_143L else maxOf(33_333_333L, p.minFrameNs)
                if (!spare) set(CaptureRequest.CONTROL_CAPTURE_INTENT, if (asPreview) CaptureRequest.CONTROL_CAPTURE_INTENT_PREVIEW else CaptureRequest.CONTROL_CAPTURE_INTENT_STILL_CAPTURE)
                val own = Way.AUTO in ways && p.slowFps == 0
                if (!own) {
                    set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure.ns); set(CaptureRequest.SENSOR_SENSITIVITY, exposure.iso)
                }
                if (!spare) set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposure.ns, shortest))
                val distance = (sessionFocus ?: focus).takeIf { Way.NO_FOCUS !in ways }
                when {
                    spare -> Unit
                    live -> {
                        chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.firstOrNull { it == Range(30, 30) }
                            ?.let { set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                        val modes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)
                        val mode = if (p.holdFocus && focusLocked || CaptureRequest.CONTROL_AF_MODE_AUTO !in modes) continuousAf() else CaptureRequest.CONTROL_AF_MODE_AUTO
                        set(CaptureRequest.CONTROL_AF_MODE, mode)
                        set(CaptureRequest.CONTROL_AF_TRIGGER, if (focusLocked) CaptureRequest.CONTROL_AF_TRIGGER_IDLE else CaptureRequest.CONTROL_AF_TRIGGER_CANCEL)
                    }
                    p.jpegBeside -> JpegBeside.keepFocusing(this)
                    p.separateSession && sessionFocus != null || p.separateSession && continuousAf() == CaptureRequest.CONTROL_AF_MODE_OFF -> {
                        set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                        distance?.let { set(CaptureRequest.LENS_FOCUS_DISTANCE, it) }
                    }
                    p.separateSession -> { set(CaptureRequest.CONTROL_AF_MODE, continuousAf()); set(CaptureRequest.CONTROL_AF_TRIGGER, CaptureRequest.CONTROL_AF_TRIGGER_START) }
                    else -> set(CaptureRequest.CONTROL_AF_MODE, continuousAf())
                }
                slowRange(p)?.let {
                    set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
                    set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exposure.ns, shortest, 1_000_000_000L / it.upper))
                }
                // The lens search names an exposure only in a slow session: the one it starts from when its preview says nothing.
                if (Way.AUTO in ways && p.slowFps > 0) { set(CaptureRequest.SENSOR_EXPOSURE_TIME, 33_333_333L); set(CaptureRequest.SENSOR_SENSITIVITY, 400) }
                val all = keys.mergedWith(p.scoped(VendorKeyScope.REQUEST))
                photoKeys(this, if (!p.vivoIds && (p.separateSession || !p.vivoStill)) all else all.mergedWith(VivoCameraGate.stillKeys(System.currentTimeMillis())))
            }.build()
        }

        private fun pixels(img: Image): Pixels {
            if (img.format == ImageFormat.RAW10) {
                val plane = img.planes[0]; val from = plane.buffer
                val row = ByteArray(img.width / 4 * 5); val out = ByteBuffer.allocateDirect(img.width * img.height * 2).order(ByteOrder.LITTLE_ENDIAN)
                val line = ShortArray(img.width)
                for (y in 0 until img.height) {
                    from.position(y * plane.rowStride); from.get(row, 0, row.size)
                    for (x in 0 until img.width / 4 * 4) { val o = x / 4 * 5
                        line[x] = ((row[o + x % 4].toInt() and 0xff shl 2) or (row[o + 4].toInt() and 0xff shr (x % 4 * 2) and 3)).toShort() }
                    out.position(y * img.width * 2); out.asShortBuffer().put(line)
                }
                out.clear()
                return Pixels(out, img.width * 2, img.width, img.height)
            }
            // Readers without a CPU flag: some phones still map them, all others need the lock RawLens takes.
            img.hardwareBuffer?.use { b ->
                val out = ByteBuffer.allocateDirect(b.width * b.height * 2).order(ByteOrder.LITTLE_ENDIAN)
                if (NativeTags.rawPixels(b, out)) return Pixels(out, b.width * 2, img.width, img.height)
            }
            val plane = img.planes[0]
            return Pixels(plane.buffer, plane.rowStride, img.width, img.height)
        }

        /** Looks at one photo, saves the first one. Returns what is wrong with it. */
        private fun judge(img: Image, watch: Watch): String? {
            var result: TotalCaptureResult? = null
            waitFor(3000) { result = watch.results[img.timestamp]; result != null }
            val p = cut(pixels(img), lens)
            val stats = ModeShot.stats(p.data, p.stride, p.width, p.height)
            val shape = SensorModeProbe.view(p.data, p.stride, p.width, p.height)
            val frame = result?.let { r -> of(r, CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.average()?.let { b ->
                b to (of(r, CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)?.toDouble() ?: chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble() ?: 1023.0) } }
            val camera = (chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { b -> IntArray(4).also { b.copyTo(it, 0) }.average() } ?: 64.0) to
                (chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)?.toDouble() ?: 1023.0)
            val (black, white) = levels(lens, frame, camera)
            val tops = stats.cell.map { it.max }.sortedDescending()
            val seen = Seen(SensorModeProbe.filled(p.data, p.stride, p.width, p.height), shape?.second ?: 0, stats.cell.minOf { it.low }, stats.cell.maxOf { it.middle },
                stats.cell.maxOf { it.high }, tops[0].takeIf { it == tops[1] && it > 1000 }, black, white, seenView?.let { v -> shape?.first?.cropOf(v) } ?: 0)
            photos++
            photoFocus += result?.let { of(it, CaptureResult.LENS_FOCUS_DISTANCE) }?.toString() ?: "not said"
            val e = result?.let { of(it, CaptureResult.SENSOR_EXPOSURE_TIME)?.let { ns -> ModeShot.Exposure(ns, of(it, CaptureResult.SENSOR_SENSITIVITY) ?: exposure.iso) } } ?: exposure
            // A full-size mode may stop at a low ISO: the room is as dark as the viewfinder measured it (Xiaomi 15, H23).
            val dark = darkRoom(exposure)
            if (dark && almostBlack(seen)) note("too dark here to judge the picture itself, try again in better light")
            if (!saved) {
                saved = true
                note("photo: ${p.width}x${p.height}, ${modeOf(result)}, ${seen.fill}, colour blocks ${seen.block}, codes ${seen.low}..${seen.high} (middle ${seen.middle}) in steps of ${stats.step}, " +
                    "black %.0f, white %.0f, ${e.ns / 1000} us, ISO ${e.iso}".format(java.util.Locale.US, black, white) + (if (result == null) ", no data came with it" else "") + light(result))
                note("focus: viewfinder ${focus ?: "not said"}, asked for the photo ${sessionFocus ?: "nothing"}, photo ${result?.let { of(it, CaptureResult.LENS_FOCUS_DISTANCE) } ?: "not said"}, " +
                    "lens " + when (result?.let { of(it, CaptureResult.LENS_STATE) }) { CaptureResult.LENS_STATE_STATIONARY -> "still"; CaptureResult.LENS_STATE_MOVING -> "moving"; else -> "not said" })
                otherMode(lens, modeNumber(result))?.let(::note)
                val matrix = chars.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)
                val cfa = when (photo?.colourOrder ?: chars.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)) {
                    1 -> listOf(1, 0, 2, 1); 2 -> listOf(1, 2, 0, 1); 3 -> listOf(2, 1, 1, 0); else -> listOf(0, 1, 1, 2) }
                runCatching { save.photo(lens, p, PlainDng.Info(p.width, p.height, List(4) { Math.round(black).toInt() }, white.toInt(), cfa, Build.MANUFACTURER, Build.MODEL,
                    "RawLens lens ${lens.name}, camera ${lens.cameraId}, ${modeOf(result)}, colour blocks ${seen.block}", e.ns, e.iso,
                    List(9) { matrix?.getElement(it % 3, it / 3)?.toDouble() ?: if (it % 4 == 0) 1.0 else 0.0 },
                    chars.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 21,
                    result?.get(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { it.toDouble() } ?: listOf(0.5, 1.0, 0.6),
                    when (chars.get(CameraCharacteristics.SENSOR_ORIENTATION)) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 }, seen.block)) }
                    .onFailure { note("the photo could not be saved: ${it.message}"); Log.w(TAG, "save", it) }
            }
            return (faults(lens, seen, dark, searching, still) + listOfNotNull(wrongAperture(lens, result?.let { of(it, CaptureResult.LENS_APERTURE) }))).takeIf { it.isNotEmpty() }?.joinToString("; ")
        }

        override fun close() {
            runCatching { session?.close() }
            runCatching { device.close() }
            samsung?.close()
            jpegBeside?.close()
            SensorModeProbe.closeReaders(handler, *readers.toTypedArray())
            thread.quitSafely()
        }
    }

    private const val NO_FRAME = "the viewfinder shows nothing"
    private const val MOTO_INFO = "com.lenovo.moto.envinfo."
    private val MOTO_VALUES = setOf("lux_idx", "lux_level", "analog_gain", "thermal_level")
}
