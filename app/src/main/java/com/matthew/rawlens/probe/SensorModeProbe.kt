// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.annotation.SuppressLint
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
import android.hardware.camera2.params.StreamConfigurationMap
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Range
import android.util.Size
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit

/**
 * Root lab tier 2: tries each no-root route the scan found on the real camera, checks what the
 * HAL actually delivers and turns the routes that work into virtual lenses (vendor keys + RAW size).
 *
 * Only asks the HAL through normal Camera2 calls (keys, session type, reader size): nothing on the
 * system is changed, so there is nothing to restore. Root routes (props, camx overrides) are not
 * probed here. Proof that a mode was reached: the sensor's own mode number in the capture result, an unlisted
 * size showing the same scene as the normal picture, a picture showing only the centre of it (sensor zoom:
 * Android never crops RAW itself), deeper codes, or a frame rate the baseline cannot reach. Frames that are
 * dark, flat or different prove nothing: a dark 108 MP frame is only noise.
 */
internal object SensorModeProbe {
    private const val TAG = "SensorModeProbe"
    /** Full-size streams are captured as stills: some HALs die streaming them (14 Ultra). */
    private const val STILL_ONLY_PIXELS = 20_000_000L
    private const val STREAM_MS = 1500L
    private const val PICTURE_FRAME = 12
    private const val ZOOM_AFTER_MS = 300L
    private const val OPEN_S = 4L
    private const val FRAME_S = 6L
    private const val ZOOM = "android.control.zoomRatio"
    /** Frames before the picture is sampled: exposure has settled, and a zoom step has reached the sensor. */
    private const val VIEW_FRAME = 8
    private const val SETTLE_MS = 1200L
    private const val FOCUS_MS = 3000L
    private const val RESULT_MS = 1500L
    private const val STILLS = 4
    /** The sensor mode Qualcomm really ran, in every result of recent phones, also without root. */
    private const val SENSOR_MODE = "com.qti.sensorbps.mode_index"
    /** Result keys that report the sensor mode; values equal to the mode index are proof. */
    private val MODE_RESULT = Regex("mode_index|DCGMode|in_sensor_crop|seamlessMode|sensor_?mode|current_mode|sensorscenario|insensorzoom|vhdrResult|enableLofic", RegexOption.IGNORE_CASE)

    data class Attempt(val candidate: RootSensorScan.Candidate, val route: RootSensorScan.Route,
                       val cameraId: String, val size: MtkImgsensorElf.Size, val unlistedSize: Boolean) {
        val label: String get() = "${candidate.source} ${candidate.modeText} (${candidate.label}) · ${route.text}"
        /** Routes with the same slot reach the same mode: one lens is enough. */
        val slot: String get() = "$cameraId/${candidate.group ?: "${candidate.index}/${candidate.size ?: size}/${candidate.feature.orEmpty()}"}${if (route.live) "/live" else if (route.rawBeside && route.operatingMode != 0) "/beside" else ""}"
    }

    enum class Verdict { WORKS, UNCONFIRMED, FAILED }

    data class Outcome(val attempt: Attempt, val verdict: Verdict, val note: String,
                       val frames: Int = 0, val fps: Float = 0f, val modeValues: Map<String, String> = emptyMap(),
                       /** Measured sensor zoom: 2 or 4, 1 = normal view, 0 = the pictures could not be compared. */
                       val crop: Int = 0,
                       /** Same-colour pixel block of the frame: 1 Bayer, 2 Quad, 3 Nona, 4 = 4x4, 0 = not measured. */
                       val block: Int = 0,
                       /** What the pixels look like, kept whatever the verdict. */
                       val details: String = "",
                       /** The picture came, then the camera service went down: no route for RawLens. */
                       val crashedAfter: Boolean = false,
                       /** This camera gives RAW only beside a preview, see [Baseline.company]: RawLens must run one too. */
                       val company: Boolean = false,
                       val levels: Levels? = null, /** The levels the phone names for these very frames. */ val told: Told? = null)

    data class Told(val black: Float, val white: Int)

    /**
     * Pure: a 10-bit frame whose phone still names the levels of its 14-bit normal mode (possible on a Xiaomi 14, modes 39-41)
     * would come out black. Returns the 10-bit levels to use, null when the phone's own fit.
     */
    internal fun levelsFor(levels: Levels?, told: Told?): Told? =
        if (levels == null || told == null || told.white <= 1023 || levels.max > 1023 || levels.min >= told.black / 2) null
        else Told(Math.round(told.black * 1023 / told.white).toFloat(), 1023)

    /**
     * Pure: the other way round. A Xiaomi 14 Ultra gives 50 MP photos on a 14-bit scale (black 1024) on lenses whose normal mode is
     * 10-bit, and still names 64 and 1023. Returns the photo's own levels, null when the phone's fit.
     */
    internal fun photoLevels(levels: Levels?, told: Told?): Pair<Int, Int>? =
        if (levels == null || told == null || told.white != 1023 || levels.max <= 1023 || levels.min < told.black * 12) null
        else Math.round(told.black * 16) to 16383

    /** Pure: the levels of these codes, from the ones the phone names for the frame or, without a result, for the camera. */
    internal fun rangeOf(levels: Levels?, named: Told): Told =
        photoLevels(levels, named)?.let { Told(it.first.toFloat(), it.second) } ?: levelsFor(levels, named) ?: named

    /** The live stream gave a picture and then stopped (Xiaomi 14, modes 4 and 13): no lens. */
    internal fun stopped(o: Outcome): Boolean = o.frames in 1..2 && !o.attempt.route.live && !isPhoto(o.attempt)

    /** Baseline of one camera with no vendor keys: what "nothing changed" looks like. */
    data class Baseline(val fps: Float, val modeValues: Map<String, String>, val levels: Levels? = null, val view: View? = null, val block: Int = 0,
                        /** The RAW stream only runs beside a preview (POCO F7 ultra-wide). */ val company: Boolean = false)

    /** How a camera can be opened, and what it delivers there without any keys. */
    data class Reach(val cameraId: String, val baseline: Baseline?, val error: String?,
                     /** Another way in that needs a preview beside the RAW: a Xiaomi 15 fills its 50 MP photos only there. */ val photo: Reach? = null,
                     /** The camera opens by its own number. A Pixel 8 Pro opens its hidden ones only through the logical camera. */ val direct: Boolean = true) {
        /** The camera id [a] is tried on. */
        fun idFor(a: Attempt): String =
            // The camera that lists the size for its maximum resolution, not the same sensor behind another one (Sharp SH-51D).
            if (a.route.maxRes && direct) a.cameraId else (photo?.takeIf { a.route.beside } ?: this).cameraId

        /**
         * All ids [a] is tried on. A DCG session also goes to the sensor opened directly: the Xiaomi 15 Ultra refuses it on 0 and
         * 0/2 but runs it on 2, and the ordinary modes of 1.41 and before had settled on 0/2.
         */
        fun idsFor(a: Attempt): List<String> = listOfNotNull(idFor(a), a.cameraId.substringAfterLast('/')
            .takeIf { a.route.operatingMode in RootSensorScan.XIAOMI_DCG_SESSIONS && !a.route.maxRes }).distinct()
    }

    /** Pure: ordinary modes on the way that gives RAW alone, photos on the one beside a preview; a real picture wins over a dark one. */
    internal fun best(tried: List<Reach>): Reach? {
        fun picture(company: Boolean) = tried.firstOrNull { it.baseline?.view?.picture == true && it.baseline.company == company }
        val beside = picture(true)
        return picture(false)?.copy(photo = beside) ?: beside ?: tried.firstOrNull { it.baseline != null }
    }

    /** A frame as [W] x [H] block averages, to tell a zoomed picture from the normal one. */
    class View(val cells: FloatArray) {
        /** Neighbouring blocks agree in a picture and not in noise, however dark both are. */
        val picture: Boolean by lazy {
            val g = shrink(2)
            val at = { dx: Int, dy: Int -> Grid(g.w - 1, g.h - 1, FloatArray((g.w - 1) * (g.h - 1)) { n ->
                g.v[(n / (g.w - 1) + dy) * g.w + n % (g.w - 1) + dx] }) }
            at(0, 0).let { a -> a.match(at(1, 0), 0, 0) + a.match(at(0, 1), 0, 0) } / 2 >= 0.6f
        }

        private fun shrink(by: Int): Grid {
            val w = W / by; val h = H / by
            return Grid(w, h, FloatArray(w * h) { n ->
                var sum = 0f
                for (y in 0 until by) for (x in 0 until by) sum += cells[(n / w * by + y) * W + n % w * by + x]
                sum / (by * by)
            })
        }

        /** 1, 2, 4 or the [asked] zoom = this picture shows [normal] or its centre at that zoom; 0 = no clear answer (dark, flat, moved). */
        fun cropOf(normal: View, asked: Int = 0): Int {
            val scores = (listOf(1, 2, 4) + listOf(3).filter { it == asked }).associateWith { z ->
                val seen = shrink(maxOf(z, 2)) // compared at 48x36, 4x at 24x18
                val whole = if (z == 1) normal.shrink(2) else Grid(W, H, normal.cells)
                var best = -1f
                val reach = if (z == 4) 2 else 3
                for (dy in -reach..reach) for (dx in -reach..reach)
                    best = maxOf(best, seen.match(whole, (whole.w - seen.w) / 2 + dx, (whole.h - seen.h) / 2 + dy))
                best
            }
            val (z, top) = scores.maxBy { it.value }
            val next = scores.filterKeys { it != z }.values.max()
            // A soft scene matches a little at every zoom; the true one leaves a third of the error or less.
            return if (top >= 0.9f && top - next >= 0.05f && (1 - top) * 3 <= 1 - next) z else 0
        }

        private class Grid(val w: Int, val h: Int, val v: FloatArray) {
            /** Correlation with [o] placed at [x0],[y0]: 1 = same picture, whatever the brightness. */
            fun match(o: Grid, x0: Int, y0: Int): Float {
                var n = 0; var a = 0.0; var b = 0.0; var aa = 0.0; var bb = 0.0; var ab = 0.0
                for (y in 0 until h) for (x in 0 until w) {
                    val ox = x + x0; val oy = y + y0
                    if (ox !in 0 until o.w || oy !in 0 until o.h) continue
                    val p = v[y * w + x].toDouble(); val q = o.v[oy * o.w + ox].toDouble()
                    n++; a += p; b += q; aa += p * p; bb += q * q; ab += p * q
                }
                val va = aa - a * a / n; val vb = bb - b * b / n
                return if (va <= 1e-6 || vb <= 1e-6) 0f else ((ab - a * b / n) / Math.sqrt(va * vb)).toFloat()
            }
        }

        companion object { const val W = 96; const val H = 72 }
    }

    /** Sampled codes of the last frame against the camera's declared white level. */
    data class Levels(val min: Int, val max: Int, val aboveWhite: Float, /** Smallest code difference: 16 = 10 bits stored as 14. */ val step: Int = 1) {
        /** Codes past the white level, yet within 14 bits: a deeper readout, not packed bytes in a 16-bit buffer. */
        val deeper: Boolean get() = aboveWhite >= 0.01f && max < 1 shl 14
    }

    /** Pure: one attempt per probe-able route and camera. Hidden ids are tried after public ones. */
    fun plan(candidates: List<RootSensorScan.Candidate>, publicIds: Set<String>): List<Attempt> =
        candidates.flatMap { c ->
            val size = c.size ?: return@flatMap emptyList()
            val ids = c.cameraIds.sortedBy { if (it in publicIds) 0 else 1 }.take(1)
            c.noRoot.filter { it.probe }.flatMap { r -> ids.map { Attempt(c, r, it, r.size ?: size, r.size == null && !c.sizeOffered) } }
        // Two modes of one size share the plain route: asking twice gives the same lens twice.
        }.distinctBy { listOf(it.cameraId, it.size, it.route, it.candidate.feature) }.let { all ->
            // One camera after the other, so it stays open; numbers tried blindly come last, for whoever stops early.
            val order = all.map { it.cameraId }.distinct()
            all.sortedWith(compareBy({ it.candidate.why == ReportedSettings.RISKY }, { it.candidate.why == RootSensorScan.BLIND_WHY }, { order.indexOf(it.cameraId) }))
        }

    /**
     * Pure: the in-sensor zoom Qualcomm's own mode data names, 0 = none or not readable. Little-endian ints: [1] mode, [3] and [4]
     * the corner the mode starts at, [5] and [6] its size (realme 14 Pro+, modes 2 and 10: 2048,1536 of 8192x6144).
     */
    internal fun namedZoom(info: String?, mode: Int, size: MtkImgsensorElf.Size): Int {
        val b = info?.split(',')?.map { it.trim().toIntOrNull() ?: return 0 }?.takeIf { it.size >= 28 } ?: return 0
        val v = IntArray(7) { n -> (0..3).sumOf { (b[n * 4 + it] and 0xff) shl (8 * it) } }
        if (mode < 0 || v[1] != mode || v[5] != size.width || v[6] != size.height || v[3] <= 0 || v[4] <= 0) return 0
        fun times(corner: Int, side: Int) = (corner * 2 + side) / side.toFloat()
        val wide = times(v[3], v[5]); val zoom = Math.round(wide)
        return zoom.takeIf { it in 2..4 && Math.abs(wide - zoom) < 0.05f && Math.abs(times(v[4], v[6]) - zoom) < 0.05f } ?: 0
    }

    /** Pure: the full sizes of cameras that showed up late, only under another app's name, and OPPO's other modes of the normal size. */
    fun fullSizes(devices: List<CameraDumpParser.Device>, vendorTags: Set<String>, reach: Map<String, Reach>): List<Attempt> {
        if (devices.isEmpty()) return emptyList()
        val inputs = RootSensorScan.Inputs(emptyList(), emptyMap(), CameraDumpParser.Dump(devices, 0, emptyList(), vendorTags),
            emptySet(), emptyList(), emptyList(), emptyList(), "", emptyList())
        return plan(RootSensorScan.candidates(inputs), emptySet()).filter { a -> a.unlistedSize || a.candidate.index >= 0 && a.candidate.fps < 48 &&
            a.route.keys.any { it.name == OppoNativeFullRes.MODE_KEY } && a.route.keys.any { it.name == OPLUS_SDK } }
            .flatMap { a -> reach[a.cameraId]?.idsFor(a).orEmpty().map { a.copy(cameraId = it) } }.distinct()
    }

    /** Pure: the verdict from what arrived. Kept apart from Camera2 so it is host-tested. */
    fun judge(a: Attempt, gotSize: MtkImgsensorElf.Size?, frames: Int, flat: Boolean, fps: Float,
              modeValues: Map<String, String>, baseline: Baseline?, levels: Levels? = null, crop: Int = 0,
              picture: Boolean = false, block: Int = 0, /** [layout] of an unlisted size. */ filled: String? = null): Pair<Verdict, String> {
        if (frames == 0 || gotSize == null) return Verdict.FAILED to "no frame arrived"
        if (gotSize != a.size) return Verdict.FAILED to "got $gotSize, not ${a.size}"
        if (flat) return Verdict.FAILED to "frame is flat (no picture)"
        if (a.unlistedSize && filled != null && filled.startsWith(PARTLY)) return Verdict.FAILED to "not a real ${a.size}: $filled"
        ReportedSettings.apertureReached(a.candidate.feature, modeValues[ReportedSettings.APERTURE])?.let { reached ->
            val now = modeValues[ReportedSettings.APERTURE]; val before = baseline?.modeValues?.get(ReportedSettings.APERTURE)
            return if (!reached) Verdict.FAILED to "the lens stayed at f/$now"
                else if (before == null || before == now) Verdict.UNCONFIRMED to "the phone names f/$now, but nothing shows that it changed"
                else Verdict.WORKS to "the lens went from f/$before to f/$now"
        }
        val own = a.route.keys.map { it.name }.toSet()
        val lens = modeValues[ACTIVE_LENS]; val normalLens = baseline?.modeValues?.get(ACTIVE_LENS)
        if (lens != null && normalLens != null && lens != normalLens) return Verdict.FAILED to "the phone changed to lens $lens instead"
        val ran = modeValues[SENSOR_MODE]; val normal = baseline?.modeValues?.get(SENSOR_MODE)
        // The mode number can be the one that was asked for (nubia NX713J: "mode 2", 60 fps, ran at 30).
        val fast = a.candidate.fps
        val slow = !a.unlistedSize && crop <= 1 && block <= maxOf(1, baseline?.block ?: 1) && fast >= 50 && fps > 0f && fps < fast * 0.6f
        if (ran != null && normal != null && SENSOR_MODE !in own) {
            if (slow && ran == "${a.candidate.index}" && ran != normal)
                return Verdict.UNCONFIRMED to "the phone names mode $ran, but it runs at %.0f fps, not $fast".format(fps)
            if (ran != normal && (a.candidate.index < 0 || ran == "${a.candidate.index}"))
                return Verdict.WORKS to "the sensor runs mode $ran (normally $normal)" + if (crop > 1) ", ${crop}x sensor zoom" else ""
            if (ran != normal) return Verdict.UNCONFIRMED to "the sensor runs mode $ran, not ${a.candidate.index} (normally $normal)"
            if (crop <= 1 && block <= maxOf(1, baseline.block)) return Verdict.FAILED to "frames arrive but $STAYED $ran"
        }
        val proof = modeValues.filterKeys { it !in own && it != ACTIVE_LENS && it != ReportedSettings.APERTURE }.filter { (k, v) ->
            a.candidate.index >= 0 && v.split(',').lastOrNull()?.trim() == a.candidate.index.toString() && baseline?.modeValues?.get(k) != v
        }
        if (proof.isNotEmpty() && !slow) return Verdict.WORKS to "HAL reports ${proof.entries.first().let { "${it.key.substringAfterLast('.')}=${it.value}" }}"
        if (crop > 1) return Verdict.WORKS to "the picture shows only the centre: ${crop}x sensor zoom"
        if (block > 1 && baseline?.block == 1) return Verdict.WORKS to "pixels come in ${block}x$block colour blocks, normally binned"
        if (a.unlistedSize) return when {
            crop == 1 -> Verdict.WORKS to "unlisted ${a.size} shows the same scene as the normal picture"
            !picture -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives, but it is too dark or plain to check the picture"
            baseline?.view?.picture == true -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives, but the picture differs from the normal one (phone moved, or only part of it is filled)"
            else -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives with a picture, nothing to compare it with"
        }
        // Unihertz Titan 2, "raw.bpp 14": codes in steps of 16 up to 6336, the same 10 bits written as bigger numbers.
        val normal10 = baseline?.levels
        if (levels != null && normal10 != null && levels.deeper && !normal10.deeper && normal10.step == 1 && levels.step >= 4 && levels.max / levels.step < 1024)
            return Verdict.FAILED to "codes in steps of ${levels.step}: the normal picture in bigger numbers, not a deeper RAW"
        if (levels?.deeper == true && baseline?.levels?.deeper == false)
            return Verdict.WORKS to "codes up to ${levels.max}, above the normal white level: deeper RAW"
        val base = baseline?.levels?.step ?: 1
        if (levels != null && base >= 4 && levels.step * 4 <= base)
            return Verdict.WORKS to "codes in steps of ${levels.step}, normally $base: deeper RAW"
        val target = a.candidate.fps
        if (target >= 50 && fps >= target * 0.85f && fps > (baseline?.fps ?: 0f) * 1.2f)
            return Verdict.WORKS to "%.0f fps (baseline %.0f)".format(fps, baseline?.fps ?: 0f)
        return Verdict.UNCONFIRMED to "frames arrive but nothing shows the mode changed" +
            (if (fps > 0f) " (%.0f fps, baseline %.0f)".format(fps, baseline?.fps ?: 0f) else "") +
            (levels?.let { ", codes ${it.min}..${it.max}" } ?: "") + (if (crop == 1) ", same view" else if (!picture) ", too dark or plain to compare" else "") +
            modeValues.filter { (k, v) -> k !in own && baseline?.modeValues?.get(k)?.let { it != v } == true }.entries
                .joinToString("") { ", ${it.key.substringAfterLast('.')} now ${it.value}" }
    }

    /**
     * Pure: what is worth asking again while vivo's own-camera permission is held: sizes the phone does not list and
     * that no usable route has reached. [vcf] = with the VCF value too, full size only.
     */
    fun withVivoGate(attempts: List<Attempt>, outcomes: List<Outcome>, vcf: Boolean): List<Attempt> {
        val reached = outcomes.filter { it.verdict == Verdict.WORKS && usable(it) }.map { it.attempt.slot }.toSet()
        // Smaller sizes only by vivo's own keys: the plain routes just fill a buffer from the normal mode. Plain full size
        // crashed the camera service (X100 Ultra), so the routes that name a mode go first.
        fun vivoKeys(a: Attempt) = a.route.keys.any { "vivo" in it.name }
        return attempts.filter { it.unlistedSize && !it.route.video && it.slot !in reached && (isPhoto(it) || !vcf && vivoKeys(it)) }
            // The mode key alone gave every full size of the X200 Ultra; beside a preview nearly each try took the service down.
            .sortedWith(compareBy({ !isPhoto(it) }, { !vivoKeys(it) }, { it.route.beside }))
            .map { it.copy(route = it.route.copy(text = it.route.text + if (vcf) " + vivo permission + VCF" else " + vivo permission", vivoGate = true)) }
    }

    /**
     * Pure: same-colour block size from the mean code at each of the 24x24 pixel phases (24 holds 2x2, 4x4, 6x6 and
     * 8x8 patterns). A picture averages out over the frame, the colour filter does not. 0 = no clear pattern.
     */
    fun blockOf(phase: DoubleArray): Int {
        val mean = phase.average(); val total = phase.sumOf { (it - mean) * (it - mean) }
        if (total <= 1e-6) return 0
        val explained = (1..4).associateWith { b ->
            val sum = DoubleArray(4); val n = IntArray(4)
            fun colour(i: Int) = (i / 24 / b % 2) * 2 + i % 24 / b % 2
            for (i in phase.indices) { sum[colour(i)] += phase[i]; n[colour(i)]++ }
            1 - phase.indices.sumOf { i -> (phase[i] - sum[colour(i)] / n[colour(i)]).let { it * it } } / total
        }
        val (b, top) = explained.maxBy { it.value }
        return if (top >= 0.7 && top - explained.filterKeys { it != b }.values.max() >= 0.2) b else 0
    }

    /**
     * Every way to open the camera [id], best first, tried as RawLens does: directly, as the vendor's own "0-5" or
     * "0/5" camera, and as sensor 5 behind camera 0. [parents] = cameras that may hold it, declared ones first.
     */
    fun routesTo(id: String, parents: List<String>, exists: (String) -> Boolean): List<String> =
        (listOf(id) + parents.filter { it != id }.flatMap { p ->
            listOf("$p-$id", "$p/$id").filter(exists) + "$p$THROUGH$id"
        }).distinct()

    /** Tries [routes]; [onRoute] hears about each. The first that delivers frames is used, a real picture wins over a dark one. */
    fun reach(context: Context, id: String, routes: List<String>, onRoute: (Reach) -> Unit): Reach = withCamera { link ->
        val manager = context.getSystemService(CameraManager::class.java)
        val tried = routes.map { route ->
            // An earlier request may have taken the service down: "unknown device" then says nothing about this camera.
            awaitCameras(manager, route.substringBefore('/'))
            runCatching { baseline(manager, route, link) }
                .fold({ Reach(route, it, if (it == null) "no RAW size" else null) }, { Reach(route, null, it.message ?: it.javaClass.simpleName) })
                .also { onRoute(it); link.drop(); if (it.error != null) awaitCameras(manager) }
        }
        best(tried)?.copy(direct = tried.any { it.cameraId == id && it.baseline != null }) ?: Reach(id, null, tried.first().error)
    }

    /** The open camera, kept for the next try on the same id: opening costs more than most tries. */
    private class Link(val handler: Handler) {
        private var id: String? = null
        private var device: CameraDevice? = null
        @Volatile private var error: String? = null

        @SuppressLint("MissingPermission")
        fun open(manager: CameraManager, wanted: String): CameraDevice {
            device?.let { if (id == wanted && error == null) return it }
            drop()
            val opened = CountDownLatch(1)
            val got = java.util.concurrent.atomic.AtomicReference<CameraDevice>()
            manager.openCamera(wanted, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) { got.set(d); opened.countDown() }
                override fun onDisconnected(d: CameraDevice) = lost(d, "disconnected")
                override fun onError(d: CameraDevice, code: Int) = lost(d, "open error $code")
                private fun lost(d: CameraDevice, why: String) {
                    d.close()
                    if (got.get() == null || got.get() === device) error = why
                    opened.countDown()
                }
            }, handler)
            check(opened.await(OPEN_S, TimeUnit.SECONDS)) { "camera $wanted did not open" }
            val d = got.get() ?: throw IllegalStateException(error ?: "camera $wanted did not open")
            id = wanted; device = d
            return d
        }

        /** The phone closed the camera on us. */
        val broken: Boolean get() = error != null

        fun drop() {
            runCatching { device?.close() }
            device = null; id = null; error = null
        }
    }

    private fun <T> withCamera(block: (Link) -> T): T {
        val thread = HandlerThread("sensor-mode-probe").apply { start() }
        val link = Link(Handler(thread.looper))
        try { return block(link) } finally { link.drop(); thread.quitSafely() }
    }

    /** Cameras that never answered while others did, since the app started. */
    private val silent: MutableSet<String> = java.util.concurrent.ConcurrentHashMap.newKeySet()

    /** False when the camera service was gone and had to come back: the last request killed it. */
    internal fun awaitCameras(manager: CameraManager, id: String? = null): Boolean {
        fun listed() = runCatching { manager.cameraIdList.isNotEmpty() }.getOrDefault(false)
        // Hidden camera 2 of a OnePlus 6 answers, but not to the question for its keys: 15 s lost before every try.
        fun answers(id: String) = runCatching { manager.getCameraCharacteristics(id) }.getOrNull()?.let { c ->
            runCatching { c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) != null }.getOrDefault(false) ||
                runCatching { c.keys.isNotEmpty() }.getOrDefault(false)
        } ?: false
        fun up() = listed() && (id == null || id in silent || answers(id))
        if (up()) return true
        repeat(30) { Thread.sleep(500); if (up()) { Thread.sleep(1000); return false } }
        // The others are there: this one stays silent, waiting for it again would change nothing.
        if (id != null && listed()) silent += id
        return false
    }

    /**
     * Pure: sizes that could restart the whole phone. A camera that hides its RAW has nothing checking a guessed size
     * before the driver gets it: a Galaxy M35 accepted 8160x6120 and went down each time, alone and beside a preview.
     * So did a Galaxy S24 with listed RAW, on camera 0 and then on 0/5, the same sensor. Both are Exynos phones ([exynos]), and
     * none of their other guessed sizes was ever accepted.
     * [restarts] = steps ("camera 0 8160x6120 ...") that did it on this phone before, with any probe version: the size is left out
     * on every camera, because several ids lead to one sensor.
     */
    internal fun dangerous(a: Attempt, rawHidden: Boolean, samsung: Boolean, exynos: Boolean, restarts: Set<String>): Boolean = a.unlistedSize &&
        (exynos || rawHidden && (samsung || restarts.isNotEmpty()) || restarts.any { it.split(' ').getOrNull(2) == "${a.size}" })

    /** Routes this camera says it cannot do are not worth a try. */
    fun offered(context: Context, a: Attempt): Boolean = runCatching {
        val chars = context.getSystemService(CameraManager::class.java).getCameraCharacteristics(sensorId(a.cameraId))
        (a.route.zoom <= 1f || Build.VERSION.SDK_INT >= 30 && chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.contains(a.route.zoom) == true) &&
            (a.route.useCase != RootSensorScan.CROPPED_RAW_USE_CASE || Build.VERSION.SDK_INT >= 34 &&
                chars.get(CameraCharacteristics.SCALER_AVAILABLE_STREAM_USE_CASES)?.contains(a.route.useCase) == true)
    }.getOrDefault(false)

    /** "0/5" means sensor 5 behind camera 0, unless the phone itself has a camera called that. */
    private const val THROUGH = "/"
    private fun openId(id: String, manager: CameraManager): Pair<String, String?> {
        val cut = id.indexOf('/')
        if (cut < 0) return id to null
        val physical = id.substring(cut + 1)
        return if (runCatching { manager.getCameraCharacteristics(id) }.isSuccess) id to null else id.substring(0, cut) to physical
    }
    private fun sensorId(id: String) = id.substringAfterLast('/')

    /**
     * Blocking, off the main thread, with the app's own camera closed. [progress] gets "i/n label"; it may throw to stop.
     * Skipped without a try: other routes to a mode already reached, a session the phone refused before, and a
     * request that killed the camera service on another camera.
     */
    fun run(context: Context, attempts: List<Attempt>, known: Map<String, Baseline?> = emptyMap(), onOutcome: (Outcome) -> Unit = {},
            /** The answer of an earlier run: taken as it is, the camera is not asked again. */ earlier: (Attempt) -> Outcome? = { null },
            /** Asked between two tries; [rest] then runs with the camera closed. */ restDue: () -> Boolean = { false }, rest: () -> Unit = {},
            /** Gets one whole RAW picture of every try, while the camera is still open. */ onPicture: ((Attempt, Picture) -> Unit)? = null,
            progress: (String) -> Unit): List<Outcome> = withCamera { link ->
        val manager = context.getSystemService(CameraManager::class.java)
        val memory = context.getSystemService(android.app.ActivityManager::class.java)
        val baselines = HashMap(known)
        val reached = HashMap<String, Boolean>(); val refused = HashSet<String>(); val deadly = HashSet<String>()
        val locked = ArrayList<Set<String>>()
        attempts.mapIndexedNotNull { i, a ->
            val session = sessionOf(a)
            val done = reached[a.slot]
            if (locked.any { keys -> a.route.keys.map { it.name }.containsAll(keys) }) return@mapIndexedNotNull null
            if (session in refused || deadlyKey(manager, a) in deadly || done == true || done == false && !usable(a)) return@mapIndexedNotNull null
            earlier(a)?.let { o ->
                // Same conclusions as below, so the routes left out then stay left out.
                if (o.note == REFUSED) refused += session
                if (o.note == CRASHED) deadly += deadlyKey(manager, a)
                if (o.note.startsWith(LICENSED)) locked += a.route.keys.map { k -> k.name }.toSet()
                if (o.verdict == Verdict.WORKS) reached[a.slot] = usable(a) && !o.crashedAfter
                onOutcome(o)
                return@mapIndexedNotNull o
            }
            if (restDue()) { link.drop(); rest() }
            progress("${i + 1}/${attempts.size} ${a.label}")
            val base = baselines.getOrPut(a.cameraId) { runCatching { baseline(manager, a.cameraId, link) }.getOrNull() }
            runCatching {
                val free = android.app.ActivityManager.MemoryInfo().also(memory::getMemoryInfo).availMem
                check(a.size.width.toLong() * a.size.height * 2 * 3 < free) { "not enough free memory for ${a.size}" }
                attempt(manager, a, base, link, onPicture?.let { take -> { p -> take(a, p) } }) { baselines[a.cameraId] = it }
            }.getOrElse {
                Log.w(TAG, "probe failed: ${a.label}", it)
                if (it.message == REFUSED) refused += session
                // The phone wants a licensed app for these keys, whatever their values.
                if (needsLicence(it.message) && a.route.keys.isNotEmpty()) {
                    locked += a.route.keys.map { k -> k.name }.toSet()
                    link.drop()
                    return@getOrElse Outcome(a, Verdict.FAILED, "$LICENSED (${it.message})")
                }
                Outcome(a, Verdict.FAILED, it.message ?: it.javaClass.simpleName)
            }.let { o ->
                if (o.verdict != Verdict.FAILED) {
                    val broken = link.broken
                    link.drop()
                    val up = !isPhoto(a) || awaitCameras(manager, a.cameraId.substringBefore('/'))
                    return@let if (broken || !up) o.copy(note = o.note + AFTER, crashedAfter = true) else o
                }
                // Refused, or the sensor stayed as it was: the camera is as good as new. Anything else starts afresh.
                if (o.note != REFUSED && o.note != NOT_TAKEN && STAYED !in o.note) link.drop()
                // A HAL that died needs a moment before the next open.
                if (o.frames == 0 && !o.note.startsWith(LICENSED) && o.note != REFUSED && o.note != NOT_TAKEN) Thread.sleep(1000)
                if (awaitCameras(manager, a.cameraId.substringBefore('/'))) o
                else { deadly += deadlyKey(manager, a); o.copy(note = CRASHED) }
            }.also {
                if (it.verdict == Verdict.WORKS) reached[a.slot] = usable(a) && !it.crashedAfter
                // A changed sensor must not leak into the next try.
                if (it.verdict == Verdict.WORKS || it.verdict == Verdict.UNCONFIRMED) link.drop()
                Log.i(TAG, "${it.verdict} ${a.label}: ${it.note}"); onOutcome(it)
            }
        }
    }

    /** Pure: what the phone is asked to set up. Refused once, the same thing is not asked again, so everything that differs belongs in here. */
    internal fun sessionOf(a: Attempt): String = listOf(a.cameraId, a.size, a.route.copy(text = "", keys = a.route.keys.filter { it.scope == VendorKeyScope.SESSION }
        .sortedBy { it.name }, zoom = 0f, previewKeys = false, jpegShot = false, patience = 0)).joinToString()

    /** What kills a combined camera can work on the lens itself (Motorola Signature: full size), so they count apart. */
    private fun deadlyKey(manager: CameraManager, a: Attempt): String {
        val combined = '/' in a.cameraId || runCatching { manager.getCameraCharacteristics(a.cameraId).physicalCameraIds.isNotEmpty() }.getOrDefault(false)
        return "$combined ${a.route.text}"
    }

    /**
     * Pure: the sensor's mode list says what an unlisted size really is. HALs also fill a big buffer from a small mode:
     * the Motorola Signature gives "8000x6000" while its sensor runs a 4000x3000 mode. [bits] = depth per mode, if known.
     */
    fun checkSize(o: Outcome, modes: List<CameraDumpParser.SensorMode>, bits: Map<Int, Int> = emptyMap()): Outcome {
        val ran = o.modeValues[SENSOR_MODE]?.toIntOrNull() ?: return o
        val real = modes.firstOrNull { it.index == ran }?.size ?: return o
        val depth = bits[ran]?.let { " RAW$it" }.orEmpty()
        val asked = o.attempt.size
        val seen = o.details.let { if (it.isEmpty()) "" else " [$it]" }
        return when {
            o.verdict == Verdict.FAILED || !o.attempt.unlistedSize -> if (depth.isEmpty() || o.verdict == Verdict.FAILED) o else o.copy(note = o.note + ". Mode $ran is $real$depth")
            real == asked -> o.copy(verdict = Verdict.WORKS, note = "the sensor really runs $real$depth (mode $ran)$seen" + if (o.crashedAfter) AFTER else "")
            real.width >= asked.width -> o.copy(verdict = Verdict.UNCONFIRMED, note = "full resolution, but the sensor's mode $ran has $real$depth: part of the picture is not real$seen")
            else -> o.copy(verdict = Verdict.FAILED, note = "not a real $asked: the sensor runs mode $ran, $real$depth$seen")
        }
    }

    /** One "res info" line of Qualcomm's kernel driver: the mode a sensor was really set to. */
    data class KernelMode(val index: Int, val size: MtkImgsensorElf.Size, val features: String)

    /** Pure: null when [line] is something else. */
    fun kernelMode(line: String): KernelMode? = KERNEL_MODE.find(line)?.destructured?.let { (n, w, h, what) ->
        KernelMode(n.toInt(), MtkImgsensorElf.Size(w.toInt(), h.toInt()), what.trim()) }
    private val KERNEL_MODE = Regex("""res index: (\d+), width: (\d+), height: (\d+), capability: ?(.*?), fps""")

    /**
     * Pure: [ran] = what the kernel set the sensors to during this try. The HAL's mode number can be the one that was
     * asked for, so a mode the kernel never saw is not proven unless the picture itself shows it.
     */
    fun checkKernel(o: Outcome, ran: List<KernelMode>): Outcome {
        if (ran.isEmpty()) return o
        val mode = o.attempt.candidate.index
        val note = o.note + ". Kernel: " + ran.distinct().joinToString { "mode ${it.index} ${it.size} ${it.features}" }
        val seen = mode < 0 || ran.any { it.index == mode } || o.crop > 1 || o.block > 1
        return o.copy(note = note, verdict = if (o.verdict == Verdict.WORKS && !seen) Verdict.UNCONFIRMED else o.verdict)
    }

    private class Capture(val size: MtkImgsensorElf.Size?, val frames: Int, val flat: Boolean, val fps: Float,
                          val modeValues: Map<String, String>, val levels: Levels?, val view: View?, val block: Int, val filled: String? = null, val told: Told? = null,
                          /** What did arrive around a photo. */ val story: String = "")

    /**
     * Every size the phone lists for [format], the slow ones included: Android keeps sizes under 20 fps in a list of their own.
     * A Zenfone 9's hidden camera 3 has its only RAW there, 8192x6144 at 10 fps (2026-12-26).
     */
    internal fun listedSizes(map: StreamConfigurationMap?, format: Int): List<Size> =
        bothLists({ map?.getOutputSizes(format) }, { map?.getHighResolutionOutputSizes(format) })

    /** Pure: a list the phone cannot read counts as empty. */
    internal fun <T> bothLists(normal: () -> Array<T>?, slow: () -> Array<T>?): List<T> =
        listOf(normal, slow).flatMap { runCatching(it).getOrNull()?.toList().orEmpty() }.distinct()

    /** The RAW size to try on a camera that lists none, as RawLens does on Samsung (Galaxy M35); null when RAW is listed. */
    internal fun hiddenRaw(chars: CameraCharacteristics): Size? = runCatching {
        chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.takeIf { listedSizes(it, ImageFormat.RAW_SENSOR).isEmpty() }?.let { SamsungRawCompatibility.hiddenSize(chars, it) }
    }.getOrNull()

    /** The camera service only lets an unlisted RAW through to the phone's camera software with the vendor flag (RawReaderUsage). */
    internal const val HIDDEN_RAW_USAGE = RawSizePreferenceStore.VENDOR_READER_USAGE or android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN

    private fun baseline(manager: CameraManager, id: String, link: Link): Baseline? {
        val chars = manager.getCameraCharacteristics(openId(id, manager).let { it.second ?: it.first })
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
        val raw = listedSizes(map, ImageFormat.RAW_SENSOR).maxByOrNull { it.width.toLong() * it.height } ?: hiddenRaw(chars) ?: return null
        fun take(company: Boolean): Baseline {
            val c = capture(manager, id, chars, MtkImgsensorElf.Size(raw.width, raw.height), false,
                VendorKeyProfile(), RootSensorScan.Route(""), still = false, fps = 0, link, company = company)
            check(c.frames > 0) { "no frame arrived" }
            return Baseline(c.fps, c.modeValues, c.levels, c.view, c.block, company)
        }
        return runCatching { take(false) }.getOrElse { alone ->
            link.drop()
            awaitCameras(manager)
            runCatching { take(true) }.getOrElse { throw alone }
        }
    }

    private fun attempt(manager: CameraManager, a: Attempt, known: Baseline?, link: Link, onPicture: ((Picture) -> Unit)? = null, onBaseline: (Baseline) -> Unit): Outcome {
        val chars = manager.getCameraCharacteristics(openId(a.cameraId, manager).let { it.second ?: it.first })
        val still = !a.route.live && (a.route.beside || a.size.width.toLong() * a.size.height >= STILL_ONLY_PIXELS)
        val c = capture(manager, a.cameraId, chars, a.size, a.unlistedSize, profileOf(a), a.route, still, a.candidate.fps, link,
            known?.modeValues?.get(SENSOR_MODE).takeIf { a.route.zoom <= 1f }, company = known?.company == true, onPicture = onPicture)
        var base = known
        fun crop() = base?.view?.let { c.view?.cropOf(it, a.route.zoom.toInt()) } ?: 0
        val picture = c.view?.picture == true
        fun judged(crop: Int) = judge(a, c.size, c.frames, c.flat, c.fps, c.modeValues, base, c.levels, crop, picture, c.block, c.filled)
        var crop = crop()
        if (crop == 0 && picture && judged(0).first == Verdict.UNCONFIRMED) {
            // The phone was moved since the normal picture was taken: take a new one and compare again.
            runCatching { baseline(manager, a.cameraId, link) }.getOrNull()?.let { base = it; onBaseline(it); crop = crop() }
        }
        // A dark or plain picture cannot show it; the phone's own data about the mode can.
        val named = if (crop == 0) namedZoom(c.modeValues[MODE_INFO], a.candidate.index, a.size) else 0
        if (named > 1) crop = named
        val (verdict, judged) = judged(crop).let { (v, text) -> v to if (named > 1) "$text (by the phone's own data, not seen in the picture)" else text }
        val note = if (c.frames == 0) judged + c.story else judged
        val details = listOfNotNull(c.levels?.let { "codes ${it.min}..${it.max} in steps of ${it.step}" },
            c.block.takeIf { it > 0 }?.let { "colour blocks ${it}x$it" }, c.filled,
            c.told?.let { "the phone says black %.0f, white %d".format(java.util.Locale.US, it.black, it.white) }).joinToString(", ")
        val pixels = if (c.block > 1 && verdict != Verdict.FAILED) ". Pixels in ${c.block}x${c.block} colour blocks: needs a remosaic" else ""
        val seen = if (verdict == Verdict.FAILED || "codes" in note) "" else c.levels?.let { " [codes ${it.min}..${it.max}, steps of ${it.step}]" }.orEmpty()
        return Outcome(a, verdict, note + pixels + seen, c.frames, c.fps, c.modeValues, crop, c.block, details, company = known?.company == true, levels = c.levels, told = c.told)
    }

    fun profileOf(a: Attempt): VendorKeyProfile = VendorKeyProfile(a.route.keys +
        (if (a.route.zoom > 1f) listOf(VendorKeyEntry(ZOOM, VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "${a.route.zoom}")) else emptyList()), a.route.operatingMode,
        a.route.slowFps.takeIf { it > 0 } ?: a.candidate.fps.takeIf { a.size.width.toLong() * a.size.height < STILL_ONLY_PIXELS && it in setOf(48, 50, 60) } ?: 0)

    const val CRASHED = "this request crashed the phone's camera service (it restarted); not tried on similar cameras"
    private const val AFTER = ", but the camera service stopped right after it"
    private const val PARTLY = "only"
    private const val OPLUS_SDK = "com.oplus.is.sdk.camera.package"
    private const val MODE_INFO = "org.codeaurora.qcamera3.sensor_meta_data.sensor_mode_info"
    private const val REFUSED = "session refused"
    private const val LICENSED = "the phone allows these keys only to licensed apps, other values not tried"
    internal fun needsLicence(message: String?) = message?.contains("authentication fails") == true
    private const val STAYED = "the sensor stayed in mode"
    private const val NOT_TAKEN = "this camera does not take the key"
    private const val ACTIVE_LENS = "android.logicalMultiCamera.activePhysicalId"

    private fun capture(manager: CameraManager, id: String, chars: CameraCharacteristics, size: MtkImgsensorElf.Size,
                        unlisted: Boolean, profile: VendorKeyProfile, route: RootSensorScan.Route, still: Boolean, fps: Int, link: Link,
                        /** The normal sensor mode: once the sensor has settled in it, nothing more is to be learned. */ normalMode: String? = null,
                        /** A preview runs along with a live RAW stream. */ company: Boolean = false,
                        onPicture: ((Picture) -> Unit)? = null): Capture {
        val zoom = route.zoom
        val (open, physical) = openId(id, manager)
        val handler = link.handler
        val cam = link.open(manager, open)
        // rawr reads OPPO's RAW10 photos through an ordinary CPU reader; the vendor flag is for unlisted RAW16.
        val usage = if (hiddenRaw(chars) != null) HIDDEN_RAW_USAGE else if (unlisted && !route.raw10 && !route.maxRes) RawSizePreferenceStore.VENDOR_READER_USAGE else android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN
        val template = if (still || route.live) CameraDevice.TEMPLATE_STILL_CAPTURE else CameraDevice.TEMPLATE_PREVIEW
        val reader = ImageReader.newInstance(size.width, size.height, if (route.raw10) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR, if (still) 2 else 3,
            if (route.live || route.shared) usage or android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN else usage)
        val normalRaw = if (!route.rawBeside) null else listedSizes(chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP), ImageFormat.RAW_SENSOR)
            .maxByOrNull { it.width.toLong() * it.height }
        val side = when {
            normalRaw != null -> ImageReader.newInstance(normalRaw.width, normalRaw.height, ImageFormat.RAW_SENSOR, 3, android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN)
            route.video -> ImageReader.newInstance(1920, 1080, ImageFormat.PRIVATE, 4, android.hardware.HardwareBuffer.USAGE_VIDEO_ENCODE)
            route.screen -> ImageReader.newInstance(1440, 1080, ImageFormat.PRIVATE, 4, android.hardware.HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE)
            route.beside || route.shared -> ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
            route.live -> ImageReader.newInstance(1440, 1080, ImageFormat.YUV_420_888, 3)
            company && !still -> ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
            else -> null
        }
        val jpeg = if (route.jpeg) ImageReader.newInstance(size.width, size.height, ImageFormat.JPEG, 1,
            if (route.jpegShot) android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN else if (route.shared) usage or android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN else usage) else null
        fun more(level: Int, w: Int, h: Int, format: Int = ImageFormat.YUV_420_888) = if (route.company < level) null else ImageReader.newInstance(w, h, format, 3)
        val readable = more(1, 1440, 1080)
        val thumbnail = more(2, 320, 240)
        val fullJpeg = more(3, size.width, size.height, ImageFormat.JPEG)
        val fullYuv = more(3, size.width, size.height)
        val extras = route.extras.map { it to if (it.encoder) ImageReader.newInstance(it.width, it.height, ImageFormat.PRIVATE, 4, android.hardware.HardwareBuffer.USAGE_VIDEO_ENCODE)
            else ImageReader.newInstance(it.width, it.height, ImageFormat.YUV_420_888, 3) }
        var session: CameraCaptureSession? = null
        try {
            val frames = ArrayList<Long>()
            var got: MtkImgsensorElf.Size? = null
            var flat = true
            var levels: Levels? = null
            var view: View? = null
            var block = 0
            var filled: String? = null
            var copy: Copy? = null
            // The same RAW stream runs before the photo; its pictures are thrown away.
            val warming = java.util.concurrent.atomic.AtomicBoolean(warmsUpAlone(onPicture != null && (still || route.keys.isEmpty() && zoom <= 1f), side != null, unlisted, route))
            val lastResult = java.util.concurrent.atomic.AtomicReference<TotalCaptureResult>()
            val white = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: Int.MAX_VALUE
            val wanted = when { !still -> Int.MAX_VALUE; route.beside -> 1; else -> STILLS }
            val done = CountDownLatch(1)
            val previews = java.util.concurrent.atomic.AtomicInteger()
            val photo = java.util.concurrent.ConcurrentLinkedQueue<String>()
            side?.setOnImageAvailableListener({ r -> while (true) { (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close(); previews.incrementAndGet() } }, handler)
            for (r in listOfNotNull(readable, thumbnail, fullYuv) + extras.map { it.second }) r.setOnImageAvailableListener({ while (true) (runCatching { it.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
            for (one in listOfNotNull(jpeg, fullJpeg)) one.setOnImageAvailableListener({ r -> runCatching { r.acquireNextImage() }.getOrNull()?.use { photo += "JPEG ${it.width}x${it.height}, ${it.planes[0].buffer.remaining()} bytes" } }, handler)
            reader.setOnImageAvailableListener({ r ->
                // Drain every image: acquireLatestImage would skip frames and halve the measured rate.
                while (true) {
                    val img = runCatching { r.acquireNextImage() }.getOrNull() ?: break
                    try {
                        if (!warming.get()) synchronized(frames) {
                            frames += img.timestamp
                            got = MtkImgsensorElf.Size(img.width, img.height)
                            levels = levels(img, white)
                            if (flat) flat = levels?.let { it.max - it.min < 4 } ?: true
                            // Repeated, the last one counts: a dim room gives 10 frames a second, and exposure takes a while.
                            if (still && frames.size >= wanted || !still && frames.size % VIEW_FRAME == 0)
                                view(img)?.let { (v, b) -> view = v; block = b }
                            if (unlisted) filled = filled(img)
                            // A stream's exposure needs a few frames to settle.
                            if (onPicture != null && (still || frames.size == PICTURE_FRAME)) copy = copyOf(img, copy)
                            if (frames.size >= wanted) done.countDown()
                        }
                    } catch (e: RuntimeException) {
                        // On this thread an exception would end the whole app.
                        Log.w(TAG, "frame not readable", e)
                    } finally {
                        img.close()
                    }
                }
            }, handler)
            val modeValues = HashMap<String, String>()
            val told = java.util.concurrent.atomic.AtomicReference<Told>()
            var settled = 0
            val resultCallback = object : CameraCaptureSession.CaptureCallback() {
                private var lost = 0
                // The HAL gave up on every photo: no picture will come.
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: android.hardware.camera2.CaptureFailure) {
                    if (still || route.live) photo += "photo failed, reason ${failure.reason}"
                    if (still && ++lost >= wanted) done.countDown()
                }
                override fun onCaptureBufferLost(s: CameraCaptureSession, r: CaptureRequest, target: android.view.Surface, frame: Long) {
                    if (still || route.live) photo += if (target == reader.surface) "RAW buffer lost" else "another buffer lost"
                }
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    lastResult.set(result)
                    if (still || route.live) photo += "photo result came"
                    val black = runCatching { result.get(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)?.average()?.toFloat() }.getOrNull()
                        ?: chars.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.getOffsetForIndex(0, 0)?.toFloat()
                    val top = runCatching { result.get(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL) }.getOrNull() ?: white
                    if (black != null && top != Int.MAX_VALUE) told.set(Told(black, top))
                    for (k in keysOf(result, chars)) if (k.name == ACTIVE_LENS || k.name == ReportedSettings.APERTURE || MODE_RESULT.containsMatchIn(k.name)) {
                        val v = valueText(result, k) ?: continue
                        synchronized(modeValues) { modeValues[k.name] = v }
                        if (k.name == SENSOR_MODE) settled = if (v == normalMode) settled + 1 else 0
                    }
                    // Its picture has been measured too, so a crop or other pixels in the same mode are still seen.
                    if (!still && settled >= VIEW_FRAME && synchronized(frames) { frames.size >= VIEW_FRAME }) done.countDown()
                }
            }
            val ae = CountDownLatch(1)
            val metered = java.util.concurrent.atomic.AtomicReference<TotalCaptureResult>()
            val settle = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    metered.set(result)
                    // A photo somebody looks at must be sharp too, not only bright enough.
                    val sharp = onPicture == null || result.get(CaptureResult.CONTROL_AF_MODE).let { it == null || it == CaptureResult.CONTROL_AF_MODE_OFF } ||
                        result.get(CaptureResult.CONTROL_AF_STATE) in listOf(CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED, CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED)
                    if (sharp && result.get(CaptureResult.CONTROL_AE_STATE) in listOf(CaptureResult.CONTROL_AE_STATE_CONVERGED,
                            CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED)) ae.countDown()
                }
            }
            val configured = CountDownLatch(1)
            val idle = java.util.concurrent.atomic.AtomicReference<CountDownLatch>()
            var configError: String? = null
            val keyChars = if (physical == null) chars else manager.getCameraCharacteristics(open)
            val (sessionParams, sessionReport) = VendorKeyApply.buildSessionParameters(cam,
                // The frame rate belongs to the session: a 10 fps mode in a session made for 30 never gives a picture (Xiaomi 15 ultra-wide).
                if (route.slowFps == 0) profile else profile.copy(rawPreviewFps = route.slowFps), keyChars, { Log.d(TAG, it) }, template)
            val builder = cam.createCaptureRequest(template)
            builder.addTarget(reader.surface)
            // Android refuses a maximum-resolution photo that also goes to an ordinary stream.
            if (!route.maxRes && (route.video || side != null && !route.beside && !route.live)) builder.addTarget(side!!.surface)
            if (route.shared) builder.addTarget(side!!.surface)
            for ((extra, r) in extras) if (extra.filled) builder.addTarget(r.surface)
            if (route.jpegShot) builder.addTarget(jpeg!!.surface)
            // Samsung takes its JPEG and thumbnail in one photo.
            for (r in listOfNotNull(fullJpeg, thumbnail)) builder.addTarget(r.surface)
            val slow = if (route.slowFps == 0) null else chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?.filter { it.upper == route.slowFps }?.maxByOrNull { it.lower }
            (slow ?: fpsRange(chars, fps))?.let { builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            val start = if (zoom > 1f) profile.copy(entries = profile.entries.filterNot { it.name == ZOOM }) else profile
            val report = VendorKeyApply.applyRequestKeys(builder, start, keyChars, null) { Log.d(TAG, it) }
            check(route.keys.isEmpty() || report.applied.isNotEmpty() ||
                sessionReport.applied.any { it != CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE.name }) { NOT_TAKEN }
            fun output(r: ImageReader, mark: Int) = if (route.marks) SamsungOutput.of(r.surface, mark) else OutputConfiguration(r.surface)
            val listed = listOfNotNull(output(reader, SamsungOutput.PICTURE).also {
                if (route.useCase != 0L && Build.VERSION.SDK_INT >= 33) it.streamUseCase = route.useCase
                if (route.maxRes && Build.VERSION.SDK_INT >= 31) it.addSensorPixelModeUsed(CaptureRequest.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
            }, side?.let { output(it, SamsungOutput.PREVIEW) }, jpeg?.let { output(it, SamsungOutput.PICTURE) },
                readable?.let { output(it, SamsungOutput.PREVIEW) }, fullJpeg?.let { output(it, SamsungOutput.PICTURE) },
                fullYuv?.let { output(it, SamsungOutput.PICTURE) }, thumbnail?.let { output(it, SamsungOutput.THUMBNAIL) }) + extras.map { OutputConfiguration(it.second.surface) }
            // The other apps' own order: rawr names its normal RAW first, Unspektrawesome its preview last.
            val outputs = if (route.rawBeside) listed.reversed() else if (route.shared) listed.filterIndexed { i, _ -> i != 1 } + listed[1] else listed
            if (physical != null) outputs.forEach { it.setPhysicalCameraId(physical) }
            val config = SessionConfiguration(profile.operatingMode, outputs,
                Executor { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; configured.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { configError = REFUSED; configured.countDown() }
                    override fun onReady(s: CameraCaptureSession) { idle.get()?.countDown() }
                })
            sessionParams?.let(config::setSessionParameters)
            try { cam.createCaptureSession(config) } catch (e: IllegalArgumentException) { Log.i(TAG, "session: $e"); throw IllegalStateException(REFUSED) }
            if (!configured.await(OPEN_S, TimeUnit.SECONDS)) throw IllegalStateException("session timed out")
            val s = session ?: throw IllegalStateException(configError ?: REFUSED)
            // Single shots right after opening are nearly black (Motorola Signature 36 MP): let the exposure settle first.
            if (route.beside || route.video && still) {
                val preview = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(side!!.surface); readable?.let { addTarget(it.surface) } }
                slow?.let { preview.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                if (route.previewKeys) VendorKeyApply.applyRequestKeys(preview, start, keyChars, null) { Log.d(TAG, it) }
                s.setRepeatingRequest(preview.build(), settle, handler)
                ae.await(if (onPicture == null) SETTLE_MS else FOCUS_MS, TimeUnit.MILLISECONDS)
            }
            if (warming.get()) {
                // Taken first thing after opening, the photo was burnt out (POCO X8 Pro 50 MP).
                val run = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(reader.surface) }
                fpsRange(chars, fps)?.let { run.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
                VendorKeyApply.applyRequestKeys(run, start, keyChars, null) { Log.d(TAG, it) }
                s.setRepeatingRequest(run.build(), settle, handler)
                val ready = ae.await(FOCUS_MS, TimeUnit.MILLISECONDS)
                Log.i(TAG, "exposure ${if (ready) "ready" else "not reported ready"}: ${metered.get()?.get(CaptureResult.SENSOR_EXPOSURE_TIME)} ns, ISO ${metered.get()?.get(CaptureResult.SENSOR_SENSITIVITY)}")
                val empty = CountDownLatch(1)
                idle.set(empty)
                s.stopRepeating()
                // Late pictures of the stream must not be taken for the photo.
                empty.await(2, TimeUnit.SECONDS)
                Thread.sleep(200)
                warming.set(false)
            }
            if (route.live) Thread.sleep(500) // the author's start delay
            // Both apps that get these photos set the exposure themselves.
            if (route.slowFps > 0) {
                val seen = metered.get()
                val ns = seen?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 33_333_333L
                builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                builder.set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns)
                builder.set(CaptureRequest.SENSOR_SENSITIVITY, seen?.get(CaptureResult.SENSOR_SENSITIVITY) ?: 400)
                builder.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(ns, 1_000_000_000L / route.slowFps))
            }
            if (still) repeat(wanted) { n ->
                // vivo's camera numbers every photo; without the ids a full-size one can take the service down.
                if (route.vivoGate) VendorKeyApply.applyRequestKeys(builder, VivoCameraGate.stillKeys(System.currentTimeMillis() + n), keyChars, null) { Log.d(TAG, it) }
                s.capture(builder.build(), resultCallback, handler)
            }
            else s.setRepeatingRequest(builder.build(), resultCallback, handler)
            if (zoom > 1f && !still && Build.VERSION.SDK_INT >= 30) {
                done.await(ZOOM_AFTER_MS, TimeUnit.MILLISECONDS)
                builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom)
                s.setRepeatingRequest(builder.build(), resultCallback, handler)
            }
            if (still) done.await(if (route.patience > 0) route.patience.toLong() else FRAME_S, TimeUnit.SECONDS) else done.await(if (route.shared) 4 * STREAM_MS else if (route.live) 2 * STREAM_MS else STREAM_MS, TimeUnit.MILLISECONDS)
            runCatching { s.stopRepeating() }
            // The result of a photo can come after its picture.
            if (still) Thread.sleep(150)
            // A Xiaomi 14 Ultra's 50 MP photo came long before it: without it brightness levels and colours are guesses.
            val late = android.os.SystemClock.elapsedRealtime() + RESULT_MS
            while (still && lastResult.get() == null && synchronized(frames) { frames.isNotEmpty() } && android.os.SystemClock.elapsedRealtime() < late) Thread.sleep(20)
            val picture = synchronized(frames) { copy }
            if (onPicture != null && picture != null) onPicture(Picture(picture.pixels, picture.stride, picture.width, picture.height, chars, lastResult.get(),
                synchronized(frames) { levels }, told.get(), white.takeIf { it != Int.MAX_VALUE }))
            return synchronized(frames) { Capture(got, frames.size, flat && frames.isNotEmpty(), measuredFps(frames.toList()),
                synchronized(modeValues) { HashMap(modeValues) }, levels, view, block, filled, told.get(),
                if ((still || route.live) && side != null) " (preview images ${previews.get()}; ${photo.distinct().joinToString().ifEmpty { "nothing at all from the photo" }})" else "") }
        } finally {
            runCatching { session?.close() }
            closeReaders(handler, reader, side, jpeg, readable, thumbnail, fullJpeg, fullYuv, *extras.map { it.second }.toTypedArray())
        }
    }

    /**
     * Closes readers on the thread that reads their images. Closing frees the pixels at once: from another
     * thread that can happen in the middle of a read, which kills the app with no Java exception.
     */
    internal fun closeReaders(handler: Handler, vararg readers: ImageReader?) {
        val closed = CountDownLatch(1)
        val close = Runnable { readers.forEach { r -> runCatching { r?.setOnImageAvailableListener(null, null); r?.close() } }; closed.countDown() }
        if (handler.post(close)) closed.await(5, TimeUnit.SECONDS) else close.run()
    }

    /** One RAW frame with 16-bit codes, little-endian. */
    private class Copy(val pixels: java.nio.ByteBuffer, val stride: Int, val width: Int, val height: Int)

    class Picture(val pixels: java.nio.ByteBuffer, val stride: Int, val width: Int, val height: Int, val chars: CameraCharacteristics,
                  val result: TotalCaptureResult?, private val levels: Levels?, private val told: Told?, private val listedWhite: Int?) {
        /** Black and white of these very codes: the same corrections a found lens gets. */
        val range: Told get() = rangeOf(levels, told ?: (listedWhite ?: 1023).let { Told(it / 16f, it) })
    }

    /** Null when the phone has no memory for it. [old] is written over when it fits. */
    private fun copyOf(img: android.media.Image, old: Copy?): Copy? = try {
        val plane = img.planes[0]; val from = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        val packed = img.format == ImageFormat.RAW10
        val stride = if (packed) img.width * 2 else plane.rowStride
        val size = if (packed) stride * img.height else from.limit()
        val to = (old?.pixels?.takeIf { it.capacity() >= size } ?: java.nio.ByteBuffer.allocateDirect(size)).apply { clear(); order(ByteOrder.LITTLE_ENDIAN) }
        if (packed) for (y in 0 until img.height) for (x in 0 until img.width) to.putShort(y * stride + x * 2, code(from, plane.rowStride, true, x, y).toShort())
        else { from.rewind(); to.put(from) }
        to.clear()
        Copy(to, stride, img.width, img.height)
    } catch (e: OutOfMemoryError) { Log.w(TAG, "no memory for a picture", e); null }

    /** Median frame interval, ignoring the first frames (pipeline start-up). */
    internal fun measuredFps(stamps: List<Long>): Float {
        val d = stamps.sorted().drop(2).zipWithNext { a, b -> b - a }.filter { it > 0 }.sorted()
        return if (d.size < 3) 0f else 1e9f / d[d.size / 2]
    }

    private fun fpsRange(chars: CameraCharacteristics, fps: Int): Range<Int>? {
        val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: return null
        if (fps <= 30) return null
        return ranges.filter { it.upper <= fps }.maxWithOrNull(compareBy<Range<Int>>({ it.upper }, { it.lower }))
    }

    /** Samples whole 2x2 cells over the frame; null when the buffer is not plain 16-bit. All codes equal = no picture. */
    private fun levels(img: android.media.Image, white: Int): Levels? {
        val plane = img.planes.firstOrNull() ?: return null
        val b = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        val packed = img.format == ImageFormat.RAW10
        var min = Int.MAX_VALUE; var max = Int.MIN_VALUE; var above = 0; var n = 0; var bits = 0; var first = -1
        for (gy in 1..31) for (gx in 1..31) for (cell in 0..3) {
            val y = (img.height * gy / 32) + cell / 2; val x = (img.width * gx / 32) + cell % 2
            if (y * plane.rowStride + (if (packed) x / 4 * 5 + 4 else x * 2 + 1) >= b.limit()) continue
            val v = code(b, plane.rowStride, packed, x, y)
            min = minOf(min, v); max = maxOf(max, v); n++
            if (v > white) above++
            if (first < 0) first = v
            bits = bits or (v xor first)
        }
        return if (n == 0) null else Levels(min, max, above.toFloat() / n, if (bits == 0) 1 else bits.takeLowestOneBit())
    }

    /**
     * Pure: which parts of a big buffer hold pixels. A HAL that puts a small frame into it leaves zeros behind: the
     * frame sits in the first quarter of the rows, or in the top left corner. [zero] = share of zeros per eighth
     * (four bands from top to bottom, left and right half). [columns] = share of zeros in each of 16
     * neighbouring columns.
     */
    internal fun layout(zero: List<Float>, columns: List<Float>? = null): String {
        val full = zero.map { it < 0.5f }
        val written = columns?.count { it < 0.5f } ?: 0
        return when {
            // Galaxy S24 Ultra, 200 MP: columns 8-15 of every 16 are zeros, over the whole frame.
            columns != null && written > 0 && columns.any { it >= 0.95f } -> "$PARTLY $written of every ${columns.size} columns filled"
            full.all { it } -> "buffer full"
            full[0] && full[1] && full.drop(2).none { it } -> "$PARTLY the first quarter of the rows filled"
            full[0] && !full[1] && full[2] && full.drop(3).none { it } -> "$PARTLY the top left corner filled"
            // Nothing at all in one part, not merely dark pixels.
            // Any part may be the empty one: a front camera can leave the other side free.
            full.any { it } && zero.any { it >= 0.95f } -> "$PARTLY ${full.count { it }} of 8 parts filled"
            else -> "zeros per part " + zero.joinToString("/") { "${Math.round(it * 100)}%" }
        }
    }

    /** What is missing in a saved picture, null when it is filled to the end. */
    internal fun partly(p: Picture): String? = filled(p.pixels, p.stride, p.width, p.height).takeIf { it.startsWith(PARTLY) }

    internal fun filled(img: android.media.Image): String? {
        val packed = img.format == ImageFormat.RAW10
        val plane = img.planes.firstOrNull()?.takeIf { packed || it.pixelStride == 2 } ?: return null
        return filled(plane.buffer, plane.rowStride, img.width, img.height, packed)
    }

    /** Pure: [filled] of any 16-bit or [packed] 10-bit frame. */
    internal fun filled(pixels: java.nio.ByteBuffer, stride: Int, width: Int, height: Int, packed: Boolean = false): String {
        val b = pixels.duplicate().order(ByteOrder.nativeOrder())
        fun inside(x: Int, y: Int) = y * stride + (if (packed) x / 4 * 5 + 4 else x * 2 + 1) < b.limit()
        val parts = List(8) { part ->
            var zero = 0; var n = 0
            for (r in 1..15) for (k in 1..31) {
                val y = height / 4 * (part / 2) + height / 4 * r / 16
                val x = width / 2 * (part % 2) + width / 2 * k / 32
                if (!inside(x, y)) continue
                n++; if (code(b, stride, packed, x, y) == 0) zero++
            }
            if (n == 0) 1f else zero.toFloat() / n
        }
        // Neighbouring columns, only where the frame is filled at all: the top left part always is.
        val zeros = IntArray(16); var rows = 0
        for (r in 1..15) for (k in 0..7) {
            val x0 = width / 16 * k / 16 * 16; val y = height / 4 * r / 16
            if (x0 + 15 >= width || !inside(x0 + 15, y)) continue
            rows++
            for (n in 0..15) if (code(b, stride, packed, x0 + n, y) == 0) zeros[n]++
        }
        return layout(parts, if (rows == 0) null else zeros.map { it.toFloat() / rows })
    }

    private fun code(b: java.nio.ByteBuffer, row: Int, packed: Boolean, x: Int, y: Int): Int {
        if (!packed) return b.getShort(y * row + x * 2).toInt() and 0xffff
        val o = y * row + x / 4 * 5
        return (b.get(o + x % 4).toInt() and 0xff shl 2) or (b.get(o + 4).toInt() and 0xff shr (x % 4 * 2) and 3)
    }

    /** A 24x24 patch from each block: whole colour cells of every known filter, so the filter and most noise cancel out. */
    internal fun view(img: android.media.Image): Pair<View, Int>? =
        img.planes.firstOrNull()?.let { view(it.buffer, it.rowStride, img.width, img.height, img.format == ImageFormat.RAW10) }

    /** Pure: [view] of any 16-bit or [packed] 10-bit frame. */
    internal fun view(pixels: java.nio.ByteBuffer, stride: Int, width: Int, height: Int, packed: Boolean = false): Pair<View, Int>? {
        val b = pixels.duplicate().order(ByteOrder.nativeOrder())
        val cw = width / View.W; val ch = height / View.H
        val side = if (cw >= 24 && ch >= 24) 24 else minOf(cw, ch) and 1.inv()
        val lineBytes = if (packed) width / 4 * 5 else width * 2
        if (side < 8 || (height - 1) * stride + lineBytes > b.limit()) return null
        val phase = LongArray(24 * 24)
        val view = View(FloatArray(View.W * View.H) { n ->
            val x0 = (n % View.W * cw) and 1.inv(); val y0 = (n / View.W * ch) and 1.inv()
            var sum = 0L
            for (y in y0 until y0 + side) for (x in x0 until x0 + side) {
                val v = code(b, stride, packed, x, y)
                sum += v; phase[y % 24 * 24 + x % 24] += v.toLong()
            }
            sum.toFloat() / (side * side)
        })
        val patches = View.W * View.H
        return view to if (side == 24) blockOf(DoubleArray(phase.size) { phase[it].toDouble() / patches }) else 0
    }

    /** Same-colour block size of a live frame ([blockOf]); 0 = unclear. */
    internal fun blockIn(img: android.media.Image): Int = view(img)?.second ?: 0

    /**
     * The keys of [result]. Android reads every value to list them and throws an Error on a broken one, which would end
     * the app: the vivo X200 Ultra reports a range with lower > upper in its 120 fps mode. Then the camera's own list is used.
     */
    internal fun keysOf(result: CaptureResult, chars: CameraCharacteristics): List<CaptureResult.Key<*>> = runCatching { result.keys }.getOrElse {
        Log.w(TAG, "result keys not readable: ${it.cause?.cause ?: it}")
        (runCatching { chars.availableCaptureResultKeys }.getOrNull().orEmpty() + CaptureResult.Key(SENSOR_MODE, Int::class.javaObjectType) +
            CaptureResult.Key(ACTIVE_LENS, String::class.java)).distinctBy { it.name }
    }

    internal fun valueText(result: CaptureResult, key: CaptureResult.Key<*>): String? = when (val v = runCatching { result.get(key) }.getOrNull()) {
        null -> null
        is IntArray -> v.joinToString(",")
        is ByteArray -> v.joinToString(",")
        is LongArray -> v.joinToString(",")
        is Number, is Boolean, is String -> v.toString()
        else -> null
    }

    /** Short switcher tag (max [VirtualLens.MAX_TAG]) from what made the mode a candidate. */
    internal fun tagOf(a: Attempt): String {
        val c = a.candidate
        val mp = Math.round(a.size.width.toLong() * a.size.height / 1e6)
        return when {
            c.feature != null -> c.feature.replace("-bit", "").replace("low noise", "LN")
            c.why.contains("maybe") -> "MODE ${c.index}"
            c.why.contains("guessed") -> "${mp}MP"
            c.why.contains("centre crop") -> "ISZ"
            c.why.contains("DCG") -> "DCG"
            c.fps >= 50 && !c.why.contains("not offered") && !c.why.contains("vendor") -> "${c.fps}FPS"
            c.fps >= 50 -> "${mp}MP${c.fps}"
            else -> "${mp}MP"
        }.take(VirtualLens.MAX_TAG)
    }

    /** The measured zoom names a lens better than what was asked for. */
    fun tagOf(o: Outcome): String {
        if (o.crop > 1) return "ISZ ${o.crop}x"
        if (likelyZoom(o)) return "ISZ ${o.block}x?"
        val tag = tagOf(o.attempt)
        // The table's frame rate is what the mode can do; 14 Ultra runs its 60 fps modes at 30.
        return if (tag.endsWith("FPS") && o.fps < o.attempt.candidate.fps * 0.85f) "MODE ${o.attempt.candidate.index}" else tag
    }

    /** Unbinned pixels in a frame of the binned size can only cover the centre; the picture itself did not prove it. */
    internal fun likelyZoom(o: Outcome): Boolean = o.crop == 0 && o.block > 1 && !o.attempt.unlistedSize && !isPhoto(o.attempt)

    /** Taken as a photo of its own: too big for a live view, or beside another stream. */
    internal fun isPhoto(a: Attempt): Boolean = (!a.route.maxRes || a.route.beside || a.route.video) &&
        (a.route.beside || a.route.video || a.size.width.toLong() * a.size.height >= STILL_ONLY_PIXELS)

    /**
     * Pure: a [photo] somebody looks at, with no preview beside it: its own RAW stream runs until exposure and focus are ready.
     * Only a size the phone lists itself; an unlisted one may not survive running.
     */
    internal fun warmsUpAlone(photo: Boolean, beside: Boolean, unlisted: Boolean, route: RootSensorScan.Route): Boolean =
        photo && !beside && !unlisted && !route.maxRes && !route.live && !route.vivoGate && route.slowFps == 0

    /** RawLens can use this route: a stream use case only on photos so far, Samsung's marks and maximum resolution beside a video not at all yet. */
    internal fun usable(a: Attempt): Boolean = a.route.size == null && !(a.route.maxRes && a.route.video) && !a.route.marks && !a.route.previewKeys && !a.route.shared && a.route.extras.isEmpty() && if (isPhoto(a)) !onlyFaster(a) else a.route.useCase == 0L && !a.route.vivoGate

    /** A 60 fps mode beside a video stream: as a photo it is only a smaller picture. */
    private fun onlyFaster(a: Attempt) = a.route.video && a.candidate.fps >= 48 && a.size.width.toLong() * a.size.height < STILL_ONLY_PIXELS

    /** RawLens can use what was found: a photo shows what the viewfinder shows, and its colour blocks can be remosaiced (4x4 only in photos). */
    fun usable(o: Outcome): Boolean = usable(o.attempt) && !o.crashedAfter && !stopped(o) && (o.block <= 2 || o.block == 4 && isPhoto(o.attempt)) && !(isPhoto(o.attempt) && o.crop > 1)

    /** How RawLens takes the found picture, the same way the probe did; null = keys and size are enough. */
    internal fun recipeOf(o: Outcome): LensRecipe? = pictureOf(o).let {
        if (o.company) (it ?: LensRecipe()).copy(companion = LensStream(640, 480, 0L, ImageFormat.YUV_420_888)) else it
    }.let { r -> o.attempt.route.callerPackage?.let { (r ?: LensRecipe()).copy(callerPackage = it) } ?: r }

    /** Pure: the full sizes nothing reached, a few ways each, to ask for again as [name]. What crashed before is left out. */
    fun asCaller(name: String, attempts: List<Attempt>, outcomes: List<Outcome>): List<Attempt> {
        val reached = outcomes.filter { it.verdict == Verdict.WORKS && usable(it) }.map { it.attempt.slot }.toSet()
        val crashed = outcomes.filter { it.note.startsWith(CRASHED) || it.crashedAfter }.map { it.attempt.label }.toSet()
        return attempts.filter { it.unlistedSize && !it.route.video && isPhoto(it) && it.slot !in reached && "${it.slot}/live" !in reached && it.label !in crashed }
            .groupBy { it.slot }.values.flatMap { ways -> ways.distinctBy { listOf(it.route.beside, it.route.live, it.route.keys.isEmpty()) }.take(4) }
            .take(12).map { it.copy(route = it.route.copy(text = "${it.route.text} as $name", callerPackage = name)) }
    }

    private fun pictureOf(o: Outcome): LensRecipe? {
        val a = o.attempt; val route = a.route
        if (!isPhoto(a)) return if (o.block == 2) LensRecipe(quad = true, quadCheck = true) else null
        val profile = profileOf(a)
        // A vendor session of its own: the normal RAW runs in it as the preview. RawLens's viewfinder cannot share it, because
        // the 14 Ultra's main camera packs its rows differently there.
        val own = route.rawBeside && route.operatingMode != 0
        return LensRecipe(photo = LensPhoto(a.size.width, a.size.height, separateSession = own || !route.rawBeside, buffers = 2, block = maxOf(1, o.block),
            format = if (route.raw10) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR, vivoStill = false, vivoIds = route.vivoGate,
            // The preview gets these keys too and must stay in the normal pixel mode.
            stillEntries = profile.entries.filterNot { route.maxRes && it.name == "android.sensor.pixelMode" }, maxResolution = route.maxRes,
            useCase = route.useCase, sessionMode = route.operatingMode, binnedGuard = o.block <= 1, holdFocus = true,
            preview = when {
                route.video -> LensStream(1920, 1080, 0L, videoEncode = true)
                own -> LensStream(a.size.width / 2, a.size.height / 2, 0L, ImageFormat.RAW_SENSOR)
                route.rawBeside -> null
                route.beside -> LensStream(640, 480, 0L, ImageFormat.YUV_420_888)
                else -> null
            }, settleMs = if (route.rawBeside && !own) 0L else if (route.video || route.beside) SETTLE_MS else if (route.live) 500L else 0L,
            leadFrame = !route.video && !route.beside && !route.live, leadFrames = if (route.live) 4 else 0,
            idleStream = if (route.live) LensStream(1440, 1080, 0L, ImageFormat.YUV_420_888) else null,
            cpuUsage = !a.unlistedSize || route.live || route.maxRes, vendorUsage = a.unlistedSize && !route.raw10 && !route.maxRes, onLogicalRequest = true,
            // The rate belongs to the way that worked; without it the lens would not work in RawLens (Xiaomi 15 ultra-wide).
            minFrameNs = if (route.slowFps > 0 && !route.rawBeside) 1_000_000_000L / route.slowFps else 0L,
            // The preview as it ran when the photo came.
            plainPreview = (route.beside || route.video) && !route.previewKeys,
            levels = photoLevels(o.levels, o.told)))
    }

    fun zoomOf(o: Outcome, focalMm: Int): String =
        if (focalMm > 0) "${focalMm * if (likelyZoom(o)) o.block else maxOf(1, o.crop)}mm".take(VirtualLens.MAX_ZOOM) else ""

    /** Pure: the lens's place in the list goes into its name, so a photo file and a lens in RawLens can be matched. */
    fun numbered(tag: String, number: Int): String = " $number".let { tag.take(VirtualLens.MAX_TAG - it.length).trimEnd() + it }

    /** Pure: worth a look as a photo, but no lens: big frames that were not really full, and pictures by a way RawLens does not know yet. */
    fun doubtful(outcomes: List<Outcome>): List<Outcome> = outcomes.filter { it.frames > 0 && if (it.verdict == Verdict.FAILED) it.attempt.unlistedSize && it.note.startsWith("not a real") else it.attempt.route.marks || it.attempt.route.shared || it.verdict == Verdict.WORKS && it.attempt.route.size != null }
        .distinctBy { "${it.attempt.cameraId} ${it.attempt.size}" }.take(8)

    /** Saves [o] as a virtual lens on its camera: vendor keys + RAW size, or its [recipeOf]. Returns the lens. */
    fun addLens(context: Context, o: Outcome, tag: String = tagOf(o), focalMm: Int = 0): VirtualLens {
        val a = o.attempt
        val id = "found-${a.cameraId.replace('/', '_')}-${a.candidate.index}-${Integer.toHexString(a.route.text.hashCode())}"
        val lens = VirtualLens(id, a.cameraId, zoomOf(o, focalMm), tag.take(VirtualLens.MAX_TAG),
            "Found by sensor scan: ${a.candidate.modeText} (${a.candidate.label}). ${o.note}".take(VirtualLens.MAX_DESCRIPTION))
        val recipe = recipeOf(o)
        if (recipe?.photo != null) {
            // The keys belong to the photo; the viewfinder stays the camera's normal one.
            VirtualLensStore(context).save(lens, recipe)
            // The viewfinder RAW shares the session, so it keeps the slow frame rate too.
            if (a.route.rawBeside && a.route.slowFps > 0) VendorKeyStore(context).save(lens.settingsKey, VendorKeyProfile(rawPreviewFps = a.route.slowFps))
            return lens
        }
        VendorKeyStore(context).save(lens.settingsKey, profileOf(a))
        val sizes = RawSizePreferenceStore(context)
        val text = "${a.size.width}x${a.size.height}"
        if (a.unlistedSize) sizes.setCustomReaderSize(lens.settingsKey, text) else sizes.set(lens.settingsKey, text)
        levelsFor(o.levels, o.told)?.let { DngMetadataOverrideStore(context).save(lens.settingsKey, DngMetadataOverrides(blackLevels = List(4) { _ -> it.black.toDouble() }, whiteLevel = it.white.toDouble())) }
        if (a.route.raw10) RawFormatPreferenceStore(context).set(lens.settingsKey, "RAW10")
        VirtualLensStore(context).save(lens, recipe)
        return lens
    }
}
