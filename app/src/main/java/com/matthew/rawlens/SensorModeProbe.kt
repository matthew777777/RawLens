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
    private const val ZOOM_AFTER_MS = 300L
    private const val OPEN_S = 4L
    private const val FRAME_S = 6L
    private const val ZOOM = "android.control.zoomRatio"
    /** Frames before the picture is sampled: exposure has settled, and a zoom step has reached the sensor. */
    private const val VIEW_FRAME = 8
    private const val SETTLE_MS = 1200L
    private const val STILLS = 4
    /** The sensor mode Qualcomm really ran, in every result of recent phones, also without root. */
    private const val SENSOR_MODE = "com.qti.sensorbps.mode_index"
    /** Result keys that report the sensor mode; values equal to the mode index are proof. */
    private val MODE_RESULT = Regex("mode_index|DCGMode|in_sensor_crop|seamlessMode|sensor_?mode|current_mode|sensorscenario|insensorzoom|vhdrResult|enableLofic", RegexOption.IGNORE_CASE)

    data class Attempt(val candidate: RootSensorScan.Candidate, val route: RootSensorScan.Route,
                       val cameraId: String, val size: MtkImgsensorElf.Size, val unlistedSize: Boolean) {
        val label: String get() = "${candidate.source} ${candidate.modeText} (${candidate.label}) · ${route.text}"
        /** Routes with the same slot reach the same mode: one lens is enough. */
        val slot: String get() = "$cameraId/${candidate.group ?: "${candidate.index}/${candidate.size ?: size}/${candidate.feature.orEmpty()}"}${if (route.live) "/live" else ""}"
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
                       val company: Boolean = false)

    /** Baseline of one camera with no vendor keys: what "nothing changed" looks like. */
    data class Baseline(val fps: Float, val modeValues: Map<String, String>, val levels: Levels? = null, val view: View? = null, val block: Int = 0,
                        /** The RAW stream only runs beside a preview (POCO F7 ultra-wide). */ val company: Boolean = false)

    /** How a camera can be opened, and what it delivers there without any keys. */
    data class Reach(val cameraId: String, val baseline: Baseline?, val error: String?,
                     /** Another way in that needs a preview beside the RAW: a Xiaomi 15 fills its 50 MP photos only there. */ val photo: Reach? = null) {
        /** The camera id [a] is tried on. */
        fun idFor(a: Attempt): String = (photo?.takeIf { a.route.beside } ?: this).cameraId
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
            all.sortedWith(compareBy({ it.candidate.why == RootSensorScan.BLIND_WHY }, { order.indexOf(it.cameraId) }))
        }

    /** Pure: the verdict from what arrived. Kept apart from Camera2 so it is host-tested. */
    fun judge(a: Attempt, gotSize: MtkImgsensorElf.Size?, frames: Int, flat: Boolean, fps: Float,
              modeValues: Map<String, String>, baseline: Baseline?, levels: Levels? = null, crop: Int = 0,
              picture: Boolean = false, block: Int = 0, /** [layout] of an unlisted size. */ filled: String? = null): Pair<Verdict, String> {
        if (frames == 0 || gotSize == null) return Verdict.FAILED to "no frame arrived"
        if (gotSize != a.size) return Verdict.FAILED to "got $gotSize, not ${a.size}"
        if (flat) return Verdict.FAILED to "frame is flat (no picture)"
        if (a.unlistedSize && filled != null && filled.startsWith(PARTLY)) return Verdict.FAILED to "not a real ${a.size}: $filled"
        val own = a.route.keys.map { it.name }.toSet()
        val lens = modeValues[ACTIVE_LENS]; val normalLens = baseline?.modeValues?.get(ACTIVE_LENS)
        if (lens != null && normalLens != null && lens != normalLens) return Verdict.FAILED to "the phone changed to lens $lens instead"
        val ran = modeValues[SENSOR_MODE]; val normal = baseline?.modeValues?.get(SENSOR_MODE)
        if (ran != null && normal != null && SENSOR_MODE !in own) {
            if (ran != normal && (a.candidate.index < 0 || ran == "${a.candidate.index}"))
                return Verdict.WORKS to "the sensor runs mode $ran (normally $normal)" + if (crop > 1) ", ${crop}x sensor zoom" else ""
            if (ran != normal) return Verdict.UNCONFIRMED to "the sensor runs mode $ran, not ${a.candidate.index} (normally $normal)"
            if (crop <= 1 && block <= maxOf(1, baseline.block)) return Verdict.FAILED to "frames arrive but $STAYED $ran"
        }
        val proof = modeValues.filterKeys { it !in own && it != ACTIVE_LENS }.filter { (k, v) ->
            a.candidate.index >= 0 && v.split(',').lastOrNull()?.trim() == a.candidate.index.toString() && baseline?.modeValues?.get(k) != v
        }
        if (proof.isNotEmpty()) return Verdict.WORKS to "HAL reports ${proof.entries.first().let { "${it.key.substringAfterLast('.')}=${it.value}" }}"
        if (crop > 1) return Verdict.WORKS to "the picture shows only the centre: ${crop}x sensor zoom"
        if (block > 1 && baseline?.block == 1) return Verdict.WORKS to "pixels come in ${block}x$block colour blocks, normally binned"
        if (a.unlistedSize) return when {
            crop == 1 -> Verdict.WORKS to "unlisted ${a.size} shows the same scene as the normal picture"
            !picture -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives, but it is too dark or plain to check the picture"
            baseline?.view?.picture == true -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives, but the picture differs from the normal one (phone moved, or only part of it is filled)"
            else -> Verdict.UNCONFIRMED to "unlisted ${a.size} arrives with a picture, nothing to compare it with"
        }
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
        best(tried) ?: Reach(id, null, tried.first().error)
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

    /** False when the camera service was gone and had to come back: the last request killed it. */
    internal fun awaitCameras(manager: CameraManager, id: String? = null): Boolean {
        fun up() = runCatching { manager.cameraIdList.isNotEmpty() && (id == null || manager.getCameraCharacteristics(id).keys.isNotEmpty()) }.getOrDefault(false)
        if (up()) return true
        repeat(30) { Thread.sleep(500); if (up()) { Thread.sleep(1000); return false } }
        return false
    }

    /**
     * Pure: sizes that could restart the whole phone. A camera that hides its RAW has nothing checking a guessed size
     * before the driver gets it: a Galaxy M35 accepted 8160x6120 and went down each time, alone and beside a preview.
     * [restarts] = steps ("camera 0 8160x6120 ...") that did it on this phone before, with any probe version.
     */
    internal fun dangerous(a: Attempt, rawHidden: Boolean, samsung: Boolean, restarts: Set<String>): Boolean = a.unlistedSize &&
        (rawHidden && (samsung || restarts.isNotEmpty()) || restarts.any { it.startsWith("camera ${a.cameraId} ${a.size} ") })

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
            progress: (String) -> Unit): List<Outcome> = withCamera { link ->
        val manager = context.getSystemService(CameraManager::class.java)
        val memory = context.getSystemService(android.app.ActivityManager::class.java)
        val baselines = HashMap(known)
        val reached = HashMap<String, Boolean>(); val refused = HashSet<String>(); val deadly = HashSet<String>()
        val locked = ArrayList<Set<String>>()
        attempts.mapIndexedNotNull { i, a ->
            val session = listOf(a.cameraId, a.size, a.route.operatingMode, a.route.useCase, a.route.beside, a.route.video, a.route.raw10, a.route.live,
                a.route.keys.filter { it.scope == VendorKeyScope.SESSION }.map { it.name + it.value }.sorted()).joinToString()
            val done = reached[a.slot]
            if (locked.any { keys -> a.route.keys.map { it.name }.containsAll(keys) }) return@mapIndexedNotNull null
            if (session in refused || deadlyKey(manager, a) in deadly || done == true || done == false && !usable(a)) return@mapIndexedNotNull null
            progress("${i + 1}/${attempts.size} ${a.label}")
            val base = baselines.getOrPut(a.cameraId) { runCatching { baseline(manager, a.cameraId, link) }.getOrNull() }
            runCatching {
                val free = android.app.ActivityManager.MemoryInfo().also(memory::getMemoryInfo).availMem
                check(a.size.width.toLong() * a.size.height * 2 * 3 < free) { "not enough free memory for ${a.size}" }
                attempt(manager, a, base, link) { baselines[a.cameraId] = it }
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
                          val modeValues: Map<String, String>, val levels: Levels?, val view: View?, val block: Int, val filled: String? = null)

    /** The RAW size to try on a camera that lists none, as RawLens does on Samsung (Galaxy M35); null when RAW is listed. */
    internal fun hiddenRaw(chars: CameraCharacteristics): Size? = runCatching {
        chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.takeIf { it.getOutputSizes(ImageFormat.RAW_SENSOR).isNullOrEmpty() }?.let { SamsungRawCompatibility.hiddenSize(chars, it) }
    }.getOrNull()

    /** The camera service only lets an unlisted RAW through to the phone's camera software with the vendor flag (RawReaderUsage). */
    internal const val HIDDEN_RAW_USAGE = RawSizePreferenceStore.VENDOR_READER_USAGE or android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN

    private fun baseline(manager: CameraManager, id: String, link: Link): Baseline? {
        val chars = manager.getCameraCharacteristics(openId(id, manager).let { it.second ?: it.first })
        val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return null
        val raw = map.getOutputSizes(ImageFormat.RAW_SENSOR)?.maxByOrNull { it.width.toLong() * it.height } ?: hiddenRaw(chars) ?: return null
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

    private fun attempt(manager: CameraManager, a: Attempt, known: Baseline?, link: Link, onBaseline: (Baseline) -> Unit): Outcome {
        val chars = manager.getCameraCharacteristics(openId(a.cameraId, manager).let { it.second ?: it.first })
        val still = !a.route.live && (a.route.beside || a.size.width.toLong() * a.size.height >= STILL_ONLY_PIXELS)
        val c = capture(manager, a.cameraId, chars, a.size, a.unlistedSize, profileOf(a), a.route, still, a.candidate.fps, link,
            known?.modeValues?.get(SENSOR_MODE).takeIf { a.route.zoom <= 1f }, company = known?.company == true)
        var base = known
        fun crop() = base?.view?.let { c.view?.cropOf(it, a.route.zoom.toInt()) } ?: 0
        val picture = c.view?.picture == true
        fun judged(crop: Int) = judge(a, c.size, c.frames, c.flat, c.fps, c.modeValues, base, c.levels, crop, picture, c.block, c.filled)
        var crop = crop()
        if (crop == 0 && picture && judged(0).first == Verdict.UNCONFIRMED) {
            // The phone was moved since the normal picture was taken: take a new one and compare again.
            runCatching { baseline(manager, a.cameraId, link) }.getOrNull()?.let { base = it; onBaseline(it); crop = crop() }
        }
        val (verdict, note) = judged(crop)
        val details = listOfNotNull(c.levels?.let { "codes ${it.min}..${it.max} in steps of ${it.step}" },
            c.block.takeIf { it > 0 }?.let { "colour blocks ${it}x$it" }, c.filled).joinToString(", ")
        val pixels = if (c.block > 1 && verdict != Verdict.FAILED) ". Pixels in ${c.block}x${c.block} colour blocks: needs a remosaic" else ""
        val seen = if (verdict == Verdict.FAILED || "codes" in note) "" else c.levels?.let { " [codes ${it.min}..${it.max}, steps of ${it.step}]" }.orEmpty()
        return Outcome(a, verdict, note + pixels + seen, c.frames, c.fps, c.modeValues, crop, c.block, details, company = known?.company == true)
    }

    fun profileOf(a: Attempt): VendorKeyProfile = VendorKeyProfile(a.route.keys +
        (if (a.route.zoom > 1f) listOf(VendorKeyEntry(ZOOM, VendorKeyType.FLOAT, VendorKeyScope.REQUEST, "${a.route.zoom}")) else emptyList()), a.route.operatingMode,
        a.candidate.fps.takeIf { a.size.width.toLong() * a.size.height < STILL_ONLY_PIXELS && it in setOf(48, 50, 60) } ?: 0)

    const val CRASHED = "this request crashed the phone's camera service (it restarted); not tried on similar cameras"
    private const val AFTER = ", but the camera service stopped right after it"
    private const val PARTLY = "only"
    private const val REFUSED = "session refused"
    private const val LICENSED = "the phone allows these keys only to licensed apps, other values not tried"
    internal fun needsLicence(message: String?) = message?.contains("authentication fails") == true
    private const val STAYED = "the sensor stayed in mode"
    private const val NOT_TAKEN = "this camera does not take the key"
    private const val ACTIVE_LENS = "android.logicalMultiCamera.activePhysicalId"

    private fun capture(manager: CameraManager, id: String, chars: CameraCharacteristics, size: MtkImgsensorElf.Size,
                        unlisted: Boolean, profile: VendorKeyProfile, route: RootSensorScan.Route, still: Boolean, fps: Int, link: Link,
                        /** The normal sensor mode: once the sensor has settled in it, nothing more is to be learned. */ normalMode: String? = null,
                        /** A preview runs along with a live RAW stream. */ company: Boolean = false): Capture {
        val zoom = route.zoom
        val (open, physical) = openId(id, manager)
        val handler = link.handler
        val cam = link.open(manager, open)
        // rawr reads OPPO's RAW10 photos through an ordinary CPU reader; the vendor flag is for unlisted RAW16.
        val usage = if (hiddenRaw(chars) != null) HIDDEN_RAW_USAGE else if (unlisted && !route.raw10 && !route.maxRes) RawSizePreferenceStore.VENDOR_READER_USAGE else android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN
        val template = if (still || route.live) CameraDevice.TEMPLATE_STILL_CAPTURE else CameraDevice.TEMPLATE_PREVIEW
        val reader = ImageReader.newInstance(size.width, size.height, if (route.raw10) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR, if (still) 2 else 3,
            if (route.live) usage or android.hardware.HardwareBuffer.USAGE_CPU_READ_OFTEN else usage)
        val side = when {
            route.video -> ImageReader.newInstance(1920, 1080, ImageFormat.PRIVATE, 4, android.hardware.HardwareBuffer.USAGE_VIDEO_ENCODE)
            route.beside -> ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
            route.live -> ImageReader.newInstance(1440, 1080, ImageFormat.YUV_420_888, 3)
            company && !still -> ImageReader.newInstance(640, 480, ImageFormat.YUV_420_888, 3)
            else -> null
        }
        var session: CameraCaptureSession? = null
        try {
            val frames = ArrayList<Long>()
            var got: MtkImgsensorElf.Size? = null
            var flat = true
            var levels: Levels? = null
            var view: View? = null
            var block = 0
            var filled: String? = null
            val white = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: Int.MAX_VALUE
            val wanted = when { !still -> Int.MAX_VALUE; route.beside -> 1; else -> STILLS }
            val done = CountDownLatch(1)
            side?.setOnImageAvailableListener({ r -> while (true) (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close() }, handler)
            reader.setOnImageAvailableListener({ r ->
                // Drain every image: acquireLatestImage would skip frames and halve the measured rate.
                while (true) {
                    val img = runCatching { r.acquireNextImage() }.getOrNull() ?: break
                    try {
                        synchronized(frames) {
                            frames += img.timestamp
                            got = MtkImgsensorElf.Size(img.width, img.height)
                            levels = levels(img, white)
                            if (flat) flat = levels?.let { it.max - it.min < 4 } ?: true
                            // Repeated, the last one counts: a dim room gives 10 frames a second, and exposure takes a while.
                            if (still && frames.size >= wanted || !still && frames.size % VIEW_FRAME == 0)
                                view(img)?.let { (v, b) -> view = v; block = b }
                            if (unlisted) filled = filled(img)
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
            var settled = 0
            val resultCallback = object : CameraCaptureSession.CaptureCallback() {
                private var lost = 0
                // The HAL gave up on every photo: no picture will come.
                override fun onCaptureFailed(s: CameraCaptureSession, r: CaptureRequest, failure: android.hardware.camera2.CaptureFailure) {
                    if (still && ++lost >= wanted) done.countDown()
                }
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    for (k in keysOf(result, chars)) if (k.name == ACTIVE_LENS || MODE_RESULT.containsMatchIn(k.name)) {
                        val v = valueText(result, k) ?: continue
                        synchronized(modeValues) { modeValues[k.name] = v }
                        if (k.name == SENSOR_MODE) settled = if (v == normalMode) settled + 1 else 0
                    }
                    // Its picture has been measured too, so a crop or other pixels in the same mode are still seen.
                    if (!still && settled >= VIEW_FRAME && synchronized(frames) { frames.size >= VIEW_FRAME }) done.countDown()
                }
            }
            val ae = CountDownLatch(1)
            val settle = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, result: TotalCaptureResult) {
                    if (result.get(CaptureResult.CONTROL_AE_STATE) in listOf(CaptureResult.CONTROL_AE_STATE_CONVERGED,
                            CaptureResult.CONTROL_AE_STATE_FLASH_REQUIRED)) ae.countDown()
                }
            }
            val configured = CountDownLatch(1)
            var configError: String? = null
            val keyChars = if (physical == null) chars else manager.getCameraCharacteristics(open)
            val (sessionParams, sessionReport) = VendorKeyApply.buildSessionParameters(cam, profile, keyChars, { Log.d(TAG, it) }, template)
            val builder = cam.createCaptureRequest(template)
            builder.addTarget(reader.surface)
            if (route.video || side != null && !route.beside && !route.live) builder.addTarget(side!!.surface)
            fpsRange(chars, fps)?.let { builder.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            val start = if (zoom > 1f) profile.copy(entries = profile.entries.filterNot { it.name == ZOOM }) else profile
            val report = VendorKeyApply.applyRequestKeys(builder, start, keyChars, null) { Log.d(TAG, it) }
            check(route.keys.isEmpty() || report.applied.isNotEmpty() || sessionReport.applied.isNotEmpty()) { NOT_TAKEN }
            val outputs = listOfNotNull(OutputConfiguration(reader.surface).also {
                if (route.useCase != 0L && Build.VERSION.SDK_INT >= 33) it.streamUseCase = route.useCase
                if (route.maxRes && Build.VERSION.SDK_INT >= 31) it.addSensorPixelModeUsed(CaptureRequest.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
            }, side?.let { OutputConfiguration(it.surface) })
            if (physical != null) outputs.forEach { it.setPhysicalCameraId(physical) }
            val config = SessionConfiguration(profile.operatingMode, outputs,
                Executor { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) { session = s; configured.countDown() }
                    override fun onConfigureFailed(s: CameraCaptureSession) { configError = REFUSED; configured.countDown() }
                })
            sessionParams?.let(config::setSessionParameters)
            try { cam.createCaptureSession(config) } catch (e: IllegalArgumentException) { Log.i(TAG, "session: $e"); throw IllegalStateException(REFUSED) }
            if (!configured.await(OPEN_S, TimeUnit.SECONDS)) throw IllegalStateException("session timed out")
            val s = session ?: throw IllegalStateException(configError ?: REFUSED)
            // Single shots right after opening are nearly black (Motorola Signature 36 MP): let the exposure settle first.
            if (route.beside || route.video && still) {
                val preview = cam.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply { addTarget(side!!.surface) }
                s.setRepeatingRequest(preview.build(), settle, handler)
                ae.await(SETTLE_MS, TimeUnit.MILLISECONDS)
            }
            if (route.live) Thread.sleep(500) // the author's start delay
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
            if (still) done.await(FRAME_S, TimeUnit.SECONDS) else done.await(if (route.live) 2 * STREAM_MS else STREAM_MS, TimeUnit.MILLISECONDS)
            runCatching { s.stopRepeating() }
            // The result of a photo can come after its picture.
            if (still) Thread.sleep(150)
            return synchronized(frames) { Capture(got, frames.size, flat && frames.isNotEmpty(), measuredFps(frames.toList()),
                synchronized(modeValues) { HashMap(modeValues) }, levels, view, block, filled) }
        } finally {
            runCatching { session?.close() }
            closeReaders(handler, reader, side)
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
     * (four bands from top to bottom, left and right half).
     */
    internal fun layout(zero: List<Float>): String {
        val full = zero.map { it < 0.5f }
        return when {
            full.all { it } -> "buffer full"
            full[0] && full[1] && full.drop(2).none { it } -> "$PARTLY the first quarter of the rows filled"
            full[0] && !full[1] && full[2] && full.drop(3).none { it } -> "$PARTLY the top left corner filled"
            // Nothing at all in one part, not merely dark pixels.
            full[0] && zero.any { it >= 0.95f } -> "$PARTLY ${full.count { it }} of 8 parts filled"
            else -> "zeros per part " + zero.joinToString("/") { "${Math.round(it * 100)}%" }
        }
    }

    private fun filled(img: android.media.Image): String? {
        val plane = img.planes.firstOrNull()?.takeIf { it.pixelStride == 2 } ?: return null
        val b = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        return layout(List(8) { part ->
            var zero = 0; var n = 0
            for (r in 1..15) for (k in 1..31) {
                val y = img.height / 4 * (part / 2) + img.height / 4 * r / 16
                val x = img.width / 2 * (part % 2) + img.width / 2 * k / 32
                if (y * plane.rowStride + x * 2 + 1 >= b.limit()) continue
                n++; if (code(b, plane.rowStride, false, x, y) == 0) zero++
            }
            if (n == 0) 1f else zero.toFloat() / n
        })
    }

    private fun code(b: java.nio.ByteBuffer, row: Int, packed: Boolean, x: Int, y: Int): Int {
        if (!packed) return b.getShort(y * row + x * 2).toInt() and 0xffff
        val o = y * row + x / 4 * 5
        return (b.get(o + x % 4).toInt() and 0xff shl 2) or (b.get(o + 4).toInt() and 0xff shr (x % 4 * 2) and 3)
    }

    /** A 24x24 patch from each block: whole colour cells of every known filter, so the filter and most noise cancel out. */
    private fun view(img: android.media.Image): Pair<View, Int>? {
        val plane = img.planes.firstOrNull() ?: return null
        val b = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        val packed = img.format == ImageFormat.RAW10
        val cw = img.width / View.W; val ch = img.height / View.H
        val side = if (cw >= 24 && ch >= 24) 24 else minOf(cw, ch) and 1.inv()
        val lineBytes = if (packed) img.width / 4 * 5 else img.width * 2
        if (side < 8 || (img.height - 1) * plane.rowStride + lineBytes > b.limit()) return null
        val phase = LongArray(24 * 24)
        val view = View(FloatArray(View.W * View.H) { n ->
            val x0 = (n % View.W * cw) and 1.inv(); val y0 = (n / View.W * ch) and 1.inv()
            var sum = 0L
            for (y in y0 until y0 + side) for (x in x0 until x0 + side) {
                val v = code(b, plane.rowStride, packed, x, y)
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

    private fun valueText(result: CaptureResult, key: CaptureResult.Key<*>): String? = when (val v = runCatching { result.get(key) }.getOrNull()) {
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
    internal fun isPhoto(a: Attempt): Boolean = !a.route.maxRes &&
        (a.route.beside || a.route.video || a.size.width.toLong() * a.size.height >= STILL_ONLY_PIXELS)

    /** RawLens can use this route: a stream use case only on photos so far. */
    internal fun usable(a: Attempt): Boolean = a.route.size == null && if (isPhoto(a)) !onlyFaster(a) else a.route.useCase == 0L && !a.route.vivoGate

    /** A 60 fps mode beside a video stream: as a photo it is only a smaller picture. */
    private fun onlyFaster(a: Attempt) = a.route.video && a.candidate.fps >= 48 && a.size.width.toLong() * a.size.height < STILL_ONLY_PIXELS

    /** RawLens can use what was found: a photo shows what the viewfinder shows, and its colour blocks can be remosaiced (4x4 only in photos). */
    fun usable(o: Outcome): Boolean = usable(o.attempt) && !o.crashedAfter && (o.block <= 2 || o.block == 4 && isPhoto(o.attempt)) && !(isPhoto(o.attempt) && o.crop > 1)

    /** How RawLens takes the found picture, the same way the probe did; null = keys and size are enough. */
    internal fun recipeOf(o: Outcome): LensRecipe? = pictureOf(o).let {
        if (o.company) (it ?: LensRecipe()).copy(companion = LensStream(640, 480, 0L, ImageFormat.YUV_420_888)) else it
    }

    private fun pictureOf(o: Outcome): LensRecipe? {
        val a = o.attempt; val route = a.route
        if (!isPhoto(a)) return if (o.block == 2) LensRecipe(quad = true, quadCheck = true) else null
        val profile = profileOf(a)
        return LensRecipe(photo = LensPhoto(a.size.width, a.size.height, separateSession = true, buffers = 2, block = maxOf(1, o.block),
            format = if (route.raw10) ImageFormat.RAW10 else ImageFormat.RAW_SENSOR, vivoStill = false, vivoIds = route.vivoGate, stillEntries = profile.entries,
            useCase = route.useCase, sessionMode = route.operatingMode, binnedGuard = o.block <= 1, holdFocus = true,
            preview = when {
                route.video -> LensStream(1920, 1080, 0L, videoEncode = true)
                route.beside -> LensStream(640, 480, 0L, ImageFormat.YUV_420_888)
                else -> null
            }, settleMs = if (route.video || route.beside) SETTLE_MS else if (route.live) 500L else 0L,
            leadFrame = !route.video && !route.beside && !route.live, leadFrames = if (route.live) 4 else 0,
            idleStream = if (route.live) LensStream(1440, 1080, 0L, ImageFormat.YUV_420_888) else null,
            cpuUsage = !a.unlistedSize || route.live, vendorUsage = a.unlistedSize && !route.raw10, onLogicalRequest = true))
    }

    /** Saves [o] as a virtual lens on its camera: vendor keys + RAW size, or its [recipeOf]. Returns the lens. */
    fun addLens(context: Context, o: Outcome, tag: String = tagOf(o), focalMm: Int = 0): VirtualLens {
        val a = o.attempt
        val id = "found-${a.cameraId.replace('/', '_')}-${a.candidate.index}-${Integer.toHexString(a.route.text.hashCode())}"
        val lens = VirtualLens(id, a.cameraId, if (focalMm > 0) "${focalMm * if (likelyZoom(o)) o.block else maxOf(1, o.crop)}mm".take(VirtualLens.MAX_ZOOM) else "", tag.take(VirtualLens.MAX_TAG),
            "Found by sensor scan: ${a.candidate.modeText} (${a.candidate.label}). ${o.note}".take(VirtualLens.MAX_DESCRIPTION))
        val recipe = recipeOf(o)
        if (recipe?.photo != null) {
            // The keys belong to the photo; the viewfinder stays the camera's normal one.
            VirtualLensStore(context).save(lens, recipe)
            return lens
        }
        VendorKeyStore(context).save(lens.settingsKey, profileOf(a))
        val sizes = RawSizePreferenceStore(context)
        val text = "${a.size.width}x${a.size.height}"
        if (a.unlistedSize) sizes.setCustomReaderSize(lens.settingsKey, text) else sizes.set(lens.settingsKey, text)
        if (a.route.raw10) RawFormatPreferenceStore(context).set(lens.settingsKey, "RAW10")
        VirtualLensStore(context).save(lens, recipe)
        return lens
    }
}
