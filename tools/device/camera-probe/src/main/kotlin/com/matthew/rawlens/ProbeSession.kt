// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.ActivityManager
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import java.io.File
import java.io.Writer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CancellationException

/**
 * One run: Camera2 scan, root scan when su answers, then every no-root route on the real camera.
 * Lives outside the activity, so leaving the screen does not lose the text. Root only reads, and root
 * switches are listed in the report, not tried. Two things change the phone for a while and are put back:
 * vivo's own-camera permission during [vivoTries], and [forcedModes], which has its own button on one phone.
 */
internal object ProbeSession {
    enum class Tone { PLAIN, HEAD, OK, WARN, FAIL }
    class Line(val time: String, val text: String, val tone: Tone)

    private const val DIR = "Download/RawLens/probe/"
    private const val FINISHED = "finished"
    private const val TRYING = "trying.txt"
    private const val PROFILE = "lens-profile.zip"
    private const val CRASHERS = "probe_crashers"
    private const val LIVE = "live.txt"
    private const val BOOTS = "boots.txt"
    private const val CAMERAS = "probe_cameras"
    /** In [CAMERAS]: the numbers left out, and the one being read right now. */
    private const val LEFT_OUT = "left_out"
    private const val NAMES_OFF = "names_off"
    private const val READING = "reading"
    /** Left out because reading it ended the app, not by choice. */
    private const val UNREADABLE = "unreadable"
    private const val JOURNAL = "probe-journal.jsonl"
    /** In front of a [kind] that restarted the whole phone. */
    private const val KIND = "kind: "
    /** Steps that restarted the whole phone, kept across probe updates. */
    private const val RESTARTS = "restarts"
    private const val LIGHT_TRIES = 12
    /** No new app name is started after this long. */
    private const val CALLER_MS = 240_000L
    private const val MODE_INDEX = "com.qti.sensorbps.mode_index"
    /** The provider needs a moment to go down before waiting for it to come up makes sense. */
    private const val PROVIDER_MS = ForcedMode.PROVIDER_MS
    private val main = Handler(Looper.getMainLooper())

    /** Main thread only, like [onChange]. */
    val lines = ArrayList<Line>()
    var running = false; private set
    var logsZip: Uri? = null; private set
    var profileZip: Uri? = null; private set
    /** What the last run found, for the list of lenses. */
    var lenses: List<Found> = emptyList(); private set
    private var lensName = ""
    private var lensBaselines = emptyMap<String, SensorModeProbe.Baseline?>()

    /** [good] = false: a big frame that was not really full. It can be photographed, but never becomes a lens. */
    class Found(val number: Int, val outcome: SensorModeProbe.Outcome, val zoom: String, val tag: String, val focalMm: Int, val good: Boolean) {
        val label: String get() = listOf(zoom, tag).filter(String::isNotEmpty).joinToString(" · ")
        val file: String get() = ("%02d_".format(Locale.US, number) + listOf(zoom, tag.removeSuffix(" $number"), "cam" + outcome.attempt.cameraId, "${outcome.attempt.size}")
            .filter(String::isNotEmpty).joinToString("_")).replace("?", "").replace(Regex("[^A-Za-z0-9._-]+"), "-") + ".dng"
    }
    var onChange: (() -> Unit)? = null

    @Volatile private var cancelled = false
    @Volatile private var usingCamera = false
    /** A break with every camera closed, see [CoolDown]. */
    @Volatile var resting = false; private set
    private var restedAt = 0L
    /** All breaks of this run. */
    private var restedMs = 0L
    private var started = 0L
    private var console: Writer? = null
    private var consoleFile: java.io.FileOutputStream? = null
    /** Steps that ended the app before, with this version: left out, so the next run gets past them. */
    private var crashers = emptySet<String>()
    /** Answers of this run and, after Continue, of the one before it. */
    private var journal: RunJournal? = null
    private var tryingFile: File? = null
    /** Cameras that saw too little light to compare their modes. */
    private val dim = LinkedHashSet<String>()

    class Choice(val id: String, val text: String, val on: Boolean)

    /** Every camera number with whether it is tested. A number that ended the app while it was read, here or in a run, comes back switched off. Slow. */
    fun cameraChoices(context: Context): List<Choice> {
        val store = context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE)
        store.getString(READING, null)?.let { store.edit().putStringSet(LEFT_OUT, leftOut(context) + it)
            .putStringSet(UNREADABLE, store.getStringSet(UNREADABLE, null).orEmpty() + it).remove(READING).commit() }
        val steps = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(version(context), null).orEmpty()
        val crashed = steps.mapNotNull { CAMERA_STEP.matchEntire(it)?.groupValues?.get(2) }.toSet()
        val off = leftOut(context)
        val found = CameraApiScan.list(context, off + crashed) { id, read ->
            store.edit().putString(READING, id).commit()
            read().also { store.edit().remove(READING).commit() }
        }
        return (found.map { (id, text) -> Choice(id, text, true) } + (off + crashed).map { Choice(it, if (it in crashed) "ended the app, not read" else "left out, not read", false) })
            .sortedBy { it.id.toIntOrNull() ?: Int.MAX_VALUE }
    }

    fun leftOut(context: Context): Set<String> = context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE).getStringSet(LEFT_OUT, null).orEmpty().toSet()

    /** [on] again: also forgets that reading or opening it ended the app. */
    fun choose(context: Context, on: Set<String>, off: Set<String>) {
        val store = context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE)
        store.edit().putStringSet(LEFT_OUT, off).putStringSet(UNREADABLE, store.getStringSet(UNREADABLE, null).orEmpty() - on).commit()
        val crashes = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE); val key = version(context)
        crashes.edit().putStringSet(key, crashes.getStringSet(key, null).orEmpty().filterNot { CAMERA_STEP.matchEntire(it)?.groupValues?.get(2) in on }.toSet()).commit()
    }

    private fun namesOff(context: Context): Set<String> =
        context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE).getStringSet(NAMES_OFF, null).orEmpty().toSet()

    /** Every app name a run would open the cameras under, and whether it is used. Reads files: slow. */
    fun nameChoices(context: Context): List<Choice> {
        val own = ownCameraApps(context); val listed = trustedApps(null); val off = namesOff(context)
        return CallerNames.plan(Build.MANUFACTURER, own, listed, context.packageName).map { name ->
            Choice(name, if (name in own) "this phone's camera app" else if (name in listed) "on this phone's own list" else "helped on other phones", name !in off)
        }
    }

    /** Only names that were shown change; one that is missing now keeps its setting. */
    fun chooseNames(context: Context, on: Set<String>, off: Set<String>) {
        context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE).edit().putStringSet(NAMES_OFF, namesOff(context) - on + off).commit()
    }

    private val CAMERA_STEP = Regex("(reading|opening) camera (\\S+)")

    private fun journalFile(context: Context) = File(context.noBackupFilesDir, JOURNAL)
    private fun phone(context: Context) = RunJournal.Companion.Phone(version(context), Build.FINGERPRINT)

    /** How many answers a stopped or crashed run left to go on from; 0 = nothing to continue. */
    fun resumable(context: Context): Int = if (running) 0 else runCatching { RunJournal.open(journalFile(context), phone(context))?.size }.getOrNull() ?: 0

    fun start(context: Context, forced: Boolean = false, resume: Boolean = false, video: Boolean = false, rawLens: Boolean = false) {
        if (running) return
        restedAt = SystemClock.elapsedRealtime(); restedMs = 0
        running = true; cancelled = false; logsZip = null; profileZip = null; lenses = emptyList()
        lines.clear(); onChange?.invoke()
        val app = context.applicationContext
        Thread({
            var failed: Throwable? = null
            try { if (rawLens) rawLensCheck(app) else if (video) deepVideo(app) else if (forced && VivoShot.offered()) vivoFullSize(app) else if (forced && FullRaw.offered()) fullRaw(app) else if (forced) forcedModes(app) else run(app, resume) } catch (e: Throwable) {
                failed = e
                Log.e("ProbeSession", "run failed", e)
                say("run failed: $e", Tone.FAIL)
            }
            runCatching { console?.close() }; console = null; usingCamera = false
            kernel?.close(); kernel = null
            live?.close(); live = null
            // What was found until then is still worth sending.
            failed?.let { e -> runCatching { recoverUnfinished(app, "$e") } }
            main.post { running = false; onChange?.invoke() }
        }, "probe-session").start()
    }

    fun stop() { cancelled = true }

    /** After a run: one DNG of each of [picks], named like the lens. */
    fun savePhotos(context: Context, picks: List<Found>) = after(context) { takePhotos(it, picks) }

    /** After a run: the lens profile once more, with [picks] only. */
    fun saveProfile(context: Context, picks: List<Found>) = after(context) { app ->
        val bytes = encodeProfile(app, picks.filter { it.good }, ::say)
        val file = "$lensName-lens-profile-${SimpleDateFormat("HHmmss", Locale.US).format(Date())}.zip"
        val uri = RootSensorScan.export(app, file, "application/zip", DIR) { it.write(bytes) }
        main.post { profileZip = uri }
        say("$DIR$file: ${picks.count { it.good }} lenses", Tone.OK)
    }

    private fun after(context: Context, body: (Context) -> Unit) {
        if (running) return
        running = true; cancelled = false; restedAt = SystemClock.elapsedRealtime(); onChange?.invoke()
        val app = context.applicationContext
        Thread({
            try { body(app) } catch (e: Throwable) { Log.e("ProbeSession", "after the run", e); say("failed: $e", Tone.FAIL) }
            usingCamera = false
            main.post { running = false; onChange?.invoke() }
        }, "probe-session").start()
    }

    private const val PHOTO_ROUNDS = 3
    private const val RECORD_FILE = "record-test.craw"
    private const val PHOTO_WAIT_MS = 2000L

    /** Lenses whose own photo was only partly filled: "Lenses" shows them so and unticks them. Main thread only. */
    val notFull = HashSet<Found>()

    private fun takePhotos(context: Context, picks: List<Found>) {
        val dir = "$DIR$lensName-photos/"
        say("photos: one DNG for each of ${picks.size} lenses. Keep the phone still", Tone.HEAD)
        val real = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        var saved = 0
        for (f in picks) {
            if (cancelled) break
            rest(context)
            val a = f.outcome.attempt
            if (a.route.vivoGate) { say("  ${f.label}: only with vivo's own permission, use the 50 MP test for its photos", Tone.WARN); continue }
            val need = a.size.width.toLong() * a.size.height * 2
            if (context.noBackupFilesDir.usableSpace < need + 300_000_000L) { say("  storage is almost full, the rest is left out", Tone.FAIL); break }
            val name = a.route.callerPackage
            val with = if (name == null) context else PackageSpoof.cameraManager(context, real, name).let { manager -> object : android.content.ContextWrapper(context) {
                override fun getSystemService(service: String): Any? = if (service == Context.CAMERA_SERVICE) manager else super.getSystemService(service)
            } }
            var file: String? = null
            var partly: String? = null
            // The first photos can fail and the same ones work a moment later (tester, Xiaomi 14 Ultra).
            for (round in 1..PHOTO_ROUNDS) {
                if (cancelled) break
                usingCamera = true
                val answer = try {
                    SensorModeProbe.run(with, listOf(a), lensBaselines, onPicture = { _, p ->
                        partly = SensorModeProbe.partly(p)
                        val target = if (partly == null) f.file else f.file.removeSuffix(".dng") + "_NOT-FULL.dng"
                        val mark = if (partly == null) "" else "NOT FULL SIZE, $partly. "
                        RootSensorScan.export(context, target, "image/x-adobe-dng", dir) { out -> writeDng(out.buffered(1 shl 20), p, "$mark${f.label}: ${a.label}") }
                        file = target
                    }) {}.firstOrNull()
                } finally { usingCamera = false; if (name != null) PackageSpoof.restore(context) }
                if (file != null) break
                say("  ${f.label}: no picture, try $round of $PHOTO_ROUNDS${answer?.let { " (${it.note.take(200)})" }.orEmpty()}", if (round < PHOTO_ROUNDS) Tone.WARN else Tone.FAIL)
                if (round < PHOTO_ROUNDS) Thread.sleep(PHOTO_WAIT_MS)
            }
            file?.let { saved++; say("  $it" + partly?.let { why -> ": not full size, $why" }.orEmpty(), if (partly == null) Tone.OK else Tone.WARN) }
            if (file != null) { val bad = partly != null; main.post { if (bad) notFull += f else notFull -= f } }
        }
        say("$dir: $saved photos", if (saved > 0) Tone.OK else Tone.WARN)
    }

    internal fun writeDng(out: java.io.OutputStream, p: SensorModeProbe.Picture, note: String) = out.use {
        val range = p.range
        fun <T> of(key: android.hardware.camera2.CameraCharacteristics.Key<T>): T? = p.chars.get(key)
        val cfa = when (of(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)) {
            1 -> listOf(1, 0, 2, 1); 2 -> listOf(1, 2, 0, 1); 3 -> listOf(2, 1, 1, 0); else -> listOf(0, 1, 1, 2)
        }
        val matrix = of(android.hardware.camera2.CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)
        val turn = when (of(android.hardware.camera2.CameraCharacteristics.SENSOR_ORIENTATION)) { 90 -> 6; 180 -> 3; 270 -> 8; else -> 1 }
        PlainDng.write(it, p.pixels, p.stride, PlainDng.Info(p.width, p.height, List(4) { Math.round(range.black) }, range.white, cfa, Build.MANUFACTURER, Build.MODEL,
            // The tag holds plain text only.
            note.replace("·", "-").filter { c -> c.code in 32..126 }, p.result?.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L,
            p.result?.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY) ?: 100,
            List(9) { n -> matrix?.getElement(n % 3, n / 3)?.toDouble() ?: if (n % 4 == 0) 1.0 else 0.0 },
            of(android.hardware.camera2.CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1) ?: 21,
            p.result?.get(android.hardware.camera2.CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.map { r -> r.toDouble() } ?: listOf(0.5, 1.0, 0.6), turn,
            SensorModeProbe.view(p.pixels, p.stride, p.width, p.height)?.second ?: 1))
    }

    private fun restDue(context: Context) = !cancelled && CoolDown.due(SystemClock.elapsedRealtime() - restedAt, CoolDown.read(context))

    /** Between two tests, with every camera closed. */
    private fun rest(context: Context) {
        if (!restDue(context)) return
        val from = SystemClock.elapsedRealtime()
        say("cooling break: ${CoolDown.BREAK_MS / 60_000} minute or a little longer, all cameras are closed. Keep the app on screen (${CoolDown.read(context)})", Tone.HEAD)
        resting = true; main.post { onChange?.invoke() }
        try {
            while (!cancelled && !CoolDown.over(SystemClock.elapsedRealtime() - from, CoolDown.read(context))) Thread.sleep(500)
        } finally {
            resting = false; main.post { onChange?.invoke() }
            restedAt = SystemClock.elapsedRealtime(); restedMs += restedAt - from
        }
        if (!cancelled) say("going on after ${(restedAt - from) / 1000} s (${CoolDown.read(context)})")
    }

    private var live: LiveCopy? = null

    /**
     * The console once more, straight in Downloads: when the whole phone restarts, it is there without opening this app.
     * Gone again once a ZIP holds the same text.
     */
    private class LiveCopy(private val context: Context, job: File, name: String) {
        private var fd: android.os.ParcelFileDescriptor? = null
        private val out = runCatching {
            val uri = RootSensorScan.export(context, "$name-running.txt", "text/plain", DIR) {}
            write(File(job, LIVE), uri.toString().toByteArray())
            java.io.FileOutputStream(context.contentResolver.openFileDescriptor(uri, "w")!!.also { fd = it }.fileDescriptor)
        }.onFailure { Log.w("ProbeSession", "no live copy", it) }.getOrNull()
        @Synchronized fun write(text: String, sync: Boolean) { runCatching { out?.write(text.toByteArray()); if (sync) out?.fd?.sync() } }
        @Synchronized fun close() { runCatching { out?.close() }; runCatching { fd?.close() } }
    }

    private fun dropLiveCopy(context: Context, job: File) {
        val uri = File(job, LIVE).takeIf(File::isFile)?.readText() ?: return
        runCatching { context.contentResolver.delete(Uri.parse(uri), null, null) }
        File(job, LIVE).delete()
    }

    private fun boots(context: Context) = android.provider.Settings.Global.getInt(context.contentResolver, android.provider.Settings.Global.BOOT_COUNT, 0)

    /** What a step has in common with the same try on another camera: not repeated either once it restarted the whole phone. */
    private fun kind(step: String) = Regex("""^camera \S+ \d+x\d+ (.*)""").find(step)?.groupValues?.get(1) ?: step.substringBefore(" of camera")

    private var kernel: KernelModes? = null

    /** Follows the kernel log as root (it only reads): Qualcomm's driver names each mode it sets, whatever the HAL reports. */
    private class KernelModes {
        private val seen = java.util.concurrent.ConcurrentLinkedQueue<SensorModeProbe.KernelMode>()
        private val su = runCatching { ProcessBuilder("su", "-c", "exec dmesg -w").redirectErrorStream(true).start() }.getOrNull()
        init {
            su?.let { p -> Thread({ runCatching { p.inputStream.bufferedReader().forEachLine { l -> SensorModeProbe.kernelMode(l)?.let(seen::add) } } },
                "probe-kernel").apply { isDaemon = true }.start() }
        }
        /** What arrived since the last call. */
        fun take(): List<SensorModeProbe.KernelMode> = generateSequence { seen.poll() }.toList()
        fun close() { su?.destroy() }
    }

    /** Android takes the camera from an app off screen, and every later route would wrongly fail. */
    fun onLeftScreen() {
        if (running && usingCamera && !cancelled) { say("app left the screen: stopping the camera probe", Tone.WARN); stop() }
    }

    /** Saves what a run that never finished had found, as soon as the app is opened again. */
    fun recoverAtLaunch(context: Context) {
        Thread({ runCatching { recoverUnfinished(context) }.onFailure { Log.e("ProbeSession", "recovery failed", it) } }, "probe-recovery").start()
    }

    private fun say(message: String, tone: Tone = Tone.PLAIN) {
        if (started == 0L) started = SystemClock.elapsedRealtimeNanos()
        val time = "[%12.6f]".format(Locale.US, (SystemClock.elapsedRealtimeNanos() - started) / 1e9)
        val new = message.trimEnd().lines().map { Line(time, it, tone) }
        // Flushed per line: a HAL that reboots the phone still leaves the route that did it.
        val text = new.joinToString("") { "${it.time} ${mark(it.tone)}${it.text}\n" }
        runCatching { console?.apply { append(text); flush() } }.onFailure { Log.e("ProbeSession", "console not saved", it) }
        live?.write(text, usingCamera)
        // A phone that restarts loses what is not on the disk yet.
        if (usingCamera) runCatching { consoleFile?.fd?.sync() }
        new.forEach { Log.i("Probe", mark(it.tone) + it.text) }
        main.post { lines += new; onChange?.invoke() }
    }

    fun mark(tone: Tone) = when (tone) { Tone.OK -> "[  OK  ] "; Tone.WARN -> "[ WARN ] "; Tone.FAIL -> "[FAILED] "; else -> "" }

    private fun run(context: Context, resume: Boolean) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        crashers = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(version(context), null).orEmpty().toSet()
        dim.clear(); told.clear()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = File(job, TRYING)
        val old = if (resume) runCatching { RunJournal.open(journalFile(context), phone(context)) }.getOrNull() else null
        journal = old ?: RunJournal.start(journalFile(context), phone(context), stamp)
        if (old != null) takeOver(root, job)
        val name = "${model()}-$stamp"
        write(File(job, BOOTS), "${boots(context)}".toByteArray())
        live = LiveCopy(context, job, name)

        val header = banner(context, stamp)
        if (old != null) say("continuing the run of ${old.job}: ${old.size} answers are kept, only the rest is tried", Tone.OK)
        else if (resume) say("nothing to continue, starting over", Tone.WARN)
        val space = job.usableSpace / (1024 * 1024)
        if (space < 300) say("storage: only $space MB free, the results may not be saved. Please make room and run again", Tone.WARN)
        say("this app's name: ${context.packageName}")
        say("camera: enumerating camera ids", Tone.HEAD)
        val off = leftOut(context)
        if (off.isNotEmpty()) say("camera ${off.joinToString()}: left out by choice", Tone.WARN)
        val publicIds = CameraApiScan.publicIds(context) - off
        val cameras = CameraApiScan.scan(context, publicIds, off, ::readingStep, ::describe)
        if (cameras.isEmpty()) say("camera: service lists no camera", Tone.FAIL)
        CameraApiScan.write(cameras, File(job, "camera2"))
        val api = CameraApiScan.dump(cameras)
        say("camera: ${cameras.size} ids, ${cameras.count { !it.isPublic }} hidden, ${api.vendorTagCount} vendor tags", Tone.OK)

        val lit = waitForLight(context, publicIds)

        say("system: hardware, codecs, extensions and the old camera API", Tone.HEAD)
        val system = File(job, "system").apply { mkdirs() }
        for ((test, body) in SystemTests.all(context, cameras)) {
            if (cancelled) break
            runCatching(body).onSuccess { File(system, "$test.txt").writeText(it); say("$test: ${it.lines().count(String::isNotBlank)} lines", Tone.OK) }
                .onFailure { say("$test: $it", Tone.WARN) }
        }

        val rooted = guarded("root scan") { rootScan(job) } ?: false
        if (File(job, "qcom").listFiles().isNullOrEmpty()) copyReadableSensorModules(File(job, "qcom"))
        val collected = RootSensorScan.collect(job, publicIds, header)
        val dumped = collected.dump?.takeIf { it.devices.isNotEmpty() }
        val inputs = collected.withDump(dumped?.copy(vendorTags = dumped.vendorTags + api.vendorTags) ?: api)
        inputs.errors.forEach { say("scan: $it", Tone.WARN) }
        val report = RootSensorScan.report(inputs)
        File(job, "report.txt").writeText(report)
        say("report", Tone.HEAD)
        say(report)

        say("tests: opening every camera", Tone.HEAD)
        cameraTests(context, cameras, File(job, "camera2"), "tests") { run() }
        val reach = if (cancelled) emptyMap() else openCameras(context, cameras)
        val candidates = ReportedSettings.candidates(inputs, Build.MODEL) + RootSensorScan.candidates(inputs) + RootSensorScan.featureCandidates(inputs) +
            RootSensorScan.blindCandidates(inputs, publicIds)
        val devices = cameras.associate { it.id to it.device }.toMutableMap()
        fun usable(id: String) = reach[id]?.baseline != null
        // A hidden logical camera only repeats a lens that opens by itself.
        val repeats = cameras.filter { c -> !c.isPublic && c.device.physicalIds.isNotEmpty() &&
            cameras.any { it.id != c.id && it.device.physicalIds.isEmpty() && it.device.lensKey == c.device.lensKey && usable(it.id) } }.map { it.id }.toSet()
            // Same for a combined camera that gives RAW only beside a preview, when its lens does better elsewhere.
            .plus(cameras.filter { c -> c.device.physicalIds.isNotEmpty() && reach[c.id]?.baseline?.company == true &&
                cameras.any { it.id != c.id && it.device.lensKey == c.device.lensKey && reach[it.id]?.baseline?.company == false } }.map { it.id })
        if (repeats.isNotEmpty()) say("camera ${repeats.joinToString()}: repeats a lens found by itself, not tried twice")
        val attempts = SensorModeProbe.plan(candidates, publicIds).filter { a ->
            usable(a.cameraId) && a.cameraId !in repeats &&
                // A logical camera answers for its main sensor, which is tried under its own id.
                !(a.route.video && devices.values.any { d -> d.id != a.cameraId && usable(d.id) && d.physicalIds.isEmpty() &&
                    d.sensorModes == devices[a.cameraId]?.sensorModes && devices[a.cameraId]?.physicalIds?.contains(d.id) == true })
        }.flatMap { a -> reach.getValue(a.cameraId).idsFor(a).map { a.copy(cameraId = it) } }.distinct().filter { SensorModeProbe.offered(context, it) }
            // Nothing checks such a size before the camera driver gets it: last, after everything harmless is saved.
            .sortedBy { it.unlistedSize && devices[it.cameraId.substringAfterLast('/')]?.rawHidden == true }
            .let { harmless(context, it, devices) }
        // A lens that showed a picture before the break counts, even when it is dark now.
        val hidden = hiddenOutcomes(cameras.filter { it.id !in repeats }, reach).map { o ->
            journal?.checked(o.attempt)?.takeIf { it.verdict == SensorModeProbe.Verdict.WORKS } ?: o.also { runCatching { journal?.add(it, it) } }
        }
        var profiled = -1
        // After every answer, so a crash loses at most the route that caused it.
        fun save(all: List<SensorModeProbe.Outcome>) {
            write(File(job, "probe-results.txt"), all.joinToString("\n\n", postfix = "\n") { o ->
                "${o.verdict} camera ${o.attempt.cameraId} ${o.attempt.size}\n  ${o.attempt.label}\n  ${o.note}\n" +
                    "  frames ${o.frames}, ${"%.1f".format(Locale.US, o.fps)} fps, mode keys ${o.modeValues}" +
                    if (o.details.isEmpty()) "" else "\n  pixels: ${o.details}"
            }.toByteArray())
            val good = all.count { it.verdict != SensorModeProbe.Verdict.FAILED }
            if (good > 0 && good != profiled) { profiled = good
                lensProfile(context, all, rooted, devices) { _, _ -> }?.let { write(File(job, PROFILE), it) } }
        }
        save(hidden)
        val baselines = reach.values.flatMap { listOfNotNull(it, it.photo) }.associate { it.cameraId to it.baseline }
        inputs.sessions.forEach { say("the phone's own log: camera ${it.cameraId} ran sensor mode ${it.mode} in session type ${it.type}", Tone.OK) }
        kernel = if (rooted && api.devices.any { it.sensorModes.isNotEmpty() }) KernelModes() else null
        val check = { o: SensorModeProbe.Outcome ->
            val d = devices[o.attempt.cameraId.substringAfterLast('/')]
            val sized = if (d == null) o else SensorModeProbe.checkSize(o, d.sensorModes, inputs.qcomSensor(d)?.modes.orEmpty().associate { it.index to it.bits })
            kernel?.let { SensorModeProbe.checkKernel(sized, it.take()) } ?: sized
        }
        // Full size on vivo first: the best finds, and nothing else reaches them, so whoever stops early still has them.
        var outcomes = hidden + vivoTries(context, SensorModeProbe.withVivoGate(attempts, hidden, false), false, baselines, check, hidden, ::save)
        val done = outcomes.filter { it.verdict == SensorModeProbe.Verdict.WORKS && SensorModeProbe.usable(it) }.map { it.attempt.slot }.toSet()
        val before = outcomes
        outcomes = before + probe(context, attempts.filter { it.slot !in done }, baselines, check) { save(before + it) }
        if (!cancelled)
            outcomes = outcomes + vivoTries(context, SensorModeProbe.withVivoGate(attempts, outcomes, true), true, baselines, check, outcomes, ::save)
        if (!cancelled) outcomes = try { outcomes + callerTries(context, job, cameras, reach, attempts, baselines, devices, api.vendorTags, check, outcomes, ::save) } catch (e: RuntimeException) {
            // An extra: the lenses found so far and the burst test must not be lost with it.
            Log.e("ProbeSession", "app names", e)
            say("app names: left out, $e", Tone.FAIL)
            outcomes
        }

        if (!cancelled) {
            say("buffers: how many frames a burst can hold. The lens search is done, Stop loses only this part", Tone.HEAD)
            // Hidden cameras that do not open directly cannot be measured here.
            cameraTests(context, cameras.filter { it.id !in repeats && (it.isPublic || usable(it.id) && reach[it.id]?.cameraId == it.id) }, File(job, "camera2"), "buffers") { runBuffers() }
        }

        say("saving", Tone.HEAD)
        if (dim.isNotEmpty()) say("camera ${dim.joinToString()}: saw too little light to tell what its modes change. " +
            "Run again in daylight, pointing the phone at something bright, detailed and far away", Tone.WARN)
        if (!lit) say("the scene was too dark: run again in good light for real answers", Tone.WARN)
        val profile = lensProfile(context, outcomes, rooted, devices, ::say)
        val listed = foundLenses(outcomes, rooted, devices) { _, _ -> }
        val doubtful = SensorModeProbe.doubtful(outcomes).mapIndexed { n, o -> found(listed.size + n + 1, o, "", devices, false) }
        lensName = name; lensBaselines = baselines
        main.post { lenses = listed + doubtful }
        if (listed.isNotEmpty()) say("press Lenses to save a DNG with each lens, and to leave bad ones out of the profile")
        if (profile != null) {
            write(File(job, PROFILE), profile)
            val file = "$name-lens-profile.zip"
            val uri = RootSensorScan.export(context, file, "application/zip", DIR) { it.write(profile) }
            main.post { profileZip = uri }
            say("$DIR$file", Tone.OK)
        }
        say("$DIR$name-logs.zip", Tone.OK)
        say(if (cancelled) "stopped early: untested routes are missing. Press Run and choose Continue to test the rest" else "done", if (cancelled) Tone.WARN else Tone.OK)
        if (!cancelled) journalFile(context).delete()
        // Closed before zipping, so the archive holds the whole console.
        console?.close(); console = null
        trying(null)
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        live?.close(); live = null
        dropLiveCopy(context, job)
        main.post { logsZip = uri }
        root.listFiles().orEmpty().filter { it != job }.forEach { it.deleteRecursively() }
    }

    /** Motorola Signature: the 14-bit modes, also forced as root, see [ForcedMode]. Xiaomi 14: by plain request, [ModeShot.deep]. */
    private fun forcedModes(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = null
        banner(context, stamp)
        val results = StringBuilder()
        val manager = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        fun note(line: String, tone: Tone = Tone.PLAIN) { results.appendLine(line); say(line, tone) }
        var exposure: ModeShot.Exposure? = null
        val deep = ModeShot.deep()
        val camera = deep?.camera ?: ForcedMode.CAMERA
        val listed = runCatching { manager.getCameraCharacteristics(camera).get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR) }.getOrNull().orEmpty()
        fun unlisted(w: Int, h: Int) = listed.none { it.width == w && it.height == h }
        val first = deep?.modes?.first()
        fun shoot(what: String, file: String?, width: Int = 4000, height: Int = 3000, keys: List<VendorKeyEntry> = emptyList(),
                  inSession: Boolean = false, want: String? = null, videoSession: Int = 0): ModeShot.Shot {
            SensorModeProbe.awaitCameras(manager, camera)
            val s = ModeShot.take(context, camera, width, height, unlisted(width, height), keys, inSession, exposure, want, file?.let { File(job, "$it.dng") }, videoSession)
            if (s.light == null) note("$what: ${s.error}, modes of the frames: ${s.modes.joinToString(" ").ifEmpty { "none" }}", Tone.FAIL)
            else {
                note("$what: sensor mode ${s.mode}, ${s.width}x${s.height}, ${s.fill}, ${s.exposure!!.ns / 1000} us, ISO ${s.exposure.iso}" +
                    (if (s.block > 0) ", colour blocks ${s.block}" else "") + (s.capability?.let { ", capability $it" } ?: "") + (s.error?.let { ", then: $it" } ?: ""))
                note("  picture: ${codes(s.light)}")
                note("  black:   ${s.dark?.let(::codes) ?: "no dark frame"}")
                s.dark?.let { d ->
                    val range = s.white - (s.black ?: d.cell.map { it.middle }).average()
                    note("  levels: black ${s.black?.joinToString("/") ?: "?"}, white ${s.white}")
                    note("  noise in the dark: %.2f codes, 1/%.0f of the range; the phone says black ${s.reportedBlack}, white ${s.reportedWhite ?: "?"}"
                        .format(Locale.US, d.noise, range / maxOf(d.noise, 0.01)))
                }
                note("  modes of the frames: ${s.modes.joinToString(" ")}")
            }
            return s
        }
        val force = ForcedMode(File(context.noBackupFilesDir, "forced-mode"))
        var armed = false
        try {
            usingCamera = true
            say(if (deep != null) "the normal mode, then the 14-bit modes" else "part 1, no root: the normal mode, then the 14-bit pair through an 8000x6000 stream", Tone.HEAD)
            val normal = shoot("normal", "1-normal", first?.second ?: 4000, first?.third ?: 3000)
            if (normal.light == null) throw java.io.IOException("the main camera does not open, nothing was changed")
            exposure = normal.exposure
            for ((mode, w, h) in deep?.modes.orEmpty()) {
                if (cancelled) break
                val keys = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map { VendorKeyEntry("org.codeaurora.qcamera3.sensor_meta_data.current_mode", VendorKeyType.INT, it, "$mode") } +
                    VendorKeyEntry("com.xiaomi.sessionparams.clientName", VendorKeyType.STRING, VendorKeyScope.SESSION, "com.android.camera")
                val s = shoot("mode $mode", "2-mode-$mode", w, h, keys, inSession = true, want = "$mode")
                if (s.light != null) say(if (s.mode == "$mode") "the sensor runs mode $mode" else "the phone ignored it: the sensor runs mode ${s.mode}", if (s.mode == "$mode") Tone.OK else Tone.WARN)
            }
            if (deep == null) {
            // That stream size makes the camera software prepare modes 3 and 4; it starts in 3 and may change to 4 live.
            for ((n, way) in noRootWays().withIndex()) {
                if (cancelled) break
                val s = shoot("no root, ${way.first}", "2-no-root-${n + 1}", 8000, 6000, way.second, way.third, "${ForcedMode.DCG}")
                if (s.light != null && s.mode == "${ForcedMode.DCG}") { note("mode ${ForcedMode.DCG} runs WITHOUT root: ${way.first}", Tone.OK); break }
            }
            if (cancelled) throw java.io.IOException("stopped")
            say("part 2, root: asking for su, then checking whether the phone has the setting", Tone.HEAD)
            val phone = force.check()
            say("setting found: ${phone.known.joinToString()}; camera provider: ${phone.service}", Tone.OK)
            force.arm(phone); armed = true
            say("safety helper runs: it puts the setting back after ${ForcedMode.LIMIT_S} s at the latest", Tone.OK)
            for (mode in ForcedMode.MODES) {
                if (cancelled) break
                say("forcing sensor mode $mode and restarting the camera provider", Tone.HEAD)
                force.force(phone, mode)
                Thread.sleep(PROVIDER_MS)
                val full = mode == 0
                // Mode 3 is 10-bit data in 14 bits: its numbers are enough.
                val s = shoot("forced mode $mode", if (mode == 3) null else "3-forced-mode-$mode", if (full) 8000 else 4000, if (full) 6000 else 3000)
                if (s.mode != "$mode") {
                    say("saving the camera software's own log", Tone.PLAIN)
                    runCatching { force.crashReport(File(job, "camera-mode$mode")) }.onFailure { say("no camera log: ${it.message}", Tone.WARN) }
                }
                when {
                    s.light == null -> say("mode $mode gives no picture", Tone.WARN)
                    s.mode == "$mode" -> say("the sensor runs mode $mode", Tone.OK)
                    else -> say("the phone ignored the setting: the sensor runs mode ${s.mode}", Tone.WARN)
                }
            }
            }
        } catch (e: java.io.IOException) {
            // Without root the first part still counts.
            note("test ended early: ${e.message}", Tone.WARN)
        } finally {
            if (armed) {
                if (force.release()) say("setting put back", Tone.OK)
                else say("the setting was not put back: please restart the phone, that clears it", Tone.FAIL)
            }
        }
        if (armed) Thread.sleep(PROVIDER_MS)
        // Last on purpose: asking for mode 0 crashed the camera service in an ordinary session.
        if (deep == null && exposure != null && !cancelled) {
            say("part 3, no root: 36 MP and 48 MP beside a video stream", Tone.HEAD)
            shoot("no root, 36 MP", "4-no-root-36mp", 8000, 4500, want = "9", videoSession = 0xa0000)
            val keys = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map { VendorKeyEntry("org.codeaurora.qcamera3.sensor_meta_data.current_mode", VendorKeyType.INT, it, "0") }
            for ((n, inSession) in listOf(false, true).withIndex()) {
                if (cancelled) break
                val way = "8000x6000 beside video + current_mode 0 " + if (inSession) "from the start" else "on running frames"
                val s = shoot("no root, $way", "4-no-root-48mp-${n + 1}", 8000, 6000, keys, inSession, "0", 0x10000)
                if (s.light != null && s.mode == "0" && s.height == 6000) { note("48 MP mode 0 runs WITHOUT root: $way", Tone.OK); break }
                if (s.light == null) Thread.sleep(PROVIDER_MS)
            }
        }
        if (shoot("normal again", null, first?.second ?: 4000, first?.third ?: 3000).light == null) say("the camera is not back yet: please restart the phone", Tone.FAIL)
        else say("the camera works normally", Tone.OK)
        usingCamera = false
        write(File(job, "forced-modes.txt"), results.toString().toByteArray())
        val name = "${model()}-$stamp-14bit"
        say("$DIR$name-logs.zip", Tone.OK)
        say("done", Tone.OK)
        console?.close(); console = null
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        main.post { logsZip = uri }
    }

    /** Photo and burst with every lens of the phone's built-in RawLens profile, see [RawLensCheck]. */
    private fun rawLensCheck(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        crashers = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(version(context), null).orEmpty().toSet()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = File(job, TRYING)
        write(File(job, BOOTS), "${boots(context)}".toByteArray())
        val name = "${model()}-$stamp-rawlens-check"
        live = LiveCopy(context, job, name)
        banner(context, stamp)
        val results = StringBuilder()
        fun note(line: String, tone: Tone = Tone.PLAIN) { results.appendLine(line); say(line, tone); runCatching { write(File(job, "rawlens-check.txt"), results.toString().toByteArray()) } }
        val real = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        val gate = VivoCameraGate.create(context)
        val summary = ArrayList<Pair<String, Tone>>()
        val folder = "$DIR$name-photos/"
        val driver = DriverLog(File(job, "driver-log.txt"))
        try {
            for (base in DeviceLensProfiles.matching()) {
                val caller = base.callerPackage
                val with = if (caller == null) context else PackageSpoof.cameraManager(context, real, caller).let { manager -> object : android.content.ContextWrapper(context) {
                    override fun getSystemService(service: String): Any? = if (service == Context.CAMERA_SERVICE) manager else super.getSystemService(service)
                } }
                val profile = RawLensCheck.profiles(with).first { it.id == base.id }
                note("${profile.name}: ${profile.lenses.size} lenses, a photo and a short burst with each. Keep the phone still", Tone.HEAD)
                note("${CoolDown.read(context)}")
                val moto = profile.id == RawLensCheck.MOTO_SIGNATURE
                for (lens in profile.lenses) {
                    if (cancelled) break
                    rest(context)
                    val what = "RawLens lens ${lens.name} of ${profile.id}"
                    say("${lens.name}, camera ${lens.cameraId}", Tone.HEAD)
                    val saver = RawLensCheck.Save { l, p, info ->
                        val file = "${l.name}-cam${l.cameraId}-${p.width}x${p.height}".replace(Regex("[^A-Za-z0-9._-]+"), "-")
                        val part = RawLensCheck.piece(p)
                        File(job, "photos").mkdirs()
                        File(job, "photos/$file-centre.dng").outputStream().buffered(1 shl 20).use { PlainDng.write(it, part.data, part.stride, info.sized(part.width, part.height)) }
                        if (context.noBackupFilesDir.usableSpace < p.width.toLong() * p.height * 2 + 500_000_000L) say("  storage is almost full, only the centre is saved", Tone.WARN)
                        else RootSensorScan.export(context, "$file.dng", "image/x-adobe-dng", folder) { out -> out.buffered(1 shl 20).use { PlainDng.write(it, p.data, p.stride, info) } }
                    }
                    usingCamera = true
                    val o = try { guarded(what) { RawLensCheck.check(with, lens, gate, saver, search = !moto) { cancelled } } } finally { usingCamera = false }
                    if (o == null) { summary += "${lens.name}: left out, it stopped the app or the phone last time" to Tone.FAIL; note(summary.last().first, Tone.FAIL); continue }
                    o.notes.forEach { note("  $it") }
                    // The camera service forgets the app name when it restarts.
                    if (o.crashed && caller != null) PackageSpoof.cameraManager(context, real, caller)
                    val (text, tone) = when {
                        cancelled -> "stopped" to Tone.WARN
                        lens.photo?.rootMode != null -> "needs root, not tested" to Tone.WARN
                        o.problem == null -> "WORKS, ${o.photos} of ${o.asked} photos" to Tone.OK
                        else -> "FAILED: ${o.problem}" to Tone.FAIL
                    }
                    note("${lens.name} (camera ${lens.cameraId}): $text", tone)
                    if (moto && RawLensCheck.quarterFull(o.problem)) note("  likely ${RawLensCheck.MOTO_RESTART}", Tone.WARN)
                    summary += "${lens.name}: $text" to tone
                }
                if (caller != null) PackageSpoof.restore(context)
            }
        } finally {
            usingCamera = false
            PackageSpoof.restore(context)
            if (gate?.held() == true) say("vivo: the permission was not put back, open this app again to retry", Tone.FAIL)
            driver.result()?.let { say("root: the camera driver's own log is saved ($it)", Tone.OK) }
        }
        say("result", Tone.HEAD)
        summary.forEach { (line, tone) -> say(line, tone) }
        note("This asks the camera like RawLens does. It does not run RawLens itself: merging and developing are not tested")
        if (cancelled) say("stopped early: not every lens was tried", Tone.WARN)
        say("full photos: $folder")
        say("$DIR$name-logs.zip", Tone.OK)
        say("done", Tone.OK)
        console?.close(); console = null
        trying(null)
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        live?.close(); live = null
        dropLiveCopy(context, job)
        main.post { logsZip = uri }
    }

    /** Motorola Signature: 14-bit DCG as video without root, see [ModeVideo]. */
    private fun deepVideo(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        // Many gigabytes, left behind when the app was closed in the middle.
        File(context.noBackupFilesDir, RECORD_FILE).delete()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = null
        val name = "${model()}-$stamp-video"
        live = LiveCopy(context, job, name)
        banner(context, stamp)
        val results = StringBuilder()
        fun note(line: String, tone: Tone = Tone.PLAIN) { results.appendLine(line); say(line, tone); runCatching { write(File(job, "video-modes.txt"), results.toString().toByteArray()) } }
        val manager = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        fun chars(id: String) = runCatching { manager.getCameraCharacteristics(id) }.getOrNull()
        var shots = 0
        fun attempt(w: ModeVideo.Way, risky: Boolean, recording: ModeVideo.Recording? = null): ModeVideo.Take {
            SensorModeProbe.awaitCameras(manager, w.camera)
            val listed = chars(w.camera)?.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).orEmpty()
            val file = File(job, "${++shots}-mode-${w.want}-${w.width}x${w.height}-${w.fps}fps.dng")
            say(w.text, Tone.HEAD)
            val t = ModeVideo.take(context, w, listed.none { it.width == w.width && it.height == w.height }, risky, file, recording) { cancelled }
            val ok = t.works(w)
            note("${if (ok) "WORKS" else if (t.unprepared) "NOT READY" else "FAILED"} ${w.text}" + if (risky) " (asked although not prepared)" else "",
                if (ok) Tone.OK else if (t.unprepared) Tone.WARN else Tone.FAIL)
            note("  the phone's own choice: mode ${t.first ?: "?"}" + (t.error?.let { "; $it" } ?: ""))
            if (t.modes.isNotEmpty()) note("  modes: ${t.modes.groupingBy { it }.eachCount().entries.joinToString { "${it.key} x ${it.value}" }}, last ${t.modes.last()}; failed frames ${t.failures}")
            t.counted?.let { note("  only counted: ${it.text}") }
            t.copied?.takeIf { it.frames > 0 }?.let { note("  copied to memory: ${it.text}; %.1f ms per copy".format(Locale.US, t.copyMs)) }
            t.light?.let { note("  picture ${t.width}x${t.height}, ${t.layout}: ${codes(it)}") }
            t.exposure?.let { note("  ${it.ns / 1000} us, ISO ${it.iso}") }
            t.recorded?.let { r ->
                note("  recorded for ${recording?.seconds} s: ${r.rate.text}", if (r.works(w.fps)) Tone.OK else Tone.WARN)
                r.slowest?.let { note("  slowest 5 s: ${it.text}") }
                r.report?.let { note("  ${it.text(r.rate.frames)}") }
                r.error?.let { note("  recording: $it", Tone.FAIL) }
                note("  phone after it: ${CoolDown.read(context)}")
            }
            // Mode numbers the phone does not prepare can take the camera service down; it needs a moment to come back.
            if (t.error != null && !t.unprepared) Thread.sleep(PROVIDER_MS)
            return t
        }
        val summary = ArrayList<Pair<String, Boolean>>()
        try {
            usingCamera = true
            for (id in listOf("2", "0")) note("camera $id frame rates: ${chars(id)?.get(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.joinToString() ?: "not said"}")
            // The way that already gave photos goes first: it is there whatever the others do.
            val space = context.noBackupFilesDir.usableSpace
            val seconds = ModeRecord.seconds(space, 4000, 3000, ModeVideo.FALLBACK.fps)
            val test = File(context.noBackupFilesDir, RECORD_FILE)
            note(if (seconds > 0) "recording test: $seconds s with the whole sensor in 14-bit, up to ${seconds * 72 / 100 + 1} GB, deleted right after (${space / 1_000_000_000} GB free, ${CoolDown.read(context)})"
                else "recording test left out: only ${space / 1_000_000_000} GB of storage free, it needs 6 GB or more", if (seconds > 0) Tone.PLAIN else Tone.WARN)
            val base = try { attempt(ModeVideo.FALLBACK, false, if (seconds > 0) ModeVideo.Recording(test, seconds) else null) } finally { test.delete() }
            if (seconds > 0) summary += "4:3 at 30 fps, really recorded for $seconds s," to (base.works(ModeVideo.FALLBACK) && base.recorded?.works(ModeVideo.FALLBACK.fps) == true)
            summary += "4:3 at 30 fps (can be cut to 16:9)" to base.works(ModeVideo.FALLBACK)
            for ((what, ways) in listOf("16:9 at 30 fps" to ModeVideo.WIDE30, "16:9 at 60 fps" to ModeVideo.WIDE60)) {
                var ok = false
                val tries = ArrayList<Pair<ModeVideo.Way, ModeVideo.Take>>()
                for (w in ways) {
                    if (cancelled || ok) break
                    val t = attempt(w, false); tries += w to t; ok = t.works(w)
                }
                // Once per rate, and only when no session was prepared for it: may restart the camera service.
                val open = tries.firstOrNull { it.second.unprepared }?.first
                if (!ok && !cancelled && open != null && tries.none { ModeVideo.prepared(it.second.first?.toIntOrNull(), it.first.want) }) ok = attempt(open, true).works(open)
                summary += what to ok
            }
            SensorModeProbe.awaitCameras(manager, "2")
            val normal = ModeShot.take(context, "2", 4000, 3000, chars("2")?.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(android.graphics.ImageFormat.RAW_SENSOR).orEmpty().none { it.width == 4000 && it.height == 3000 })
            if (normal.light == null) say("the camera is not back yet: please restart the phone", Tone.FAIL) else say("the camera works normally", Tone.OK)
        } finally { usingCamera = false }
        say("result", Tone.HEAD)
        summary.forEach { (what, ok) -> note("14-bit DCG video $what: ${if (ok) "WORKS without root" else "not working"}", if (ok) Tone.OK else Tone.WARN) }
        if (cancelled) say("stopped early: not everything was tried", Tone.WARN)
        say("$DIR$name-logs.zip", Tone.OK)
        say("done", Tone.OK)
        console?.close(); console = null
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        live?.close(); live = null
        dropLiveCopy(context, job)
        main.post { logsZip = uri }
    }

    /** vivo: 50 MP on the main and tele cameras, 200 MP on the tele, see [VivoShot]. */
    private fun vivoFullSize(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        crashers = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(version(context), null).orEmpty().toSet()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = File(job, TRYING)
        write(File(job, BOOTS), "${boots(context)}".toByteArray())
        val name = "${model()}-$stamp-50mp"
        live = LiveCopy(context, job, name)
        banner(context, stamp)
        val results = StringBuilder()
        fun note(line: String, tone: Tone = Tone.PLAIN) { results.appendLine(line); say(line, tone); runCatching { write(File(job, "full-size.txt"), results.toString().toByteArray()) } }
        val gate = VivoCameraGate.create(context) ?: throw java.io.IOException("this phone has no vivo camera permission")
        var normals = emptyMap<String, VivoShot.Normal>()
        var alive = true
        /** The permission goes when the camera service restarts, and without it every size is refused. */
        fun ready(): Boolean {
            awaitService(context, "0")
            if (gate.open(false)) return true
            return gate.acquire(false).also { if (!it) note("the phone does not give the permission, the tries stop here", Tone.FAIL) }
        }
        /** One camera, one full size: every way until one works. Returns the way that did. */
        fun tryAll(rear: VivoShot.Rear, times: Int): String? {
            for ((n, way) in VivoShot.waysFor(Build.MODEL, times).withIndex()) for (size in VivoShot.sizes(VivoShot.Size2(rear.raw.width, rear.raw.height), times)) {
                if (cancelled || !alive) return null
                if (!ready()) { alive = false; return null }
                val what = "camera ${rear.id} $size ${way.name}"
                val file = File(job, "camera-${rear.id}-${size}-${n + 1}.dng")
                say(what)
                val s = guarded(what) { VivoShot.take(context, rear, way, size, normals[rear.id], file) } ?: continue
                val up = SensorModeProbe.awaitCameras(context.getSystemService(android.hardware.camera2.CameraManager::class.java), rear.id)
                val stats = s.stats
                if (way.fresh.isNotEmpty()) (way.fresh - way.taken).let { if (it.isNotEmpty()) note("  the phone did not take: ${it.joinToString()}", Tone.WARN) }
                way.facts.forEach { note("  $it") }
                way.facts.clear()
                if (stats == null) note("$what: ${s.error}" + if (up) "" else ", the camera software crashed", Tone.FAIL)
                else {
                    note("$what: ${if (s.works) "WORKS" else if (s.empty) "photos came but EMPTY, every pixel 0" else "a photo came, not proven"} (${s.photos}), ${s.fill}, " +
                        "${when (s.view) { 1 -> "same view as the normal photo"; 0 -> "view could not be compared"; else -> "shows only the centre, ${s.view}x" }}, " +
                        "colour blocks ${s.block}, ${s.exposure}" + if (up) "" else ", then the camera software crashed", if (s.works) Tone.OK else Tone.WARN)
                    note("  codes: ${codes(stats)}")
                }
                if (s.works && up) return "$size, ${way.name}"
                // Another size only helps where this one was refused, or accepted without a photo.
                if (!up || stats != null) break
            }
            return null
        }
        val found = ArrayList<String>()
        try {
            usingCamera = true
            val all = VivoShot.rear(context, leftOut(context)); val own = VivoShot.ownSensors(all); val rear = own.filter(VivoShot::worthTrying)
            (own - rear.toSet()).forEach { say("camera ${it.id}, ${it.mm} mm: every way crashed the camera software in the last test, not tried") }
            all.filter { it !in own }.forEach { say("camera ${it.id}, ${it.mm} mm: same sensor as another camera (teleconverter), not tried") }
            if (rear.isEmpty()) throw java.io.IOException("no rear camera with RAW found")
            say("normal photos of ${rear.size} rear cameras, to compare with", Tone.HEAD)
            normals = rear.associate { r ->
                val normal = if (cancelled) VivoShot.Normal(null, "stopped") else VivoShot.normal(context, r, File(job, "camera-${r.id}-normal.dng"))
                note("camera ${r.id}, ${r.mm} mm, ${r.raw}: ${normal.error ?: if (normal.view?.picture == true) "picture" else "too dark or plain to compare"}",
                    if (normal.view?.picture == true) Tone.OK else Tone.WARN)
                r.id to normal
            }
            say("vivo: asking for vivo's own-camera permission", Tone.HEAD)
            for (r in rear) {
                if (cancelled || !alive) break
                say("camera ${r.id}, ${r.mm} mm: 50 MP", Tone.HEAD)
                val way = tryAll(r, 2)
                found += "camera ${r.id}, ${r.mm} mm, 50 MP: ${way ?: "nothing worked"}"
            }
            for (r in rear.filter { it.mm in 60..140 }) {
                if (cancelled || !alive) break
                say("camera ${r.id}, ${r.mm} mm: 200 MP", Tone.HEAD)
                val way = tryAll(r, 4)
                found += "camera ${r.id}, ${r.mm} mm, 200 MP: ${way ?: "nothing worked"}"
            }
        } catch (e: java.io.IOException) {
            note("test ended early: ${e.message}", Tone.WARN)
        } finally {
            gate.release()
            usingCamera = false
            if (gate.held()) say("vivo: the permission was not put back, open this app again to retry", Tone.FAIL)
            else say("vivo: the phone's own value is back", Tone.OK)
        }
        say("result", Tone.HEAD)
        found.forEach { note(it, if (it.endsWith("nothing worked")) Tone.WARN else Tone.OK) }
        if (cancelled) say("stopped early: not everything was tried", Tone.WARN)
        say("$DIR$name-logs.zip", Tone.OK)
        say("done", Tone.OK)
        console?.close(); console = null
        trying(null)
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        live?.close(); live = null
        dropLiveCopy(context, job)
        main.post { logsZip = uri }
    }

    /** See [FullRaw]. */
    private fun fullRaw(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = File(job, TRYING)
        write(File(job, BOOTS), "${boots(context)}".toByteArray())
        val name = "${model()}-$stamp-50mp"
        live = LiveCopy(context, job, name)
        banner(context, stamp)
        // Kept across updates of the probe, unlike the other steps.
        val restarted = FullRaw.STEP in context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(RESTARTS, null).orEmpty()
        if (restarted) say("this test restarted the phone before, it does not run again", Tone.FAIL)
        else {
            crashers = emptySet()
            say("up to ${FullRaw.PHOTOS} full-size RAW photos with camera ${FullRaw.CAMERA}. Keep the phone still", Tone.HEAD)
            val others = (0..199).map { "$it" }.toSet() - FullRaw.CAMERA
            val cam = CameraApiScan.scan(context, setOf(FullRaw.CAMERA), others) {}.firstOrNull { it.id == FullRaw.CAMERA }
            if (cam == null) say("camera ${FullRaw.CAMERA} could not be read", Tone.FAIL)
            else {
                val dir = File(job, "camera2").apply { mkdirs() }
                CameraApiScan.write(listOf(cam), dir)
                usingCamera = true
                try {
                    val came = guarded(FullRaw.STEP) {
                        awaitService(context, cam.id)
                        CameraTests(context, cam, dir, ::say) { if (cancelled) throw CancellationException() }.runFullRaw(FullRaw.PHOTOS)
                    } ?: 0
                    say("result", Tone.HEAD)
                    say("50 MP RAW, camera ${cam.id}: ${FullRaw.verdict(came)}", if (came >= FullRaw.PHOTOS) Tone.OK else Tone.FAIL)
                } catch (_: CancellationException) { say("stopped early", Tone.WARN) } finally { usingCamera = false }
            }
        }
        say("$DIR$name-logs.zip", Tone.OK)
        say("done", Tone.OK)
        console?.close(); console = null
        trying(null)
        addSessionLogs(context, job)
        val uri = exportLogs(context, job, name)
        File(job, FINISHED).createNewFile()
        live?.close(); live = null
        dropLiveCopy(context, job)
        main.post { logsZip = uri }
    }

    private fun codes(s: ModeShot.Stats) = s.cell.joinToString(" | ") { "${it.min} ${it.low} <${it.middle}> ${it.high} ${it.max}" } + ", steps of ${s.step}"

    /** Ways to the DCG mode inside a session prepared for the 14-bit pair: name, keys, whether the session gets them too. */
    private fun noRootWays(): List<Triple<String, List<VendorKeyEntry>, Boolean>> {
        fun both(name: String, value: Int) = listOf(VendorKeyScope.SESSION, VendorKeyScope.REQUEST).map { VendorKeyEntry(name, VendorKeyType.INT, it, "$value") }
        val mode = both("org.codeaurora.qcamera3.sensor_meta_data.current_mode", ForcedMode.DCG)
        val session = "org.codeaurora.qcamera3.sessionParameters"
        return listOf(Triple("8000x6000 + current_mode 4 on running frames", mode, false), Triple("8000x6000 + current_mode 4 from the start", mode, true),
            Triple("8000x6000 + EnableHDRDCGMode 658948", both("$session.EnableHDRDCGMode", 658948) + both("$session.numHDRexposure", 1), true))
    }

    /** Without root: some phones let any app read Qualcomm's sensor files, which name every mode. */
    private fun copyReadableSensorModules(into: File) {
        val found = listOf("/vendor/lib64/camera", "/odm/lib64/camera", "/vendor/lib/camera")
            .flatMap { File(it).listFiles().orEmpty().toList() }.filter { "sensormodule" in it.name && it.length() in 1..4_194_304L }
        val copied = found.count { f -> runCatching { f.copyTo(File(into.apply { mkdirs() }, f.name), overwrite = true) }.isSuccess }
        if (found.isNotEmpty()) say("sensor files readable without root: $copied of ${found.size}", if (copied > 0) Tone.OK else Tone.WARN)
    }

    private fun exportLogs(context: Context, job: File, name: String): Uri =
        RootSensorScan.export(context, "$name-logs.zip", "application/zip", DIR) { RootSensorScan.zipJob(job, it) }

    /** Whole or not at all: a crash while writing keeps the previous version. */
    private fun write(file: File, bytes: ByteArray) {
        val part = File(file.path + ".part")
        part.outputStream().use { it.write(bytes); it.fd.sync() }
        check(part.renameTo(file)) { "cannot save ${file.name}" }
    }

    @Suppress("DEPRECATION")
    private fun version(context: Context) = "v" + context.packageManager.getPackageInfo(context.packageName, 0).versionCode

    /** Notes on disk what is being done; null without running it when that ended the app before. */
    private fun <T> guarded(step: String, body: () -> T): T? {
        if (step in crashers || KIND + kind(step) in crashers) { say("skipped, it crashed the last run: $step", Tone.WARN); return null }
        trying(step)
        try { return body() } finally { trying(null) }
    }

    /** Reading a camera's data can already end the app (minidump on camera 10 of a tester's phone). */
    private fun readingStep(id: String, body: () -> Any?): Any? = "reading camera $id".let { if (it in crashers && it in told) null else { told += it; guarded(it, body) } }
    private val told = HashSet<String>()

    private fun trying(step: String?) {
        val file = tryingFile ?: return
        runCatching { if (step == null) file.delete() else file.outputStream().use { it.write(step.toByteArray()); it.fd.sync() } }
    }

    private fun attemptStep(a: SensorModeProbe.Attempt) = "camera ${a.cameraId} ${a.size} ${a.route.text}"

    /** The app's own log of this run (RawLens's session files), crash included. */
    private fun addSessionLogs(context: Context, job: File) {
        val from = runCatching { SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).parse(job.name)!!.time }.getOrDefault(0L)
        LogcatFileWriter.sessions(context).filter { it.lastModified() >= from }
            .forEach { f -> runCatching { f.copyTo(File(job, "log/${f.name}"), overwrite = true) } }
    }

    /**
     * A run the app or phone did not survive: the reason Android gives, the log, every result and the lens profile
     * so far go to Downloads. The step that ran is left out next time. Also covers a crash outside a run.
     */
    @Synchronized private fun recoverUnfinished(context: Context, error: String? = null) {
        // Does nothing unless a run that was killed still holds it.
        VivoCameraGate.create(context)?.release()
        val root = File(context.noBackupFilesDir, "probe")
        val jobs = root.listFiles().orEmpty().filter { it.isDirectory && !File(it, FINISHED).exists() }.sortedBy { it.name }
        val ends = File(root, "ends")
        val end = CrashRecord.collect(context, ends)
        val crashed = end?.appFault == true
        val job = jobs.lastOrNull() ?: if (crashed) File(root, SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())).apply { mkdirs() } else null
        if (job != null && ends.isDirectory) ends.copyRecursively(File(job, "crash"), overwrite = true)
        ends.deleteRecursively()
        for (j in jobs.ifEmpty { listOfNotNull(job) }) runCatching {
            val step = File(j, TRYING).takeIf(File::isFile)?.readText()
            // Android records nothing useful when the phone itself goes down.
            val restarted = File(j, BOOTS).takeIf(File::isFile)?.readText()?.toIntOrNull()?.let { it != boots(context) } == true
            val why = if (restarted) "the whole phone restarted" else if (j == job) error ?: end?.text else null
            say("last run did not finish: ${why ?: "no reason known (the phone may have restarted)"}" + (step?.let { ", during: $it" } ?: ""), Tone.WARN)
            if (step != null && (restarted || end == null || crashed)) context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).let { p ->
                val key = version(context)
                p.edit().putStringSet(key, p.getStringSet(key, null).orEmpty() + step + (if (restarted) setOf(KIND + kind(step)) else emptySet()))
                    .apply { if (restarted) putStringSet(RESTARTS, p.getStringSet(RESTARTS, null).orEmpty() + step) }.commit()
                say("the next run leaves that step out")
            }
            // A crash outside a run has no start time in its name that fits: take the newest logs.
            if (jobs.isEmpty()) LogcatFileWriter.sessions(context).takeLast(2).forEach { f -> runCatching { f.copyTo(File(j, "log/${f.name}"), overwrite = true) } }
            else addSessionLogs(context, j)
            val name = "${model()}-${j.name}-interrupted"
            File(j, PROFILE).takeIf(File::isFile)?.let { p ->
                val uri = RootSensorScan.export(context, "$name-lens-profile.zip", "application/zip", DIR) { it.write(p.readBytes()) }
                main.post { profileZip = uri; onChange?.invoke() }
                say("the lenses it had found: $DIR$name-lens-profile.zip", Tone.OK)
            }
            val uri = exportLogs(context, j, name)
            File(j, FINISHED).createNewFile()
            dropLiveCopy(context, j)
            main.post { logsZip = uri; onChange?.invoke() }
            say("crash and log saved: $DIR$name-logs.zip. Please share it", Tone.OK)
        }.onFailure { Log.e("ProbeSession", "could not save ${j.name}", it); say("could not save the last run: $it", Tone.FAIL) }
    }

    /** Texts of the runs before the break go into the new ZIP as well, the camera tests to where this run looks for them. */
    private fun takeOver(root: File, job: File) {
        val last = root.listFiles().orEmpty().filter { it.isDirectory && it != job && File(it, "console.txt").isFile && File(it, BOOTS).isFile }.maxByOrNull { it.name } ?: return
        runCatching {
            File(last, "camera2").takeIf(File::isDirectory)?.copyRecursively(File(job, "camera2"), overwrite = true)
            last.listFiles().orEmpty().filter { it.isDirectory && it.name.startsWith("before-") }.forEach { it.copyRecursively(File(job, it.name), overwrite = true) }
            val into = File(job, "before-${last.name}").apply { mkdirs() }
            for (name in listOf("console.txt", "probe-results.txt", PROFILE, "log", "crash")) File(last, name).takeIf(File::exists)?.copyRecursively(File(into, name), overwrite = true)
        }.onFailure { say("the earlier run's texts could not be copied: $it", Tone.WARN) }
    }

    private fun model() = "${Build.MANUFACTURER}-${Build.MODEL}".replace(Regex("[^A-Za-z0-9._-]+"), "_")

    private fun banner(context: Context, stamp: String): String {
        val memory = ActivityManager.MemoryInfo().also { context.getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
        val soc = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
        val kernel = System.getProperty("os.version").orEmpty()
        say("RawLens Probe ${context.packageManager.getPackageInfo(context.packageName, 0).versionName} on Linux $kernel ${System.getProperty("os.arch")}", Tone.HEAD)
        say("machine: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
        say("soc: $soc, ${Runtime.getRuntime().availableProcessors()} cores, ${memory.totalMem / (1024 * 1024)} MiB RAM")
        say("android: ${Build.VERSION.RELEASE}, sdk ${Build.VERSION.SDK_INT}, patch ${Build.VERSION.SECURITY_PATCH}")
        say("build: ${Build.FINGERPRINT}")
        return "RawLens Probe $stamp\nmodel=${Build.MANUFACTURER} ${Build.MODEL} device=${Build.DEVICE} " +
            "sdk=${Build.VERSION.SDK_INT}\nsoc=$soc\nfingerprint=${Build.FINGERPRINT}\nkernel=$kernel\n"
    }

    private fun describe(c: CameraApiScan.Camera) {
        val d = c.device
        say("camera ${c.id}: ${if (c.isPublic) "public" else "HIDDEN"} ${d.facing ?: "?"} array ${d.pixelArray ?: "?"}" +
            " RAW ${if (d.rawHidden) "not listed, trying " else ""}${d.rawSizes.joinToString(" ").ifEmpty { "none" }}" +
            (if (d.physicalIds.isEmpty()) "" else " = ${d.physicalIds.joinToString("+")}"))
        if (d.maxResRawSizes.isNotEmpty()) say("camera ${c.id}:   max-resolution RAW ${d.maxResRawSizes.joinToString(" ")}")
        d.vendorRawSizes.filterKeys { it !in d.rawSizes }.forEach { (size, key) -> say("camera ${c.id}:   vendor RAW $size ($key)") }
        if (d.sensorModes.isNotEmpty()) say("camera ${c.id}:   ${d.sensorModes.size} sensor modes in the vendor table")
        c.native?.let { n -> say("camera ${c.id}:   ${n.size} vendor tags by number, ${c.values.keys.count { k -> !k.startsWith("android.") }} read by name") }
        if (d.hints.isNotEmpty()) say("camera ${c.id}:   ${d.hints.size} vendor keys about sensor modes")
    }

    private fun cameraTests(context: Context, cameras: List<CameraApiScan.Camera>, dir: File, what: String, tests: CameraTests.() -> Unit) {
        usingCamera = true
        try {
            for (cam in cameras) try {
                if (journal?.has("$what of camera ${cam.id}") == true) { say("camera ${cam.id}: $what done before the break"); continue }
                rest(context)
                guarded("$what of camera ${cam.id}") {
                    awaitService(context, cam.id)
                    fun run() = CameraTests(context, cam, dir, ::say) { if (cancelled) throw CancellationException() }.tests()
                    // The last lens try can leave the service dying: the first camera then loses its test (Xiaomi 14).
                    try { run() } catch (e: IllegalStateException) {
                        if (e is CancellationException || "HAL closed" !in e.message.orEmpty()) throw e
                        say("camera ${cam.id}: ${e.message}, once more", Tone.WARN)
                        Thread.sleep(PROVIDER_MS)
                        awaitService(context, cam.id)
                        run()
                    }
                    say("camera ${cam.id}: tests done", Tone.OK)
                    runCatching { journal?.add("$what of camera ${cam.id}") }
                }
            } catch (e: CancellationException) { throw e } catch (e: Throwable) {
                say("camera ${cam.id}: ${e.message ?: e}", Tone.FAIL)
            }
        } catch (_: CancellationException) {
        } finally {
            usingCamera = false
        }
    }

    private fun awaitService(context: Context, id: String) {
        if (!SensorModeProbe.awaitCameras(context.getSystemService(android.hardware.camera2.CameraManager::class.java), id))
            say("camera $id: the phone's camera service had stopped, waited for it", Tone.WARN)
    }

    private fun rootScan(job: File): Boolean {
        say("root: asking for su (allow it in the root manager for the full scan)", Tone.HEAD)
        return try {
            RootSensorScan.collectWithRoot(job) { say("root: $it") }
            say("root: driver scan collected", Tone.OK)
            true
        } catch (e: Exception) {
            say("root: not available, going on without it (${e.message?.trim()})", Tone.WARN)
            say("root: KernelSU and APatch hide su until this app is allowed in their manager")
            // Readable by every app; the report keeps only the camera lines and the ZIP leaves this file out.
            if (!File(job, "props.txt").exists()) runCatching {
                File(job, "props.txt").outputStream().use { out -> ProcessBuilder("getprop").start().inputStream.use { it.copyTo(out) } }
            }
            false
        }
    }

    /** Pictures are the proof, so a black room gives no answers. Waits a while for light, then goes on anyway. */
    private fun waitForLight(context: Context, publicIds: Set<String>): Boolean {
        val id = publicIds.firstOrNull() ?: return true
        usingCamera = true
        try {
            repeat(LIGHT_TRIES) { n ->
                if (cancelled) return true
                val r = SensorModeProbe.reach(context, id, listOf(id)) {}
                val view = r.baseline?.view ?: return true
                if (view.picture) {
                    say("light: camera $id sees a picture", Tone.OK)
                    return true
                }
                if (n == 0) say("light: too dark or too plain. Point the back camera at something bright with detail; waiting", Tone.WARN)
            }
        } finally { usingCamera = false }
        say("light: still too dark, going on: most routes will stay unproven", Tone.WARN)
        return false
    }

    /**
     * Finds how each camera opens, as RawLens does: directly, or through the logical camera it belongs to ("0/5").
     * Some phones list no family, so the first public camera on the same side is tried as a parent too.
     */
    private fun openCameras(context: Context, cameras: List<CameraApiScan.Camera>): Map<String, SensorModeProbe.Reach> {
        say("open: trying each camera directly and through its logical camera", Tone.HEAD)
        val manager = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        val out = LinkedHashMap<String, SensorModeProbe.Reach>()
        val listed = cameras.filter { it.isPublic }.map { it.id to it.device.facing }
        val doors = leftOutParents(context)
        if (doors.isNotEmpty() && cameras.any { !it.isPublic })
            say("camera ${doors.joinToString { it.first }}: left out, used only as the way in to hidden cameras")
        usingCamera = true
        try {
            // A public camera must open: one that did not gets a second chance once the others are done.
            for ((cam, again) in cameras.map { it to false } + cameras.filter { it.isPublic }.map { it to true }) {
                if (cancelled) break
                if (cam.device.rawSizes.isEmpty() || again && out[cam.id]?.baseline != null) continue
                rest(context)
                if (again) { say("camera ${cam.id}: is public and should open, trying again"); Thread.sleep(3000) }
                val declared = cameras.filter { cam.id in it.device.physicalIds }.sortedBy { !it.isPublic }.map { it.id }
                val guess = CameraApiScan.likelyParent(cam.id, cam.device.facing, listed, doors)
                val parents = if (cam.isPublic && declared.isEmpty() || cam.device.physicalIds.isNotEmpty()) emptyList()
                    else (declared + guess).distinct().take(2)
                val routes = SensorModeProbe.routesTo(cam.id, parents) { id -> try { manager.getCameraCharacteristics(id); true } catch (_: Throwable) { false } }
                guarded("opening camera ${cam.id}") { out[cam.id] = SensorModeProbe.reach(context, cam.id, routes) { r ->
                    val state = when {
                        r.baseline == null -> r.error
                        r.baseline.view?.picture == true -> "picture, %.0f fps".format(Locale.US, r.baseline.fps)
                        else -> "frames, too dark or plain to see a picture"
                    }
                    say("  ${r.cameraId}: $state", if (r.baseline == null) Tone.FAIL else if (r.baseline.view?.picture == true) Tone.OK else Tone.WARN)
                } }
                out[cam.id]?.photo?.let { say("camera ${cam.id}: photos beside a preview are tried on ${it.cameraId}, the rest on ${out[cam.id]?.cameraId}") }
                out[cam.id]?.baseline?.let { b ->
                    if (b.company) say("camera ${cam.id}: gives RAW only beside a running preview, tested that way")
                    if (cam.device.rawHidden) say("camera ${cam.id}: lists no RAW, but delivers it (${cam.device.rawSizes.first()})" +
                        if (SamsungRawCompatibility.takesHidden) ". RawLens uses it by itself" else "", Tone.OK)
                    val white = runCatching { manager.getCameraCharacteristics(cam.id).get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) }.getOrNull() ?: 1023
                    if (b.view?.picture != true || b.levels.let { it != null && it.max - it.min < white / 4 }) dim += cam.id else dim -= cam.id
                }
                if (out[cam.id]?.baseline == null) say("camera ${cam.id}: opens in no way, its modes are not tried", Tone.WARN)
            }
        } finally { usingCamera = false }
        if (dim.isNotEmpty()) say("camera ${dim.joinToString()}: little light, point the phone at something bright with detail", Tone.WARN)
        return out
    }

    /**
     * Public cameras left out by choice, with the side they face: not tested, but still the way to a hidden lens. On a Galaxy S26
     * Ultra (2026-12-25) the main and both tele lenses were ticked, camera 0 was not, and none of them opened.
     */
    private fun leftOutParents(context: Context): List<Pair<String, String>> {
        val broken = context.getSharedPreferences(CAMERAS, Context.MODE_PRIVATE).getStringSet(UNREADABLE, null).orEmpty() +
            crashers.mapNotNull { CAMERA_STEP.matchEntire(it)?.groupValues?.get(2) }
        val manager = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        return (leftOut(context) - broken).filter { it in CameraApiScan.publicIds(context) }.mapNotNull { id ->
            val side = try { manager.getCameraCharacteristics(id).get(android.hardware.camera2.CameraCharacteristics.LENS_FACING) } catch (_: Throwable) { null }
            when (side) { 0 -> id to "FRONT"; 1 -> id to "BACK"; else -> null }
        }
    }

    /** Without the sizes that could restart the whole phone, see [SensorModeProbe.dangerous]. */
    private fun harmless(context: Context, all: List<SensorModeProbe.Attempt>, devices: Map<String, CameraDumpParser.Device>): List<SensorModeProbe.Attempt> {
        val restarts = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(RESTARTS, null).orEmpty()
        val samsung = android.os.Build.MANUFACTURER.equals("samsung", ignoreCase = true)
        val (out, kept) = all.partition { a ->
            SensorModeProbe.dangerous(a, devices[a.cameraId.substringAfterLast('/')]?.rawHidden == true, samsung, SamsungRawCompatibility.exynos, restarts) }
        if (out.isNotEmpty()) say("left out, they can restart the whole phone: " +
            out.map { "camera ${it.cameraId} ${it.size}" }.distinct().joinToString(), Tone.WARN)
        return kept
    }

    /** Each hidden lens once: direct ids of single sensors before logical ones that only repeat them. */
    private fun hiddenOutcomes(cameras: List<CameraApiScan.Camera>, reach: Map<String, SensorModeProbe.Reach>): List<SensorModeProbe.Outcome> {
        val seen = HashMap<String, String>()
        return cameras.filter { !it.isPublic && reach[it.id]?.baseline != null }.sortedBy { it.device.physicalIds.size }.mapNotNull { c ->
            val twin = seen.putIfAbsent(c.device.lensKey, c.id)
            if (twin != null) { say("camera ${c.id}: same lens as camera $twin (${c.device.focalMm} mm), left out"); return@mapNotNull null }
            val r = reach.getValue(c.id)
            val size = c.device.rawSizes.maxBy { it.width.toLong() * it.height }
            val route = RootSensorScan.Route(if (r.cameraId == c.id) "open camera ${c.id} directly" else "open camera ${r.cameraId}")
            val candidate = RootSensorScan.Candidate("HAL id ${c.id}", RootSensorScan.NO_MODE, "hidden camera", "camera hidden from apps",
                listOf(route), emptyList(), listOf(c.id), size)
            val seenPicture = r.baseline?.view?.picture == true
            SensorModeProbe.Outcome(SensorModeProbe.Attempt(candidate, route, r.cameraId, size, false),
                if (seenPicture) SensorModeProbe.Verdict.WORKS else SensorModeProbe.Verdict.UNCONFIRMED,
                if (seenPicture) "hidden camera delivers a real picture" else "hidden camera delivers frames, too dark or plain to check",
                fps = r.baseline?.fps ?: 0f, modeValues = r.baseline?.modeValues.orEmpty(), crop = 0, block = r.baseline?.block ?: 0)
        }
    }

    private fun probe(context: Context, planned: List<SensorModeProbe.Attempt>, baselines: Map<String, SensorModeProbe.Baseline?>,
                      check: (SensorModeProbe.Outcome) -> SensorModeProbe.Outcome,
                      onSave: (List<SensorModeProbe.Outcome>) -> Unit): List<SensorModeProbe.Outcome> {
        fun bad(a: SensorModeProbe.Attempt) = attemptStep(a).let { it in crashers || KIND + kind(it) in crashers }
        val attempts = planned.filterNot(::bad)
        planned.filter(::bad).map(::attemptStep).distinct().forEach { say("skipped, it crashed the last run: $it", Tone.WARN) }
        say("probe: up to ${attempts.size} routes to try, a few seconds each", Tone.HEAD)
        val outcomes = ArrayList<SensorModeProbe.Outcome>()
        if (attempts.isEmpty() || cancelled) return outcomes
        usingCamera = true
        val before = attempts.mapNotNull { a -> journal?.checked(a)?.let { a to it } }.toMap()
        if (before.isNotEmpty()) say("probe: up to ${before.size} of them were answered before the break")
        // Not saved one by one, but before anything new is tried.
        var kept = false
        fun saveKept() { if (kept) { kept = false; runCatching { onSave(outcomes) } } }
        try {
            SensorModeProbe.run(context, attempts, baselines, earlier = { a -> if (a in before) journal?.raw(a) else null },
                restDue = { restDue(context) }, rest = { saveKept(); rest(context) }, onOutcome = answer@{ raw ->
                before[raw.attempt]?.let { outcomes += it; kept = true; return@answer }
                val o = check(raw)
                trying(null)
                outcomes += o
                runCatching { journal?.add(raw, o) }.onFailure { Log.w("ProbeSession", "journal", it) }
                runCatching { onSave(outcomes) }.onFailure { say("could not save this result: $it", Tone.WARN) }
                say("  ${o.note}", when (o.verdict) {
                    SensorModeProbe.Verdict.WORKS -> Tone.OK
                    SensorModeProbe.Verdict.UNCONFIRMED -> Tone.WARN
                    SensorModeProbe.Verdict.FAILED -> Tone.FAIL
                })
            }) { line ->
                saveKept()
                if (cancelled) throw CancellationException()
                // "3/40 ...": the number names the attempt.
                line.substringBefore('/').toIntOrNull()?.let { n -> attempts.getOrNull(n - 1) }?.let { trying(attemptStep(it)) }
                kernel?.take()
                say("probe $line")
            }
        } catch (_: CancellationException) {
        } finally {
            saveKept()
            usingCamera = false
        }
        return outcomes
    }

    /** Apps the phone trusts with more cameras, read from the phone itself: system properties and camera config files. */
    private fun trustedApps(job: File?): List<String> {
        val props = runCatching { ProcessBuilder("getprop").redirectErrorStream(true).start().let { p ->
            p.inputStream.bufferedReader().readText().also { p.waitFor() } } }.getOrDefault("")
        val files = listOf("/odm/etc/camera", "/vendor/etc/camera", "/product/etc/camera", "/system_ext/etc/camera", "/my_product/etc/camera").flatMap { dir ->
            File(dir).walkTopDown().maxDepth(4).filter { it.isFile && it.extension in setOf("json", "xml", "txt", "cfg", "conf") && it.length() < 262_144 }.toList() }
        // As root the same files were packed, readable or not. A tar holds them as they are.
        val packed = job?.let { File(it, "camera-config.tar") }?.takeIf { it.isFile && it.length() < 48_000_000 }
        return (CallerNames.inProperties(props) + (files + listOfNotNull(packed)).flatMap { f ->
            runCatching { CallerNames.inConfig(f.readText(Charsets.ISO_8859_1)) }.getOrDefault(emptyList()) }).distinct()
    }

    private fun ownCameraApps(context: Context): List<String> =
        context.packageManager.queryIntentActivities(android.content.Intent("android.media.action.IMAGE_CAPTURE"), 0)
            .filter { it.activityInfo.applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_SYSTEM != 0 }.map { it.activityInfo.packageName }

    /**
     * Opens the cameras under the names of apps the phone trusts ([CallerNames]): cameras that appear or open only then, and
     * full sizes that were refused. The name only changes what this app says about itself, until the end of this step.
     */
    private fun callerTries(context: Context, job: File, cameras: List<CameraApiScan.Camera>, reach: Map<String, SensorModeProbe.Reach>,
                            attempts: List<SensorModeProbe.Attempt>, baselines: Map<String, SensorModeProbe.Baseline?>,
                            devices: MutableMap<String, CameraDumpParser.Device>, vendorTags: Set<String>, check: (SensorModeProbe.Outcome) -> SensorModeProbe.Outcome,
                            before: List<SensorModeProbe.Outcome>, save: (List<SensorModeProbe.Outcome>) -> Unit): List<SensorModeProbe.Outcome> {
        say("app names: opening the cameras as an app this phone trusts", Tone.HEAD)
        val listed = trustedApps(job)
        say("app names: on this phone's own lists: ${listed.take(20).joinToString().ifEmpty { "none found" }}" + if (listed.size > 20) " and ${listed.size - 20} more" else "")
        val own = ownCameraApps(context)
        val off = namesOff(context)
        val names = CallerNames.plan(Build.MANUFACTURER, own, listed, context.packageName, off = off)
        (CallerNames.plan(Build.MANUFACTURER, own, listed, context.packageName) - names.toSet()).takeIf { it.isNotEmpty() }
            ?.let { say("app names: switched off in \"App names\", not tried: ${it.joinToString()}") }
        if (names.isEmpty()) return emptyList()
        val real = context.getSystemService(android.hardware.camera2.CameraManager::class.java)
        val known = cameras.map { it.id }.toMutableSet()
        val publicBefore = cameras.filter { it.isPublic }.map { it.id }.toSet()
        val first = cameras.firstOrNull { it.isPublic && reach[it.id]?.baseline != null }?.id ?: return emptyList()
        val shut = cameras.filter { it.device.physicalIds.isEmpty() && it.device.rawSizes.isNotEmpty() && reach[it.id]?.baseline == null }
        val found = ArrayList<SensorModeProbe.Outcome>()
        val until = SystemClock.elapsedRealtime() + CALLER_MS - restedMs
        try {
            for ((n, name) in names.withIndex()) {
                if (cancelled) break
                if (SystemClock.elapsedRealtime() - restedMs > until) { say("app names: out of time, the rest is left out"); break }
                val manager = PackageSpoof.cameraManager(context, real, name)
                if (!PackageSpoof.active(name)) { say("app names: this phone does not let an app change its name, none can be tried", Tone.FAIL); break }
                val asOther = object : android.content.ContextWrapper(context) {
                    override fun getSystemService(service: String): Any? = if (service == Context.CAMERA_SERVICE) manager else super.getSystemService(service)
                }
                usingCamera = true
                val opens = try { guarded("opening as $name") { SensorModeProbe.reach(asOther, first, listOf(reach.getValue(first).cameraId)) {} } } finally { usingCamera = false }
                if (opens?.baseline == null) { say("  $name: the phone refuses this name${opens?.error?.let { " ($it)" }.orEmpty()}", Tone.FAIL); continue }
                say("  $name: the camera opens", Tone.OK)
                val ids = CameraApiScan.publicIds(asOther) - leftOut(context)
                (ids - publicBefore).takeIf { it.isNotEmpty() }?.let { say("  $name: now also lists camera ${it.joinToString()}", Tone.OK) }
                val fresh = CameraApiScan.scan(asOther, ids, leftOut(context) + known, ::readingStep) {}.filter { it.id !in known }
                known += fresh.map { it.id }
                fresh.forEach { devices[it.id] = it.device }
                // Marked hidden: without the name RawLens does not see them.
                val tries = (fresh + if (n == 0) shut else emptyList()).map { CameraApiScan.Camera(it.id, false, it.chars, it.values, it.native, it.device) }
                var bases = baselines
                var full = emptyList<SensorModeProbe.Attempt>()
                if (tries.isNotEmpty()) {
                    val opened = openCameras(asOther, tries)
                    // These cameras were not there when the full sizes were planned.
                    full = SensorModeProbe.fullSizes(tries.filter { opened[it.id]?.baseline != null }.map { it.device }, vendorTags, opened)
                        .filter { SensorModeProbe.offered(asOther, it) }.let { harmless(context, it, devices) }
                    bases = baselines + opened.values.flatMap { listOfNotNull(it, it.photo) }.associate { it.cameraId to it.baseline }
                    found += hiddenOutcomes(tries, opened).map { o -> o.copy(attempt = o.attempt.copy(
                        route = o.attempt.route.copy(text = "${o.attempt.route.text} as $name", callerPackage = name))) }
                    save(before + found)
                }
                val sizes = SensorModeProbe.asCaller(name, full, before + found) + SensorModeProbe.asCaller(name, attempts, before + found)
                val soFar = found.toList()
                if (sizes.isNotEmpty()) found += probe(asOther, sizes, bases, { raw ->
                    // A camera service that restarted has forgotten the name.
                    if (raw.note == SensorModeProbe.CRASHED) PackageSpoof.cameraManager(context, real, name)
                    check(raw)
                }) { save(before + soFar + it) }
            }
        } finally {
            PackageSpoof.restore(context)
            say("app names: back to this app's own name")
        }
        return found
    }

    /**
     * vivo gives sizes it does not list (50 and 200 MP) only to its own camera app. This holds that permission while the
     * routes that failed are tried again, as RawLens does for its photo lenses. The value is system-wide: it is noted on
     * disk first and put back afterwards, or at the next start when the app was killed.
     */
    private fun vivoTries(context: Context, attempts: List<SensorModeProbe.Attempt>, vcf: Boolean,
                          baselines: Map<String, SensorModeProbe.Baseline?>, check: (SensorModeProbe.Outcome) -> SensorModeProbe.Outcome,
                          before: List<SensorModeProbe.Outcome>, save: (List<SensorModeProbe.Outcome>) -> Unit): List<SensorModeProbe.Outcome> {
        if (attempts.isEmpty() || cancelled) return emptyList()
        val gate = VivoCameraGate.create(context) ?: return emptyList()
        if (vcf && gate.hasVcf()) { say("vivo: the VCF value was already set, no second round needed"); return emptyList() }
        say("vivo: asking for vivo's own-camera permission${if (vcf) " with the VCF value" else ""}, for sizes the phone keeps to itself", Tone.HEAD)
        try {
            if (!gate.acquire(vcf)) { say("vivo: the phone refused it", Tone.WARN); return emptyList() }
            say("vivo: permission held", Tone.OK)
            val found = probe(context, attempts, baselines, { raw ->
                // The permission does not outlive the camera service (X100 Ultra): without this every later size is refused.
                if (raw.note == SensorModeProbe.CRASHED || !gate.open(vcf))
                    if (gate.acquire(vcf)) say("vivo: the camera service restarted, permission taken again", Tone.WARN)
                    else say("vivo: the permission is gone, the next results say nothing about full size", Tone.FAIL)
                check(raw)
            }) { save(before + it) }
            if (vcf && found.any { it.verdict == SensorModeProbe.Verdict.WORKS && SensorModeProbe.usable(it) })
                say("these lenses need RawLens's vivo camera access set to \"${VivoCameraGate.Mode.ON_VCF.label}\"", Tone.WARN)
            return found
        } finally {
            gate.release()
            if (gate.held()) say("vivo: the permission was not put back, open this app again to retry", Tone.FAIL)
            else say("vivo: the phone's own value is back", Tone.OK)
        }
    }

    /**
     * Lens profile ZIP for RawLens's own import. Only proven lenses when there are any, else the
     * unconfirmed ones with a "?" in their name; null when nothing answered.
     */
    private fun lensProfile(context: Context, outcomes: List<SensorModeProbe.Outcome>, rooted: Boolean,
                            devices: Map<String, CameraDumpParser.Device>, say: (String, Tone) -> Unit): ByteArray? =
        foundLenses(outcomes, rooted, devices, say).takeIf { it.isNotEmpty() }?.let { encodeProfile(context, it, say) }

    private fun found(number: Int, o: SensorModeProbe.Outcome, mark: String, devices: Map<String, CameraDumpParser.Device>, good: Boolean): Found {
        val focal = devices[o.attempt.cameraId.substringAfterLast('/')]?.focalMm ?: 0
        return Found(number, o, SensorModeProbe.zoomOf(o, focal), SensorModeProbe.numbered(mark + SensorModeProbe.tagOf(o), number), focal, good)
    }

    private fun foundLenses(outcomes: List<SensorModeProbe.Outcome>, rooted: Boolean, devices: Map<String, CameraDumpParser.Device>,
                            say: (String, Tone) -> Unit): List<Found> {
        val (store, profileOnly) = outcomes.partition(SensorModeProbe::usable)
        profileOnly.filter { it.verdict == SensorModeProbe.Verdict.WORKS }.forEach {
            say((if (SensorModeProbe.stopped(it)) "no lens, the picture stops after ${it.frames} frame: " else "found, but RawLens cannot use it yet: ") + "${SensorModeProbe.tagOf(it)} on camera ${it.attempt.cameraId}, ${it.attempt.route.text}", Tone.OK)
        }
        val works = store.filter { it.verdict == SensorModeProbe.Verdict.WORKS }
        val found = works.ifEmpty { store.filter {
            // A blindly tried number that showed nothing is not even a maybe.
            it.verdict == SensorModeProbe.Verdict.UNCONFIRMED && it.attempt.candidate.why != RootSensorScan.BLIND_WHY &&
                it.attempt.candidate.feature == null } }.distinctBy { it.attempt.slot }
            // The same sensor mode of the same lens, reached in two ways, is one lens.
            .distinctBy { o -> o.modeValues["com.qti.sensorbps.mode_index"]?.let { m ->
                (o.modeValues["android.logicalMultiCamera.activePhysicalId"] ?: o.attempt.cameraId.substringAfterLast('/')) + " $m ${o.attempt.size}" } ?: o.attempt.slot }
        if (found.isEmpty()) {
            say("no route answered: no lens profile for this phone" +
                if (rooted) " (root-only switches are in the report)" else "", Tone.WARN)
            return emptyList()
        }
        if (works.isEmpty()) say("nothing proven: the profile holds unconfirmed lenses, marked ?", Tone.WARN)
        return found.mapIndexed { n, o -> found(n + 1, o, if (works.isEmpty()) "?" else "", devices, true) }
    }

    private fun encodeProfile(context: Context, lenses: List<Found>, say: (String, Tone) -> Unit): ByteArray {
        // The shared stores write this app's own preferences, which exist only to be exported.
        fun prefs(store: String) = context.getSharedPreferences(store, Context.MODE_PRIVATE)
        LensProfilesBackup.stores.forEach { prefs(it).edit().clear().commit() }
        for (f in lenses) {
            val o = f.outcome
            val lens = SensorModeProbe.addLens(context, o, f.tag, f.focalMm)
            say("lens ${lens.switcherLabel} on camera ${lens.baseCameraId}: ${o.attempt.size}, ${o.attempt.route.text}", Tone.OK)
        }
        // No lens selection inside: RawLens then runs its own lens setup, which knows every route.
        return LensProfilesBackup.encode(LensProfilesBackup.stores.associateWith { prefs(it).all })
            .also { LensProfilesBackup.decode(it.inputStream()) }
    }
}
