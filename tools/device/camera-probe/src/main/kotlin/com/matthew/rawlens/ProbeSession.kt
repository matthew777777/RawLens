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
    /** In front of a [kind] that restarted the whole phone. */
    private const val KIND = "kind: "
    /** Steps that restarted the whole phone, kept across probe updates. */
    private const val RESTARTS = "restarts"
    private const val LIGHT_TRIES = 12
    private const val MODE_INDEX = "com.qti.sensorbps.mode_index"
    /** The provider needs a moment to go down before waiting for it to come up makes sense. */
    private const val PROVIDER_MS = 2500L
    private val main = Handler(Looper.getMainLooper())

    /** Main thread only, like [onChange]. */
    val lines = ArrayList<Line>()
    var running = false; private set
    var logsZip: Uri? = null; private set
    var profileZip: Uri? = null; private set
    var onChange: (() -> Unit)? = null

    @Volatile private var cancelled = false
    @Volatile private var usingCamera = false
    private var started = 0L
    private var console: Writer? = null
    private var consoleFile: java.io.FileOutputStream? = null
    /** Steps that ended the app before, with this version: left out, so the next run gets past them. */
    private var crashers = emptySet<String>()
    private var tryingFile: File? = null
    /** Cameras that saw too little light to compare their modes. */
    private val dim = LinkedHashSet<String>()

    fun start(context: Context, forced: Boolean = false) {
        if (running) return
        running = true; cancelled = false; logsZip = null; profileZip = null
        lines.clear(); onChange?.invoke()
        val app = context.applicationContext
        Thread({
            var failed: Throwable? = null
            try { if (forced) forcedModes(app) else run(app) } catch (e: Throwable) {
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

    private fun run(context: Context) {
        started = SystemClock.elapsedRealtimeNanos()
        val root = File(context.noBackupFilesDir, "probe")
        recoverUnfinished(context)
        crashers = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(version(context), null).orEmpty().toSet()
        dim.clear()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val job = File(root, stamp).apply { mkdirs() }
        consoleFile = File(job, "console.txt").outputStream()
        console = consoleFile!!.bufferedWriter()
        tryingFile = File(job, TRYING)
        val name = "${model()}-$stamp"
        write(File(job, BOOTS), "${boots(context)}".toByteArray())
        live = LiveCopy(context, job, name)

        val header = banner(context, stamp)
        val space = job.usableSpace / (1024 * 1024)
        if (space < 300) say("storage: only $space MB free, the results may not be saved. Please make room and run again", Tone.WARN)
        say("camera: enumerating camera ids", Tone.HEAD)
        val publicIds = CameraApiScan.publicIds(context)
        val cameras = CameraApiScan.scan(context, publicIds, ::describe)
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
        val candidates = RootSensorScan.candidates(inputs) + RootSensorScan.featureCandidates(inputs) +
            RootSensorScan.blindCandidates(inputs, publicIds)
        val devices = cameras.associate { it.id to it.device }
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
        }.map { it.copy(cameraId = reach.getValue(it.cameraId).idFor(it)) }.filter { SensorModeProbe.offered(context, it) }
            // Nothing checks such a size before the camera driver gets it: last, after everything harmless is saved.
            .sortedBy { it.unlistedSize && devices[it.cameraId.substringAfterLast('/')]?.rawHidden == true }
            .let { all ->
                val restarts = context.getSharedPreferences(CRASHERS, Context.MODE_PRIVATE).getStringSet(RESTARTS, null).orEmpty()
                val samsung = android.os.Build.MANUFACTURER.equals("samsung", ignoreCase = true)
                val (out, kept) = all.partition { a ->
                    SensorModeProbe.dangerous(a, devices[a.cameraId.substringAfterLast('/')]?.rawHidden == true, samsung, restarts) }
                if (out.isNotEmpty()) say("left out, they can restart the whole phone: " +
                    out.map { "camera ${it.cameraId} ${it.size}" }.distinct().joinToString(), Tone.WARN)
                kept
            }
        val hidden = hiddenOutcomes(cameras, reach)
        // After every answer, so a crash loses at most the route that caused it.
        fun save(all: List<SensorModeProbe.Outcome>) {
            write(File(job, "probe-results.txt"), all.joinToString("\n\n", postfix = "\n") { o ->
                "${o.verdict} camera ${o.attempt.cameraId} ${o.attempt.size}\n  ${o.attempt.label}\n  ${o.note}\n" +
                    "  frames ${o.frames}, ${"%.1f".format(Locale.US, o.fps)} fps, mode keys ${o.modeValues}" +
                    if (o.details.isEmpty()) "" else "\n  pixels: ${o.details}"
            }.toByteArray())
            if (all.lastOrNull()?.verdict.let { it != null && it != SensorModeProbe.Verdict.FAILED })
                lensProfile(context, all, rooted, devices) { _, _ -> }?.let { write(File(job, PROFILE), it) }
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

        if (!cancelled) {
            say("buffers: how many frames a burst can hold. The lens search is done, Stop loses only this part", Tone.HEAD)
            // Hidden cameras that do not open directly cannot be measured here.
            cameraTests(context, cameras.filter { it.id !in repeats && (it.isPublic || reach[it.id]?.cameraId == it.id) }, File(job, "camera2"), "buffers") { runBuffers() }
        }

        say("saving", Tone.HEAD)
        if (dim.isNotEmpty()) say("camera ${dim.joinToString()}: saw too little light to tell what its modes change. " +
            "Run again in daylight, pointing the phone at something bright, detailed and far away", Tone.WARN)
        if (!lit) say("the scene was too dark: run again in good light for real answers", Tone.WARN)
        val profile = lensProfile(context, outcomes, rooted, devices, ::say)
        if (profile != null) {
            write(File(job, PROFILE), profile)
            val file = "$name-lens-profile.zip"
            val uri = RootSensorScan.export(context, file, "application/zip", DIR) { it.write(profile) }
            main.post { profileZip = uri }
            say("$DIR$file", Tone.OK)
        }
        say("$DIR$name-logs.zip", Tone.OK)
        say(if (cancelled) "stopped early: untested routes are missing" else "done", if (cancelled) Tone.WARN else Tone.OK)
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

    /** Motorola Signature: the 14-bit modes forced as root, see [ForcedMode]. */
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
        fun look(what: String): SensorModeProbe.Reach {
            SensorModeProbe.awaitCameras(manager, ForcedMode.CAMERA)
            val r = SensorModeProbe.reach(context, ForcedMode.CAMERA, listOf(ForcedMode.CAMERA)) {}
            val b = r.baseline
            val line = if (b == null) "$what: ${r.error}" else "$what: sensor mode ${b.modeValues[MODE_INDEX] ?: "?"}, %.1f fps, ".format(Locale.US, b.fps) +
                (b.levels?.let { "codes ${it.min}..${it.max} in steps of ${it.step}" } ?: "codes unknown") + ", colour blocks ${b.block}" +
                if (b.view?.picture == true) ", a real picture" else ", too dark or plain for a picture"
            results.appendLine(line)
            say(line, if (b == null) Tone.FAIL else Tone.PLAIN)
            return r
        }
        val force = ForcedMode(File(context.noBackupFilesDir, "forced-mode"))
        say("14-bit test: asking for su, then checking whether the phone has the setting", Tone.HEAD)
        try {
            val phone = force.check()
            say("setting found: ${phone.known.joinToString()}; camera provider: ${phone.service}", Tone.OK)
            usingCamera = true
            val normal = look("normal")
            if (normal.baseline == null) throw java.io.IOException("the main camera does not open, nothing was changed")
            force.arm(phone)
            say("safety helper runs: it puts the setting back after ${ForcedMode.LIMIT_S} s at the latest", Tone.OK)
            for (mode in ForcedMode.MODES) {
                if (cancelled) break
                say("forcing sensor mode $mode and restarting the camera provider", Tone.HEAD)
                force.force(phone, mode)
                Thread.sleep(PROVIDER_MS)
                val r = look("forced mode $mode")
                val ran = r.baseline?.modeValues?.get(MODE_INDEX)
                if (ran != "$mode") {
                    say("saving the camera software's own log", Tone.PLAIN)
                    runCatching { force.crashReport(File(job, "camera-mode$mode")) }.onFailure { say("no camera log: ${it.message}", Tone.WARN) }
                }
                when {
                    r.baseline == null -> say("mode $mode gives no picture", Tone.WARN)
                    ran == "$mode" -> say("the sensor runs 14-bit mode $mode", Tone.OK)
                    else -> say("the phone ignored the setting: the sensor runs mode ${ran ?: "?"}", Tone.WARN)
                }
            }
        } catch (e: java.io.IOException) {
            say("14-bit test stopped: ${e.message}", Tone.FAIL)
            results.appendLine("stopped: ${e.message}")
        } finally {
            if (force.release()) say("setting put back", Tone.OK)
            else say("the setting was not put back: please restart the phone, that clears it", Tone.FAIL)
        }
        if (usingCamera) {
            Thread.sleep(PROVIDER_MS)
            if (look("normal again").baseline == null) say("the camera is not back yet: please restart the phone", Tone.FAIL)
            else say("the camera works normally again", Tone.OK)
        }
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
                guarded("$what of camera ${cam.id}") {
                    awaitService(context, cam.id)
                    CameraTests(context, cam, dir, ::say) { if (cancelled) throw CancellationException() }.tests()
                    say("camera ${cam.id}: tests done", Tone.OK)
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
        usingCamera = true
        try {
            // A public camera must open: one that did not gets a second chance once the others are done.
            for ((cam, again) in cameras.map { it to false } + cameras.filter { it.isPublic }.map { it to true }) {
                if (cancelled) break
                if (cam.device.rawSizes.isEmpty() || again && out[cam.id]?.baseline != null) continue
                if (again) { say("camera ${cam.id}: is public and should open, trying again"); Thread.sleep(3000) }
                val declared = cameras.filter { cam.id in it.device.physicalIds }.sortedBy { !it.isPublic }.map { it.id }
                val guess = cameras.filter { it.isPublic && it.id != cam.id && it.device.facing == cam.device.facing }.map { it.id }.take(1)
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
                        if (SamsungRawCompatibility.enabled) ". RawLens uses it by itself" else "", Tone.OK)
                    val white = runCatching { manager.getCameraCharacteristics(cam.id).get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) }.getOrNull() ?: 1023
                    if (b.view?.picture != true || b.levels.let { it != null && it.max - it.min < white / 4 }) dim += cam.id else dim -= cam.id
                }
                if (out[cam.id]?.baseline == null) say("camera ${cam.id}: opens in no way, its modes are not tried", Tone.WARN)
            }
        } finally { usingCamera = false }
        if (dim.isNotEmpty()) say("camera ${dim.joinToString()}: little light, point the phone at something bright with detail", Tone.WARN)
        return out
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
        try {
            SensorModeProbe.run(context, attempts, baselines, onOutcome = { raw ->
                val o = check(raw)
                trying(null)
                outcomes += o
                runCatching { onSave(outcomes) }.onFailure { say("could not save this result: $it", Tone.WARN) }
                say("  ${o.note}", when (o.verdict) {
                    SensorModeProbe.Verdict.WORKS -> Tone.OK
                    SensorModeProbe.Verdict.UNCONFIRMED -> Tone.WARN
                    SensorModeProbe.Verdict.FAILED -> Tone.FAIL
                })
            }) { line ->
                if (cancelled) throw CancellationException()
                // "3/40 ...": the number names the attempt.
                line.substringBefore('/').toIntOrNull()?.let { n -> attempts.getOrNull(n - 1) }?.let { trying(attemptStep(it)) }
                kernel?.take()
                say("probe $line")
            }
        } catch (_: CancellationException) {
        } finally {
            usingCamera = false
        }
        return outcomes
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
                            devices: Map<String, CameraDumpParser.Device>, say: (String, Tone) -> Unit): ByteArray? {
        val (store, profileOnly) = outcomes.partition(SensorModeProbe::usable)
        profileOnly.filter { it.verdict == SensorModeProbe.Verdict.WORKS }.forEach {
            say("found, but RawLens cannot use it yet: ${SensorModeProbe.tagOf(it)} on camera ${it.attempt.cameraId}, ${it.attempt.route.text}", Tone.OK)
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
            return null
        }
        if (works.isEmpty()) say("nothing proven: the profile holds unconfirmed lenses, marked ?", Tone.WARN)
        // The shared stores write this app's own preferences, which exist only to be exported.
        fun prefs(store: String) = context.getSharedPreferences(store, Context.MODE_PRIVATE)
        LensProfilesBackup.stores.forEach { prefs(it).edit().clear().commit() }
        for (o in found) {
            val tag = (if (works.isEmpty()) "?" else "") + SensorModeProbe.tagOf(o)
            val lens = SensorModeProbe.addLens(context, o, tag, devices[o.attempt.cameraId.substringAfterLast('/')]?.focalMm ?: 0)
            say("lens ${lens.switcherLabel} on camera ${lens.baseCameraId}: ${o.attempt.size}, ${o.attempt.route.text}", Tone.OK)
        }
        // No lens selection inside: RawLens then runs its own lens setup, which knows every route.
        return LensProfilesBackup.encode(LensProfilesBackup.stores.associateWith { prefs(it).all })
            .also { LensProfilesBackup.decode(it.inputStream()) }
    }
}
