// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import android.util.Log
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStreamReader
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Streams the app's own logcat into a session text file that survives crashes.
 *
 * No permission is needed for any half of the design:
 * - Continuous capture reads `logcat --pid=<own pid>`, which the platform
 *   already scopes to this UID, and appends to the app-private external
 *   folder (`getExternalFilesDir`, always writable, no runtime grant).
 * - A mirror of the live session is upserted into `Download/RawLens/logs/`
 *   via the Downloads collection (same no-permission pattern as
 *   [BurstSidecar]), throttled to 30 s and forced on rotation/stop/crash,
 *   so the file is always there with no tap. Sharing reuses the mirror.
 *
 * Crash coverage comes from chaining the default uncaught-exception handler:
 * the crash block is written and `sync()`ed before the previous handler takes
 * over and kills the process, so the file on disk always ends with the fatal
 * stack trace; the crash flag plus a forced mirror mean the log reaches
 * Downloads even when the app can never launch again. Files rotate at
 * [MAX_BYTES] and old sessions are pruned to [KEEP_SESSIONS], so a stuck loop
 * can never fill storage. If the logcat child dies on its own it is
 * respawned (bounded), so capture resumes by itself; when respawns give
 * out a truncation marker is written to the file and mirrored, so a short
 * session can never be mistaken for a dead process. The same holds for the
 * spawn failure is written into the session as a marker. RawLens's own
 * diagnostics are always written in-process by [Log], independently of logd.
 * Native/framework output is supplementary.
 * Downloads mirroring runs on a timer even if logcat stops delivering lines.
 */
internal object LogcatFileWriter {
    private const val TAG = "LogcatFileWriter"
    const val DIR_NAME = "logcat"
    const val FILE_PREFIX = "logcat-"
    const val FILE_EXTENSION = "txt"
    const val MAX_BYTES = 8L * 1024L * 1024L
    const val KEEP_SESSIONS = 5
    /** Flag left behind by a dying process so the next launch can offer the crash log. */
    const val CRASH_MARKER = "last-crash.txt"
    private const val FLUSH_EVERY_LINES = 50
    /** fsync cadence: at most ~1 s of log lost on a hard freeze. */
    private const val SYNC_INTERVAL_MS = 1_000L
    private var lastSyncMs = 0L
    private const val EXPORT_DIR = "Download/RawLens/logs/"
    /** Continuous Downloads mirror cadence; rotation/stop/crash always force one. */
    const val MIRROR_INTERVAL_MS = 30_000L
    private const val MAX_RESPAWNS = 10
    /**
     * Zero captured lines this long after start means the device yields no
     * app logs at all: logcat normally dumps the pid's buffer within
     * milliseconds, so silence this deep is definitive, not slow startup.
     */
    const val SILENCE_TIMEOUT_MS = 15_000L
    /** In-process lines kept until logcat proves itself (or falls silent). */
    const val TEE_BUFFER_LINES = 2000
    private const val TEE_BUFFER = 0
    private const val TEE_OFF = 1
    private const val TEE_ACTIVE = 2
    private const val TEE_DIRECT = 3
    /** Absolute binary first: PATH lookup is what OEM ROMs break. */
    private const val SYSTEM_LOGCAT = "/system/bin/logcat"

    private val lock = Any()
    private var process: Process? = null
    private var readerThread: Thread? = null
    private var writer: BufferedWriter? = null
    private var stream: FileOutputStream? = null
    private var currentFile: File? = null
    private var logDir: File? = null
    private var packageName: String? = null
    private var appContext: Context? = null
    private var pid = 0
    private var lastMirrorMs = 0L
    @Volatile private var mirrorError: String? = null
    private var bytesWritten = 0L
    private var linesSinceFlush = 0
    /** Monotonic captured-line count, for the status row. */
    private var linesCaptured = 0L
    /** Bumped per [start] so a stale mirror worker never mirrors a newer session. */
    private var sessionGen = 0
    /**
     * Buffer before capture starts, then write directly for the entire
     * session. TEE_ACTIVE is reserved for crash draining without logcat.
     */
    @Volatile private var teeMode = TEE_BUFFER
    private val teeBuffer = ArrayDeque<TeeEntry>()
    private val teeStamp = SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US)
    private val threadtime = Regex("""^(\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\s+(\d+)\s+(\d+)\s+([A-Z])\s+([^:]+): ?(.*)$""")
    // Threadtime keys match the otherwise identical lines formatted by logcat and Log.
    private val pendingTeeLines = LinkedHashMap<String, ArrayDeque<String>>()

    private class TeeEntry(
        val wallMs: Long,
        val tid: Int,
        val level: Char,
        val tag: String,
        val msg: String,
        val tr: Throwable?
    )
    /** Short capture diagnosis (spawn failure / silence), for the status row. */
    @Volatile private var captureNote: String? = null
    @Volatile private var running = false
    @Volatile private var previousHandler: Thread.UncaughtExceptionHandler? = null
    private var handlerInstalled = false

    /** `logcat-20260921_143005_042.txt`, sortable so pruning keeps the newest. */
    fun sessionFileName(captureTimeMillis: Long): String {
        val stem = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).apply {
            timeZone = TimeZone.getDefault()
        }.format(Date(captureTimeMillis))
        return "$FILE_PREFIX$stem.$FILE_EXTENSION"
    }

    /** Session-shaped names only; also rejects path traversal for export-by-name. */
    fun isSessionName(name: String): Boolean =
        name.startsWith(FILE_PREFIX) && name.endsWith(".$FILE_EXTENSION") &&
            '/' !in name && '\\' !in name

    /** Names beyond the newest [keep] session files, oldest first. */
    fun sessionsToDelete(names: List<String>, keep: Int): List<String> {
        val sessions = names.filter(::isSessionName).sorted()
        if (sessions.size <= keep) return emptyList()
        return sessions.subList(0, sessions.size - keep)
    }

    /** Interval gate for the Downloads mirror; rotation/stop/crash bypass it. */
    fun mirrorDue(lastMirrorMs: Long, nowMs: Long): Boolean =
        nowMs - lastMirrorMs >= MIRROR_INTERVAL_MS

    /**
     * File-side marker written when logcat capture dies while the app runs
     * on. Without it a truncated session (logcat child killed, respawns
     * spent) is indistinguishable from a dead process. Crash sessions keep
     * their fatal footer instead; this marker means the app outlived its
     * capture, never that the app died.
     */
    fun captureStoppedMarker(reason: String): String =
        "----- logcat capture stopped ($reason); session truncated, app continues -----"

    /**
     * File-side marker for a logcat spawn that threw (PATH lookup or exec
     * blocked on the ROM). Without it the orphaned headers-only session is
     * still exportable and reads like an empty recording.
     */
    fun captureSpawnFailedMarker(detail: String): String =
        "----- logcat capture failed to start ($detail); " +
            "logcat unavailable, app continues -----"

    /**
     * File-side marker for a live-but-silent logcat: zero lines [waitedSecs]
     * after start for [pid], i.e. the device logd yields no app logs at all.
     * A headers-only session with this marker is a diagnosed device
     * restriction, never an incomplete recording.
     */
    fun captureSilentMarker(pid: Int, waitedSecs: Long): String =
        "----- logcat produced no lines for pid $pid after ${waitedSecs}s " +
            "(device logd may restrict app logs); falling back to RawLens's own log lines, " +
            "native and system lines unavailable -----"

    /** logcat dividers (`--------- beginning of main`) arrive even with no app lines. */
    fun isLogcatDivider(line: String): Boolean = line.startsWith("--------- ")

    /** threadtime-shaped line so fallback sessions read like logcat ones. */
    fun teeLine(stamp: String, pid: Int, tid: Int, level: Char, tag: String, msg: String): String =
        "$stamp ${pid.toString().padStart(5)} ${tid.toString().padStart(5)} $level $tag: $msg"

    /**
     * Called by [Log] for every RawLens log call. Buffers before startup,
     * then writes directly regardless of logcat health.
     */
    fun tee(level: Char, tag: String, msg: String, tr: Throwable?) {
        if (teeMode == TEE_OFF) return
        val entry = TeeEntry(System.currentTimeMillis(), android.os.Process.myTid(), level, tag, msg, tr)
        synchronized(lock) {
            // A log call must never throw because the file side failed.
            try {
                when (teeMode) {
                    TEE_BUFFER -> {
                        if (teeBuffer.size >= TEE_BUFFER_LINES) teeBuffer.removeFirst()
                        teeBuffer.addLast(entry)
                    }
                    TEE_ACTIVE, TEE_DIRECT -> writeTeeLocked(entry)
                }
            } catch (failure: Throwable) {
                Log.w(TAG, "Teeing log line failed", failure)
            }
        }
    }

    private fun writeTeeLocked(entry: TeeEntry) {
        val stamp = teeStamp.format(Date(entry.wallMs))
        val ownPid = if (pid != 0) pid else android.os.Process.myPid()
        val body = if (entry.tr == null) entry.msg
            else listOf(entry.msg, entry.tr.stackTraceToString().trimEnd()).filter { it.isNotEmpty() }
                .joinToString("\n")
        for (part in body.split('\n')) {
            val key = logLineKey(ownPid.toString(), entry.tid.toString(), entry.level.toString(), entry.tag, part)
            val stamps = pendingTeeLines.getOrPut(key) { ArrayDeque() }
            if (stamps.size >= 8) stamps.removeFirst()
            stamps.addLast(stamp)
            if (pendingTeeLines.size > TEE_BUFFER_LINES) pendingTeeLines.remove(pendingTeeLines.keys.first())
            appendLineLocked(teeLine(stamp, ownPid, entry.tid, entry.level, entry.tag, part))
        }
    }

    private fun drainTeeBufferLocked() {
        while (teeBuffer.isNotEmpty()) writeTeeLocked(teeBuffer.removeFirst())
    }

    /**
     * Reads and clears the crash flag left by [recordCrash]. Resolves the log
     * dir itself so the flag is honored even when capture is toggled off.
     * Returns the crashed session's file name, or null on a clean shutdown.
     */
    fun consumeCrashMarker(context: Context): String? = synchronized(lock) {
        val dir = logDir ?: resolveDir(context)?.also { logDir = it } ?: return null
        val marker = File(dir, CRASH_MARKER)
        val name = runCatching {
            marker.takeIf { it.isFile }?.readText(Charsets.UTF_8)?.trim()
        }.getOrNull()?.takeIf { !it.isNullOrEmpty() && isSessionName(it) }
        runCatching { marker.delete() }
        name
    }

    /** One-line state for the Settings diagnostics row (fresh on every open). */
    fun statusLine(): String = synchronized(lock) {
        val file = currentFile
        val sizeKb = file?.takeIf { it.isFile }?.length()?.div(1024) ?: 0L
        val mirror = mirrorError?.let { "Downloads mirror failed ($it)" }
            ?: if (lastMirrorMs > 0L) "Downloads mirror: ok" else "Downloads mirror: pending"
        val note = captureNote?.let { ", capture=$it" } ?: ""
        "running=$running file=${file?.name ?: "none"} ${sizeKb}KB lines=$linesCaptured, $mirror$note"
    }

    fun isRunning(): Boolean = running

    /** Every kept session file, oldest first, written out up to this moment. */
    fun sessions(context: Context): List<File> = synchronized(lock) {
        flushLocked()
        val dir = logDir ?: resolveDir(context) ?: return emptyList()
        dir.listFiles().orEmpty().filter { isSessionName(it.name) }.sortedBy { it.name }
    }

    /**
     * Installs the global uncaught-exception handler without starting logcat
     * streaming. Safe to call on every process start: idempotent and cheap.
     * This must run from `Application.onCreate` so crashes in the launcher
     * activity, services, or background executors (e.g. lens discovery) are
     * still written to disk before the process dies.
     */
    fun installCrashHandler(context: Context) {
        synchronized(lock) {
            // Remember where to write the crash even when streaming is off.
            runCatching {
                appContext = context.applicationContext
                packageName = context.packageName
                if (logDir == null) logDir = resolveDir(context)
            }
            if (handlerInstalled) return
            // Capture the pre-existing handler once; re-capturing later would
            // chain our own handler and record every crash twice.
            previousHandler = Thread.getDefaultUncaughtExceptionHandler()
            val root = previousHandler
            Thread.setDefaultUncaughtExceptionHandler { thread, error ->
                recordCrash(thread, error)
                if (root != null) {
                    root.uncaughtException(thread, error)
                } else {
                    // No platform handler (tests / exotic ROMs): kill loudly
                    // instead of swallowing the crash silently.
                    try {
                        android.os.Process.killProcess(android.os.Process.myPid())
                    } finally {
                        kotlin.system.exitProcess(10)
                    }
                }
            }
            handlerInstalled = true
        }
    }

    /**
     * Starts streaming. Idempotent; safe to call on every launch. Failures are
     * logged to logcat and leave the writer stopped rather than crashing setup.
     */
    fun start(context: Context) {
        // Crash logging must not depend on the streaming preference.
        installCrashHandler(context)
        var spawnFailed = false
        synchronized(lock) {
            if (running) return
            try {
                val dir = resolveDir(context) ?: run {
                    Log.w(TAG, "No writable storage for log dir")
                    return
                }
                logDir = dir
                appContext = context.applicationContext
                packageName = context.packageName
                openSessionLocked(dir)
                pid = android.os.Process.myPid()
                captureNote = null
                // Never trust startup/framework output as proof that logd will
                // keep delivering app diagnostics (Vivo V2562 stops after it).
                teeMode = TEE_DIRECT
                pendingTeeLines.clear()
                running = true
                drainTeeBufferLocked()
                spawnLocked()
                running = true
                startMirrorWorkerLocked(++sessionGen)
                readerThread = Thread(::pumpLoop, "logcat-file").apply {
                    isDaemon = true
                    start()
                }
            } catch (failure: Throwable) {
                Log.w(TAG, "Logcat file capture unavailable", failure)
                // Logcat is the dead channel here, so the failure must also go
                // into the session file itself; otherwise the orphaned
                // headers-only session exports as a mysteriously empty log.
                noteSpawnFailedLocked(failure)
                if (running && writer != null) {
                    startMirrorWorkerLocked(++sessionGen)
                } else {
                    closeLocked()
                }
                spawnFailed = true
            }
        }
        // Mirror outside the lock (MediaStore I/O); the diagnosis must reach
        // Downloads even though capture never ran.
        if (spawnFailed) maybeMirror(force = true)
    }

    /**
     * External app-private folder preferred (large logs don't touch internal
     * storage); internal fallback when external is unavailable. Both need no
     * permission. Null only when neither root exists at all.
     */
    private fun resolveDir(context: Context): File? {
        context.getExternalFilesDir(null)?.let { return File(it, DIR_NAME) }
        return File(context.filesDir, DIR_NAME)
    }

    /**
     * (Re)starts the logcat child; caller must hold [lock]. Absolute binary
     * first with a PATH fallback: on some OEM ROMs the app process
     * environment cannot resolve bare `logcat`, which used to fail every
     * spawn silently.
     */
    private fun spawnLocked() {
        runCatching { process?.destroy() }
        var lastFailure: Throwable? = null
        for (bin in arrayOf(SYSTEM_LOGCAT, "logcat")) {
            try {
                process = ProcessBuilder(bin, "-v", "threadtime", "--pid=$pid")
                    .redirectErrorStream(true)
                    .start()
                return
            } catch (failure: Throwable) {
                lastFailure = failure
            }
        }
        throw lastFailure ?: IOException("logcat spawn failed")
    }

    /**
     * Records a spawn failure in the session file (when one is open) and in
     * [captureNote] for the status row; caller must hold [lock]. The caller
     * mirrors afterwards so Downloads carries the diagnosis.
     */
    private fun noteSpawnFailedLocked(failure: Throwable) {
        val detail = "${failure.javaClass.simpleName}: ${failure.message}"
        captureNote = "start failed ($detail)"
        try {
            writer?.let {
                it.write(captureSpawnFailedMarker(detail))
                it.newLine()
                it.flush()
            }
            stream?.fd?.sync()
        } catch (writeFailure: Throwable) {
            Log.w(TAG, "Recording logcat spawn failure failed", writeFailure)
        }
    }

    /**
     * Mirror on a timer even when logcat is blocked in readLine. RawLens
     * diagnostics are written directly throughout the session; logcat is
     * supplementary.
     */
    private fun startMirrorWorkerLocked(gen: Int) {
        Thread({
            while (true) {
                val live = synchronized(lock) {
                    if (!running || gen != sessionGen || writer == null) false
                    else {
                        flushLocked()
                        true
                    }
                }
                if (!live) return@Thread
                maybeMirror(force = false)
                try {
                    Thread.sleep(SILENCE_TIMEOUT_MS)
                } catch (failure: InterruptedException) {
                    return@Thread
                }
            }
        }, "logcat-mirror").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        synchronized(lock) {
            if (!running) return
            running = false
            teeMode = TEE_OFF
            try {
                process?.destroy()
            } catch (failure: Throwable) {
                Log.w(TAG, "Destroying logcat process failed", failure)
            } finally {
                process = null
            }
        }
        try {
            readerThread?.join(2000L)
        } catch (failure: InterruptedException) {
            Thread.currentThread().interrupt()
        } finally {
            readerThread = null
        }
        synchronized(lock) { closeLocked() }
        // Leave the complete session in Downloads even when logging is off.
        maybeMirror(force = true)
    }

    /**
     * Copies the current session into Downloads for the Files app / sharing.
     * Returns the MediaStore URI, or null when there is nothing to export.
     */
    @Throws(IOException::class)
    fun exportLatestToDownloads(context: Context): Uri? {
        val source = synchronized(lock) {
            flushLocked()
            currentFile?.takeIf { it.isFile && it.length() > 0L }
        } ?: return null
        return exportFile(context, source)
    }

    /**
     * Exports a previous session (e.g. the crashed one from [consumeCrashMarker])
     * so a crash-on-launch log still reaches Downloads without opening settings.
     */
    @Throws(IOException::class)
    fun exportSessionToDownloads(context: Context, sessionName: String): Uri? {
        require(isSessionName(sessionName)) { "Not a log session: $sessionName" }
        val source = synchronized(lock) {
            flushLocked()
            val dir = logDir ?: throw IOException("Log writer never started")
            File(dir, sessionName).takeIf { it.isFile && it.length() > 0L }
        } ?: return null
        return exportFile(context, source)
    }

    @Throws(IOException::class)
    private fun exportFile(context: Context, source: File): Uri {
        val resolver = context.contentResolver
        val collection = MediaStore.Downloads.getContentUri("external")
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, source.name)
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(MediaStore.Downloads.RELATIVE_PATH, EXPORT_DIR)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(collection, values)
            ?: throw IOException("Could not create log export entry")
        try {
            resolver.openOutputStream(uri, "w")?.use { out ->
                source.inputStream().use { input -> input.copyTo(out) }
            } ?: throw IOException("Could not open log export stream")
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) {
                throw IOException("Could not publish log export")
            }
        } catch (failure: Exception) {
            resolver.delete(uri, null, null)
            throw failure
        }
        return uri
    }

    /**
     * Mirrors the current session into `Download/RawLens/logs/` so the file is
     * always there without any tap. Throttled to [MIRROR_INTERVAL_MS] unless
     * [force] (rotation is covered by cadence; stop/crash force). Lock is held
     * only for state; the MediaStore I/O runs outside it.
     */
    private fun maybeMirror(force: Boolean) {
        val ctx = appContext ?: return
        val source: File = synchronized(lock) {
            if (!force && !mirrorDue(lastMirrorMs, System.currentTimeMillis())) return
            val file = currentFile?.takeIf { it.isFile && it.length() > 0L } ?: return
            lastMirrorMs = System.currentTimeMillis()
            flushLocked()
            file
        }
        val error = mirrorFile(ctx, source)
        synchronized(lock) { mirrorError = error }
    }

    /**
     * Upserts one Downloads entry per session name: rewrites the existing row
     * when the session was mirrored before, inserts (pending-guarded) on the
     * first mirror. Returns null on success, a short reason otherwise.
     */
    private fun mirrorFile(ctx: Context, source: File): String? {
        return try {
            val resolver = ctx.contentResolver
            val collection = MediaStore.Downloads.getContentUri("external")
            var uri: Uri? = null
            resolver.query(
                collection,
                arrayOf(MediaStore.Downloads._ID),
                "${MediaStore.Downloads.DISPLAY_NAME}=?",
                arrayOf(source.name),
                null
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    uri = ContentUris.withAppendedId(collection, cursor.getLong(0))
                }
            }
            if (uri == null) {
                val values = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, source.name)
                    put(MediaStore.Downloads.MIME_TYPE, "text/plain")
                    put(MediaStore.Downloads.RELATIVE_PATH, EXPORT_DIR)
                    put(MediaStore.Downloads.IS_PENDING, 1)
                }
                val inserted = resolver.insert(collection, values)
                    ?: return "insert returned null"
                try {
                    resolver.openOutputStream(inserted, "w")?.use { out ->
                        source.inputStream().use { input -> input.copyTo(out) }
                    } ?: return "open stream failed".also { resolver.delete(inserted, null, null) }
                    values.clear()
                    values.put(MediaStore.Downloads.IS_PENDING, 0)
                    if (resolver.update(inserted, values, null, null) != 1) {
                        return "publish failed"
                    }
                } catch (failure: Exception) {
                    resolver.delete(inserted, null, null)
                    throw failure
                }
            } else {
                val target = uri
                resolver.openOutputStream(target, "w")?.use { out ->
                    source.inputStream().use { input -> input.copyTo(out) }
                } ?: return "open stream failed"
            }
            null
        } catch (failure: Exception) {
            "${failure.javaClass.simpleName}: ${failure.message}"
        }
    }

    /**
     * Copies logcat stdout into the session file. If the child dies on its own
     * (never on [stop], which clears [running] first), it is respawned with a
     * 1 s backoff up to [MAX_RESPAWNS] times so capture resumes by itself.
     */
    private fun pumpLoop() {
        var restarts = 0
        while (running) {
            val input = synchronized(lock) { process?.inputStream } ?: break
            var wantRespawn = false
            try {
                BufferedReader(InputStreamReader(input, Charsets.UTF_8)).use { reader ->
                    while (running) {
                        val line = try {
                            reader.readLine()
                        } catch (failure: IOException) {
                            if (running && teeMode != TEE_ACTIVE) Log.w(TAG, "Logcat read failed", failure)
                            break
                        } ?: break
                        appendLine(line)
                    }
                }
                wantRespawn = running
            } catch (failure: Throwable) {
                Log.w(TAG, "Logcat reader failed", failure)
                wantRespawn = running
            }
            // The silence fallback killed logcat on purpose; [Log] feeds the file now.
            if (teeMode == TEE_ACTIVE) break
            if (!wantRespawn) break
            if (++restarts > MAX_RESPAWNS) {
                Log.w(TAG, "Logcat respawn budget spent; capture stopped")
                noteCaptureStopped("respawn budget spent")
                break
            }
            try {
                Thread.sleep(1000L)
            } catch (failure: InterruptedException) {
                Thread.currentThread().interrupt()
                break
            }
            val respawned = synchronized(lock) {
                if (!running) false else try {
                    spawnLocked()
                    true
                } catch (failure: Throwable) {
                    Log.w(TAG, "Logcat respawn failed", failure)
                    false
                }
            }
            if (!respawned) {
                noteCaptureStopped("logcat respawn failed")
                break
            }
        }
    }

    /**
     * File-side truncation marker for capture death (see
     * [captureStoppedMarker]), mirrored promptly so Downloads carries it
     * even when the app never reaches another mirror cadence. Skips clean
     * shutdowns: [stop] clears [running] under the same lock, so a marker
     * here always means capture died unexpectedly.
     */
    private fun noteCaptureStopped(reason: String) {
        val marked = synchronized(lock) {
            if (!running) return
            try {
                writer?.let {
                    it.write(captureStoppedMarker(reason))
                    it.newLine()
                    it.flush()
                }
                stream?.fd?.sync()
                true
            } catch (failure: Throwable) {
                Log.w(TAG, "Recording capture stop to log file failed", failure)
                false
            }
        }
        if (marked) maybeMirror(force = true)
    }

    private fun appendLine(line: String) {
        synchronized(lock) {
            if (!running || teeMode == TEE_ACTIVE || matchesTeeLineLocked(line)) return
            appendLineLocked(line)
        }
    }

    private fun logLineKey(pid: String, tid: String, level: String, tag: String, body: String): String =
        "$pid $tid $level ${tag.trimEnd()}:$body"

    private fun matchesTeeLineLocked(line: String): Boolean {
        val match = threadtime.matchEntire(line) ?: return false
        val (stamp, pid, tid, level, tag, body) = match.destructured
        val key = logLineKey(pid, tid, level, tag, body)
        val stamps = pendingTeeLines[key] ?: return false
        val logTime = teeStamp.parse(stamp)?.time ?: return false
        // The Log wrapper writes to the file before invoking logcat, so match
        // only recent earlier copies on this thread. Keep genuine repeats.
        val teeTime = stamps.firstOrNull { logTime - (teeStamp.parse(it)?.time ?: logTime) in 0L..1000L }
            ?: return false
        stamps.remove(teeTime)
        if (stamps.isEmpty()) pendingTeeLines.remove(key)
        return true
    }

    /** Writes one line with rotation; no mirroring, so [tee] callers never block on MediaStore. */
    private fun appendLineLocked(line: String) {
        if (!running) return
        try {
            if (bytesWritten >= MAX_BYTES) openSessionLocked(requireNotNull(logDir))
            writer?.let {
                it.write(line)
                it.newLine()
                bytesWritten += line.toByteArray(Charsets.UTF_8).size + 1
                linesCaptured++
                if (++linesSinceFlush >= FLUSH_EVERY_LINES ||
                    android.os.SystemClock.elapsedRealtime() - lastSyncMs >= SYNC_INTERVAL_MS) flushLocked()
            }
        } catch (failure: IOException) {
            Log.w(TAG, "Appending log line failed", failure)
        }
    }

    private fun recordCrash(thread: Thread, error: Throwable) {
        synchronized(lock) {
            try {
                if (writer == null && !running) {
                    // Writer was toggled off, never started, or dir was not
                    // ready at install time: still leave a crash trace rather
                    // than losing it.
                    val ctx = appContext
                    if (logDir == null && ctx != null) {
                        logDir = runCatching { resolveDir(ctx) }.getOrNull()
                    }
                    val dir = logDir
                    if (dir != null) {
                        running = true
                        openSessionLocked(dir)
                    }
                }
                // A crash inside the silence window: logcat never proved
                // itself, so the buffered RawLens lines are the only record
                // of what led here.
                if (teeMode == TEE_BUFFER && writer != null) {
                    teeMode = TEE_ACTIVE
                    drainTeeBufferLocked()
                }
                writer?.let {
                    it.write("----- FATAL EXCEPTION on ${thread.name} -----")
                    it.newLine()
                    it.write(Log.getStackTraceString(error))
                    it.newLine()
                    it.write("----- process dying, log ends here -----")
                    it.newLine()
                    it.flush()
                }
                stream?.fd?.sync()
                // Flag the crashed session for the next launch: if the app dies
                // on startup the user can never reach Settings, so the next
                // run auto-exports this file and offers to share it.
                runCatching {
                    val name = currentFile?.name
                    if (logDir != null && name != null) {
                        File(requireNotNull(logDir), CRASH_MARKER).writeText(name, Charsets.UTF_8)
                    }
                }
                // Mirror the crashed session even if the app can never launch
                // again. Best-effort MediaStore I/O; failures only surface in
                // the next run's status line, never here.
                maybeMirror(force = true)
            } catch (failure: Throwable) {
                Log.w(TAG, "Recording crash to log file failed", failure)
            }
        }
    }

    private fun openSessionLocked(dir: File) {
        closeLocked()
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("Cannot create log dir $dir")
        pruneLocked(dir)
        val file = File(dir, sessionFileName(System.currentTimeMillis()))
        stream = FileOutputStream(file, true)
        writer = stream!!.bufferedWriter(Charsets.UTF_8)
        currentFile = file
        bytesWritten = 0L
        linesSinceFlush = 0
        writer?.let {
            it.write("RawLens log session ${file.name}")
            it.newLine()
            it.write(header(packageName))
            it.newLine()
            it.flush()
        }
    }

    private fun header(packageName: String?): String {
        return try {
            "package=$packageName model=${Build.MANUFACTURER} ${Build.MODEL} " +
                "sdk=${Build.VERSION.SDK_INT} fingerprint=${Build.FINGERPRINT}"
        } catch (failure: Throwable) {
            "package=$packageName (header unavailable: $failure)"
        }
    }

    private fun pruneLocked(dir: File) {
        val names = dir.list()?.toList() ?: return
        for (stale in sessionsToDelete(names, KEEP_SESSIONS - 1)) {
            runCatching { File(dir, stale).delete() }
        }
    }

    private fun flushLocked() {
        try {
            writer?.flush()
            linesSinceFlush = 0
            // A whole-device freeze (MT6989 RAW sessions) loses the page
            // cache: without fsync the session file comes back zero-filled.
            val now = android.os.SystemClock.elapsedRealtime()
            if (now - lastSyncMs >= SYNC_INTERVAL_MS) {
                lastSyncMs = now
                stream?.fd?.sync()
            }
        } catch (failure: IOException) {
            Log.w(TAG, "Flushing log file failed", failure)
        }
    }

    private fun closeLocked() {
        flushLocked()
        runCatching { writer?.close() }
        runCatching { stream?.close() }
        writer = null
        stream = null
    }
}
