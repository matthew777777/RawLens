// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.os.SystemClock
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.sqrt
import org.json.JSONObject

/** cpp/pano: rotation solve, seams and render of linear frames. CPU only. */
internal object PanoramaNative {
    val available: Boolean = runCatching { System.loadLibrary("rawLensPano") }
        .onFailure { Log.w("PanoramaNative", "panorama library missing", it) }.isSuccess

    external fun nativeSolve(frames: Array<ByteBuffer>, width: Int, height: Int, rotations: DoubleArray, levels: DoubleArray,
                             focalPx: Double, up: DoubleArray, pictureUp: DoubleArray, maxPixels: Long): Long
    external fun nativeReport(handle: Long): DoubleArray
    external fun nativeRender(handle: Long, y0: Int, rows: Int, canvas: ByteBuffer)
    external fun nativeFree(handle: Long)
    external fun nativePack(rgb: ByteBuffer, width: Int, height: Int, rgba: ByteBuffer)
    external fun nativeResize(canvas: ByteBuffer, width: Int, height: Int, out: ByteBuffer, outWidth: Int, outHeight: Int)
    external fun nativeRead(canvas: ByteBuffer, first: Long, count: Int, out: FloatArray)
}

/** Settings -> Merge -> Panorama: how each shot's burst is merged. One engine for a whole panorama. */
internal enum class PanoramaEngine(val label: String) {
    HDRPLUS("HDR+"), MFSRV2("MFSR v2");
    companion object {
        const val PREF = "panorama_engine"
        const val PREF_KEEP = "panorama_keep_bursts"
        fun from(value: String?) = entries.firstOrNull { it.name == value } ?: HDRPLUS
    }
}

/** The motion log of a sweep: attitude at any time, gravity around it. Pure, host-testable. */
internal class PanoramaMotion(private val gyro: List<Sample>, private val accel: List<Sample>) {
    class Sample(val nanos: Long, val x: Float, val y: Float, val z: Float)

    /** Device-to-world attitude at each of [times] (ascending or not). */
    fun attitudes(times: List<Long>): List<DoubleArray> {
        val order = times.indices.sortedBy { times[it] }
        val out = arrayOfNulls<DoubleArray>(times.size)
        val attitude = GyroAttitude()
        var g = 0
        for (i in order) {
            while (g < gyro.size && gyro[g].nanos <= times[i]) { val s = gyro[g++]; attitude.add(s.nanos, s.x, s.y, s.z) }
            // the piece up to the exact time belongs to the next sample
            out[i] = attitude.matrix()
        }
        return out.map { requireNotNull(it) }
    }

    /** Mean accelerometer reading (up, at rest) within 0.3 s of [nanos], device axes; null without samples. */
    fun gravityUp(nanos: Long): DoubleArray? {
        val near = accel.filter { kotlin.math.abs(it.nanos - nanos) < 300_000_000L }
        if (near.isEmpty()) return null
        return doubleArrayOf(near.sumOf { it.x.toDouble() } / near.size, near.sumOf { it.y.toDouble() } / near.size, near.sumOf { it.z.toDouble() } / near.size)
    }

    companion object {
        fun read(file: File): List<Sample> = file.useLines { lines ->
            lines.drop(1).mapNotNull { line ->
                val p = line.split(',')
                if (p.size != 4) null else runCatching { Sample(p[0].toLong(), p[1].toFloat(), p[2].toFloat(), p[3].toFloat()) }.getOrNull()
            }.toList()
        }
    }
}

/**
 * One finished sweep folder to the saved picture: merge every shot's burst
 * (HDR+ or MFSR v2), stitch in linear camera RGB, save DNG and / or the
 * developed photo. Large buffers are mapped scratch files, so the system can
 * page them out instead of killing the app. Runs on one background thread.
 */
internal class PanoramaStitchJob(private val context: Context, private val dir: File) {
    fun interface Listener { fun onStep(text: String, done: Int, total: Int) }
    class Result(val outputs: List<String>, val width: Int, val height: Int, val developedWidth: Int, val developedHeight: Int,
                 val engine: PanoramaEngine, val weakPairs: Int)

    private val prefs = context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE)
    private var takePixels = 0L
    private val work = File(context.cacheDir, "panorama-work/${dir.name}")

    /** The phone is short of memory: nothing is wrong with the shots, so the job may run again later. */
    class MemoryShortException : IllegalStateException("Not enough free memory. Open Panorama again later to retry")

    /** Waits for room for a step on [pixels] pixels; starting without it makes Android kill apps, then this one. */
    private fun awaitMemory(step: String, pixels: Long) {
        val need = pixels * STEP_BYTES_PER_PIXEL
        val deadline = SystemClock.elapsedRealtime() + MEMORY_WAIT_MS
        while (true) {
            val room = MergeMemoryBudget.mergeRunHeadroomBytes(context) ?: return
            if (room >= need) return
            if (SystemClock.elapsedRealtime() >= deadline) {
                Log.w(TAG, "PANORAMA $step needs ${need shr 20} MB, has ${room shr 20} MB (${MergeMemoryBudget.describeSystem(context)})")
                throw MemoryShortException()
            }
            Thread.sleep(500)
        }
    }

    private class Shot(val file: File, val width: Int, val height: Int, val metadata: RawFrameMetadata, val frames: Int, val startNanos: Long)

    fun run(listener: Listener): Result {
        check(PanoramaNative.available && android.os.Process.is64Bit()) { "Panorama needs a 64-bit phone" }
        val sweep = JSONObject(File(dir, "sweep.json").readText())
        val dots = sweep.getJSONArray("dots")
        val takes = (0 until dots.length()).map { File(dir, dots.getJSONObject(it).getString("file")) }
        require(takes.size >= 2) { "A panorama needs two or more shots" }
        takePixels = dots.getJSONObject(0).let { it.optLong("width") * it.optLong("height") }
        work.deleteRecursively()
        check(work.mkdirs()) { "No scratch folder" }
        val developer = RawDevelopmentCoordinator(context)
        try {
            val t0 = SystemClock.elapsedRealtime()
            val total = takes.size + 2
            var engine = PanoramaEngine.from(sweep.optString("engine"))
            val shots = mergeAll(takes, engine, developer, listener, total) ?: run {
                // Never mix engines: noise and sharpness would change at a seam.
                Log.w(TAG, "MFSR v2 could not merge every shot; the whole panorama uses HDR+")
                engine = PanoramaEngine.HDRPLUS
                checkNotNull(mergeAll(takes, engine, developer, listener, total)) { "Shot merge failed" }
            }
            val tMerged = SystemClock.elapsedRealtime()
            listener.onStep("Stitching", takes.size, total)
            awaitMemory("stitch", takePixels)
            val stitched = stitch(sweep, dots, shots)
            shots.forEach { it.file.delete() }
            val tStitched = SystemClock.elapsedRealtime()
            listener.onStep("Saving", takes.size + 1, total)
            val result = save(sweep, stitched, shots, engine, developer)
            Log.i(TAG, "PANORAMA ${dir.name} ${stitched.width}x${stitched.height} shots=${shots.size} engine=$engine " +
                "mergeMs=${tMerged - t0} stitchMs=${tStitched - tMerged} saveMs=${SystemClock.elapsedRealtime() - tStitched} outputs=${result.outputs}")
            return result
        } finally {
            runCatching { developer.close() }
            work.deleteRecursively()
        }
    }

    /** Null when an MFSR v2 merge is refused. */
    private fun mergeAll(takes: List<File>, engine: PanoramaEngine, developer: RawDevelopmentCoordinator,
                         listener: Listener, total: Int): List<Shot>? {
        val runner = BurstMergeRunner(context)
        val hdrPlus = if (engine == PanoramaEngine.HDRPLUS) HdrPlusMerge.offline(context) else null
        // The user's HDR+ choice; Auto is decided on the first shot and kept, so noise matches across seams.
        var hdr = HdrPlusSettings.fromPreferences(prefs.all)
        val mfsr = MfsrSettings.fromPreferences(prefs.all).copy(engine = MfsrEngine.MFSR, mfsrFullRes = false)
        return takes.mapIndexed { i, take ->
            listener.onStep("Merging shot ${i + 1} of ${takes.size}", i, total)
            val out = File(work, "shot$i.half")
            var shot: Shot? = null
            val start = startNanos(take)
            awaitMemory("shot ${i + 1}", takePixels)
            runner.decoded(take, frameCap = PanoramaSweep.FRAMES_PER_DOT) { frames ->
                if (hdrPlus != null) {
                    val merged = runner.mergeHdrPlus(hdrPlus, frames, hdr)
                    if (i == 0) hdr = hdr.copy(autoQuality = false, highQuality = merged.decision.highQuality)
                    val rgba = developer.mergedCameraRgb(merged.cfa, merged.metadata)
                    try {
                        out.outputStream().channel.use { c -> rgba.rewind(); while (rgba.hasRemaining()) c.write(rgba) }
                    } finally { HdrPlusVulkan.freeBuffer(rgba) }
                    shot = Shot(out, merged.cfa.width, merged.cfa.height, merged.metadata, merged.decision.keepIndices.size, start)
                } else {
                    val prepared = checkNotNull(MfsrMerge.prepareDecoded(frames)) { "No usable frames in shot ${i + 1}" }
                    val merged = AdpfHint.boosted(context) { Mfsrv2Merge.mergeDecoded(context, prepared, mfsr) }
                    if (merged != null) try {
                        merged.rgb.rewind()
                        PanoramaNative.nativePack(merged.rgb, merged.width, merged.height, map(out, merged.width.toLong() * merged.height * 8))
                        shot = Shot(out, merged.width, merged.height, merged.refMetadata, merged.keptCount, start)
                    } finally { merged.release() }
                }
            }
            shot ?: return null
        }
    }

    /** Sensor clock of the take's first frame, 0 when unknown. */
    private fun startNanos(take: File): Long {
        val handle = CrawReader.open(take.absolutePath)
        return try {
            JSONObject(CrawReader.containerMetadata(handle) ?: "{}").optJSONObject("photon_anchor")?.optLong("sensor_timestamp_ns", 0L) ?: 0L
        } finally { runCatching { CrawReader.closeReader(handle) } }
    }

    private class Stitched(val canvas: ByteBuffer, val width: Int, val height: Int, val report: DoubleArray)

    private fun stitch(sweep: JSONObject, dots: org.json.JSONArray, shots: List<Shot>): Stitched {
        val w = shots[0].width
        val h = shots[0].height
        check(shots.all { it.width == w && it.height == h }) { "The shots have different sizes" }
        val motion = PanoramaMotion(PanoramaMotion.read(File(dir, "gyro.csv")), PanoramaMotion.read(File(dir, "accel.csv")))
        // Without a shared clock the press time is the best guess; the solver searches several degrees around it.
        val shared = sweep.optBoolean("realtimeTimestamps", false)
        val times = shots.mapIndexed { i, s ->
            // Frame times in a take start at 0; the container holds the first frame's sensor clock.
            if (shared && s.startNanos > 0) s.startNanos + s.metadata.timestampNanos else dots.getJSONObject(i).getLong("pressElapsedNanos") + 150_000_000L
        }
        val attitudes = motion.attitudes(times)
        val camera = PanoramaGuide.cameraInDevice(sweep.optInt("sensorOrientation", 90))
        val rotations = DoubleArray(9 * shots.size)
        attitudes.forEachIndexed { i, a -> V3.mm(a, camera).copyInto(rotations, 9 * i) }
        val up = DoubleArray(3)
        val levels = DoubleArray(3 * shots.size)
        times.forEachIndexed { i, t -> motion.gravityUp(t)?.let { g ->
            // A phone that is being moved does not measure gravity alone.
            if (kotlin.math.abs(sqrt(V3.dot(g, g)) - 9.81) < 0.5) V3.unit(V3.mulT(camera, g)).copyInto(levels, 3 * i)
            val v = V3.unit(V3.mul(attitudes[i], g)); for (k in 0 until 3) up[k] += v[k] } }
        val known = sqrt(V3.dot(up, up)) > 0.5
        val held = V3.mul(attitudes[0], PanoramaGuide.heldUp(dots.getJSONObject(0).optInt("deviceOrientationDegrees", 0)))
        val focal = sweep.getDouble("focalPerSensorWidth") * w
        val inputs = Array(shots.size) { map(shots[it].file, w.toLong() * h * 8) }
        val handle = PanoramaNative.nativeSolve(inputs, w, h, rotations, levels, focal,
            if (known) V3.unit(up) else DoubleArray(3), held, MAX_CANVAS_PIXELS)
        try {
            val r = PanoramaNative.nativeReport(handle)
            val cw = r[0].toInt()
            val ch = r[1].toInt()
            Log.i(TAG, "PANORAMA solve ${cw}x$ch matches=${r[2].toInt()} residual=%.2f->%.2fpx f=%.1f (prior %.1f) k1=%.4f k2=%.4f span=%.0f projection=${r[9].toInt()} vertical=${r[10] > 0} weak=${r[11].toInt()}"
                .format(java.util.Locale.US, r[3], r[4], r[5], focal, r[6], r[7], r[8]))
            val canvas = map(File(work, "canvas.half"), cw.toLong() * ch * 6)
            for (y in 0 until ch step RENDER_ROWS) PanoramaNative.nativeRender(handle, y, minOf(RENDER_ROWS, ch - y), canvas)
            return Stitched(canvas, cw, ch, r)
        } finally { PanoramaNative.nativeFree(handle) }
    }

    private fun save(sweep: JSONObject, s: Stitched, shots: List<Shot>, engine: PanoramaEngine, developer: RawDevelopmentCoordinator): Result {
        val format = CaptureFormat.fromPreference(sweep.optString("format"))
        val developedFormat = DevelopedFormat.fromPreference(sweep.optString("developedFormat"))
        val captureId = sweep.optLong("captureTimeMillis", System.currentTimeMillis())
        val middle = shots[shots.size / 2]
        // The canvas is upright, its shading is applied, and no single frame's noise model describes it.
        val metadata = middle.metadata.copy(exifOrientation = 1, noiseProfile = null)
        val gps = sweep.optJSONObject("gps")?.let {
            GpsLocation(it.getDouble("latitude"), it.getDouble("longitude"), it.optDouble("altitude").takeIf(Double::isFinite), it.getLong("time"))
        }
        val merged = shots.sumOf { it.frames }
        val provenance = MergeProvenance(
            algorithmVersion = "RawLens-Panorama/1", selectedFrames = merged, acceptedFrames = merged, rejectedFrames = 0,
            referenceTimestampNs = metadata.timestampNanos, outputScale = 1, sourceCameraId = metadata.cameraId, lensShadingApplied = true,
            engineLabel = "Panorama, ${engine.label}",
            details = "- Panorama: ${shots.size} shots, ${s.report[8].toInt()} degrees, ${when (s.report[9].toInt()) { 1 -> "cylindrical"; 2 -> "wide-angle (Pannini)"; else -> "flat" }} projection\n")
        val outputs = ArrayList<String>()
        if (format.includesDng) {
            outputs += LinearRgbDngSaver(context).saveBands(s.width, s.height, metadata, provenance,
                CaptureFileNames.panorama(captureId, "dng"), captureId, gps) { y, rows, band ->
                PanoramaNative.nativeRead(s.canvas, y.toLong() * s.width * 3, rows * s.width * 3, band)
            }
        }
        var dw = 0
        var dh = 0
        if (format.includesJpeg) {
            awaitMemory("photo", MIN_DEVELOP_PIXELS)
            val scale = developScale(s.width, s.height, developer)
            dw = (s.width * scale).toInt() and -2
            dh = (s.height * scale).toInt() and -2
            val rgb = map(File(work, "develop.float"), dw.toLong() * dh * 12)
            PanoramaNative.nativeResize(s.canvas, s.width, s.height, rgb, dw, dh)
            val look = MergeScreenSettings.jpeg(prefs, PhotoLutSelection(context).current())
            val develop = BurstMergeRunner.Inputs(jpeg = look, denoise = MergeScreenSettings.denoise(prefs)).mergedRgbDevelopment()
            if (developedFormat == DevelopedFormat.JXL) {
                val developed = developer.developMfsrJxl(rgb, dw, dh, metadata, develop, look = look, jxl = MergeScreenSettings.jxl(prefs))
                outputs += JxlSaver(context).save(developed, metadata, null, captureTimeMillis = captureId, typeSuffix = CaptureFileNames.TYPE_PANO, gps = gps)
            } else {
                val developed = developer.developMfsrJpeg(rgb, dw, dh, metadata, develop, look)
                try {
                    outputs += JpegSaver(context).save(developed, metadata, null, captureTimeMillis = captureId,
                        typeSuffix = CaptureFileNames.TYPE_PANO, gps = gps, description = LinearRgbDngWriter.provenanceBlock(provenance))
                } finally { developed.bitmap.recycle() }
            }
        }
        return Result(outputs, s.width, s.height, dw, dh, engine, s.report[11].toInt())
    }

    /** The developed photo goes through the GPU in one piece: fit its texture limit and the free memory. The DNG keeps full size. */
    private fun developScale(w: Int, h: Int, developer: RawDevelopmentCoordinator): Double {
        val side = (developer.probe(256, 256) as? AmazeCapability.Supported)?.limits?.maxTextureSize ?: 8192
        val room = MergeMemoryBudget.mergeRunHeadroomBytes(context) ?: Long.MAX_VALUE
        val pixels = minOf(MAX_DEVELOP_PIXELS, maxOf(MIN_DEVELOP_PIXELS, room / DEVELOP_BYTES_PER_PIXEL))
        val scale = minOf(1.0, side.toDouble() / maxOf(w, h), sqrt(pixels.toDouble() / (w.toDouble() * h)))
        if (scale < 1) Log.i(TAG, "PANORAMA photo at %.2f of the canvas (texture %d, free %d MB)".format(java.util.Locale.US, scale, side, room shr 20))
        return scale
    }

    private fun map(file: File, bytes: Long): ByteBuffer = RandomAccessFile(file, "rw").use {
        if (it.length() != bytes) it.setLength(bytes)
        it.channel.map(FileChannel.MapMode.READ_WRITE, 0, bytes).order(ByteOrder.nativeOrder())
    }

    companion object {
        const val TAG = "PanoramaStitch"
        private const val MAX_CANVAS_PIXELS = 100_000_000L
        private const val MAX_DEVELOP_PIXELS = 50_000_000L
        private const val MIN_DEVELOP_PIXELS = 12_000_000L
        /** Half-float textures, sharpening copy and bitmap per output pixel; the float input is a mapped file. */
        private const val DEVELOP_BYTES_PER_PIXEL = 32L
        private const val RENDER_ROWS = 512
        /** Least free memory for any step: demosaic textures and staging of one shot. HDR+ and MFSR v2 also plan their own. */
        private const val STEP_BYTES_PER_PIXEL = 48L
        private const val MEMORY_WAIT_MS = 30_000L
    }
}

/** Finished sweeps waiting for their picture: one at a time, survives leaving the app, retried once after a crash. */
internal object PanoramaJobs {
    class State(val text: String, val fraction: Float, val running: Boolean, val failed: Boolean = false)

    private val worker = java.util.concurrent.Executors.newSingleThreadExecutor { Thread(it, "PanoramaStitch") }
    private val queued = HashSet<String>()
    private val main = android.os.Handler(android.os.Looper.getMainLooper())
    @Volatile var state: State? = null
        private set
    /** UI thread. */
    var listener: ((State) -> Unit)? = null

    private fun publish(next: State) {
        state = next.takeIf { it.running }
        main.post { listener?.invoke(next) }
    }

    fun root(context: Context): File =
        context.getExternalFilesDir(PanoramaSweep.STAGE_SUBDIR) ?: File(context.filesDir, PanoramaSweep.STAGE_SUBDIR)

    /** Sweeps whose picture was never made (app killed): start them again, but not one that keeps crashing. */
    fun resumePending(context: Context) {
        val app = context.applicationContext
        worker.execute {
            root(app).listFiles { f -> f.isDirectory && File(f, "sweep.json").exists() && !File(f, DONE).exists() && PanoramaSweep.isCurrent(f) }
                ?.sortedBy { it.name }?.forEach { if (attempts(it) < MAX_ATTEMPTS) enqueue(app, it) }
        }
    }

    private fun attempts(dir: File) = runCatching { File(dir, ATTEMPTS).readText().trim().toInt() }.getOrDefault(0)

    fun enqueue(context: Context, dir: File) {
        val app = context.applicationContext
        synchronized(queued) { if (!queued.add(dir.name)) return }
        ProcessingWork.begin(app)
        worker.execute {
            try {
                File(dir, ATTEMPTS).writeText((attempts(dir) + 1).toString())
                publish(State("Panorama: starting", 0f, true))
                val r = PanoramaStitchJob(app, dir).run { text, done, total -> publish(State("Panorama: $text", done.toFloat() / total, true)) }
                File(dir, DONE).writeText(r.outputs.joinToString("\n"))
                val keep = app.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE).getBoolean(PanoramaEngine.PREF_KEEP, false)
                if (!keep) dir.deleteRecursively()
                val mp = Math.round(r.width.toDouble() * r.height / 1e6)
                publish(State(if (r.weakPairs > 0) "PANORAMA SAVED: $mp MP, CHECK THE SEAMS" else "PANORAMA SAVED: $mp MP", 1f, false))
            } catch (failure: Throwable) {
                // Not this sweep's fault: do not use up its attempts.
                if (failure is PanoramaStitchJob.MemoryShortException) File(dir, ATTEMPTS).writeText((attempts(dir) - 1).coerceAtLeast(0).toString())
                if (failure is VirtualMachineError && failure !is OutOfMemoryError) throw failure
                Log.e(PanoramaStitchJob.TAG, "panorama failed, bursts kept in ${dir.absolutePath}", failure)
                publish(State("PANORAMA FAILED: ${failure.message ?: failure.javaClass.simpleName}", 0f, false, failed = true))
            } finally {
                synchronized(queued) { queued.remove(dir.name) }
                ProcessingWork.end(app)
            }
        }
    }

    private const val DONE = "done"
    private const val ATTEMPTS = "attempts"
    private const val MAX_ATTEMPTS = 2
}
