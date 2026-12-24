// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.os.Process
import android.provider.MediaStore
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.TimeUnit

/** One-shot phone-only capture; no ADB channel, persistent root server, or vendor binary shipped. */
internal object LapisRootCapture {
    data class Settings(val iso: Int, val exposureNanos: Long, val orientation: Int,
                        val gains: List<Float>, val focusDiopters: Float)

    /**
     * [onCameraReleased] runs (on this thread) as soon as the worker has restored the camera; the
     * 200 MP mode then keeps converting in the background before the DNG is published.
     */
    fun capture(context: Context, mode: LapisRootProfile.Mode, settings: Settings,
                outputFormat: CaptureFormat = CaptureFormat.DNG_ONLY,
                jpegSettings: JpegOutputSettings = JpegOutputSettings(),
                denoise: DenoiseSettings = DenoiseSettings(),
                /** Develop settings of the LK-R 50 MP merge (scene meter, compensation). */
                mergeDevelopment: RawDevelopmentSettings = RawDevelopmentSettings(denoise = denoise),
                /** Crop mode of the main lens (1 = none): DNGs get DefaultCrop, developed photos are cropped. */
                cropFactor: Float = 1f,
                onCameraReleased: () -> Unit = {}): String {
        require(LapisRootProfile.supported() && mode != LapisRootProfile.Mode.NORMAL)
        require(settings.gains.size == 4 && settings.gains.all { it.isFinite() && it > 0 })
        val job = File(context.noBackupFilesDir, "lapis-captures/${UUID.randomUUID()}").apply { check(mkdirs()) }
        try {
            // Setting "200 MP original DNG" (0 = off: the 200->50 MP path below is unchanged).
            val originals = if (mode == LapisRootProfile.Mode.HEXADECA_200)
                LapisRootProfile.preferences(context).getInt(ORIGINAL_FRAMES_KEY, 0).coerceIn(0, 16) else 0
            if (originals > 0) {
                File(job, "original200-request").writeText(originals.toString())
                File(job, "original200-output").writeText(
                    LapisRootProfile.preferences(context).getInt(ORIGINAL_OUTPUT_KEY, 0).coerceIn(0, 2).toString())
            }
            else if (mode.isHexa && outputFormat.includesJpeg) {
                File(job, "develop-request").writeText("bayer16-sum-detail-v1")
                if (jpegSettings.quadDirect && !denoise.rawDenoise.active) File(job, "develop-rgb-request").writeText("hgfu-rgb-v1")
            }
            if (mode.isHexa) File(job, HgfNoise.REQUEST_FILE).writeText(HgfNoise.level.scale.toString())
            if (mode.isHexa &&
                LapisRootProfile.preferences(context).getBoolean("hexa_phase_fit", false))
                File(job, "phase-fit-request").writeText("rawr-stride3")
            val app = context.applicationInfo
            val args = listOf(mode.argument, job.path, app.sourceDir, app.nativeLibraryDir, Process.myUid().toString(),
                settings.iso.toString(), settings.exposureNanos.toString(), settings.orientation.toString(),
                settings.gains.joinToString(","), "v1", settings.focusDiopters.toString())
            val command = "CLASSPATH=${quote(app.sourceDir)} exec app_process /system/bin " +
                "com.matthew.rawlens.LapisRootCameraWorker " + args.joinToString(" ", transform = ::quote)
            val log = File(job, "worker.log")
            val root = ProcessBuilder("su", "-M", "-c", command).redirectErrorStream(true).redirectOutput(log).start()
            val released = File(job, "camera-released.json")
            var notified = false
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(240)
            while (!root.waitFor(200, TimeUnit.MILLISECONDS)) {
                if (!notified && released.isFile) { notified = true; onCameraReleased() }
                if (System.nanoTime() > deadline) {
                    root.destroyForcibly()
                    throw IOException("Root capture timed out; recovery watchdog will restore the camera")
                }
            }
            if (!notified) onCameraReleased()
            val reportFile = File(job,"report.json")
            val report = reportFile.takeIf(File::isFile)?.readText()?.let(::JSONObject)
            if (root.exitValue() != 0 || report?.optBoolean("restored") != true) {
                val error = report?.optString("error")?.takeIf(String::isNotBlank)
                    ?: "Root access unavailable. Restore temporary root with GhostLock and grant RawLens access in KernelSU."
                throw IOException(error)
            }
            if (originals > 0) return publishOriginals(context, job, report, outputFormat, jpegSettings, mergeDevelopment, cropFactor)
            val fifty = mode == LapisRootProfile.Mode.FULL || mode == LapisRootProfile.Mode.HEXADECA_200
            val width = if (fifty) 8160 else 4080
            val height = if (fifty) 6120 else if (mode.hexaZoom > 1) 3056 else 3060
            require(report.getInt("width") == width && report.getInt("height") == height && report.getBoolean("quadrantsPopulated"))
            val dng = File(job,"capture.dng")
            LapisDngValidation.validate(dng,width,height,reducedHexadeca = mode.isHexa,
                expectedBlackLevel = if (mode.isHexa) report.getDouble("blackLevel") else 64.0)
            // After validation (which checks the full readout is kept): the crop is metadata only.
            DngCaptureMetadata.applyCrop(dng, cropFactor)
            val captureTime = System.currentTimeMillis()
            val stem = "IMG_${captureTime}_${when (mode) {
                LapisRootProfile.Mode.FULL -> "50MP"; LapisRootProfile.Mode.HEXADECA_200 -> "200TO50MP"
                LapisRootProfile.Mode.HEXA_2X -> "200MP2X"; LapisRootProfile.Mode.HEXA_4X -> "200MP4X"; else -> "SENSOR2X" }}"
            val saved = ArrayList<String>()
            val dngName = if (mode.isHexa)
                CaptureFileNames.fileName(captureTime, when (mode.hexaZoom) { 2 -> "200MP2X"; 4 -> "200MP4X"; else -> "200TO50MP" }, "dng") else "$stem.dng"
            fun publishDng() {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME,dngName)
                    put(MediaStore.Images.Media.MIME_TYPE,"image/x-adobe-dng")
                    put(MediaStore.Images.Media.RELATIVE_PATH,"DCIM/RawLens")
                    put(MediaStore.Images.Media.IS_PENDING,1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,values) ?: error("Cannot create DNG media entry")
                try {
                    resolver.openOutputStream(uri,"w")!!.use { output -> dng.inputStream().use { it.copyTo(output) } }
                    values.clear(); values.put(MediaStore.Images.Media.IS_PENDING,0)
                    check(resolver.update(uri,values,null,null) == 1)
                } catch (failure: Throwable) { resolver.delete(uri,null,null); throw failure }
                saved += dngName
            }
            if (!mode.isHexa || outputFormat.includesDng) publishDng()
            if (mode.isHexa && outputFormat.includesJpeg) {
                try {
                    saved += LapisHexaDevelop.save(context, job, width, height, captureTime, jpegSettings, denoise, cropFactor)
                } catch (failure: Exception) {
                    // A development failure must never delete a validated sensor capture.
                    if (saved.isEmpty()) publishDng()
                    report.put("jpegError", failure.message ?: failure.javaClass.simpleName)
                    android.util.Log.w("RawLensCamera", "200→50 MP JPEG failed; CFA DNG saved", failure)
                }
            }
            // Retain capture provenance privately; the RAW contains an explicit mode description too.
            File(context.noBackupFilesDir,"lapis-last-capture.json").writeText(report.put("fileName",saved.joinToString(" + ")).toString(2))
            return saved.joinToString(" + ") + if (report.has("jpegError")) " • JPEG failed; DNG saved" else ""
        } finally {
            for (name in listOf("worker.log", "report.json")) runCatching {
                File(job, name).takeIf(File::isFile)?.copyTo(File(context.noBackupFilesDir,"lapis-last-$name"),overwrite = true)
            }
            // Worker removes the vendor-labelled temporary file while still root.
            job.deleteRecursively()
        }
    }

    const val ORIGINAL_FRAMES_KEY = "hexa_original_frames"
    /** With 2+ original frames: 0 = original DNGs, 1 = one LK-R 50 MP merge (LapisBlockMerge), 2 = both. */
    const val ORIGINAL_OUTPUT_KEY = "hexa_original_output"

    /** Original 200 MP frames (8x8-CFA DNGs written by the worker) into DCIM/RawLens. */
    private fun publishOriginals(context: Context, job: File, report: JSONObject, outputFormat: CaptureFormat,
                                 jpeg: JpegOutputSettings, development: RawDevelopmentSettings, cropFactor: Float): String {
        val count = report.optInt("originals", 0)
        val quads = report.optInt("quad50", 0)
        require((count > 0 || quads >= 2) && report.getInt("width") == 16320 && report.getInt("height") == 12240) { "No original 200 MP frames" }
        val captureTime = System.currentTimeMillis()
        val saved = ArrayList<String>()
        var mergeError: String? = null
        if (quads >= 2) {
            try {
                saved += LapisBlockMerge.save(context, job, quads, captureTime, outputFormat, jpeg, development, cropFactor)
            } catch (failure: Throwable) {
                // The original DNGs (when chosen) still save; a merge-only capture reports the failure.
                mergeError = failure.message ?: failure.javaClass.simpleName
                android.util.Log.w("RawLensCamera", "200 MP LK-R merge failed", failure)
                if (count == 0) throw java.io.IOException("200 MP merge failed: $mergeError", failure)
            }
        }
        val resolver = context.contentResolver
        for (k in 0 until count) {
            val dng = File(job, String.format(java.util.Locale.ROOT, "original200_%02d.dng", k))
            require(dng.length() > 16320L * 12240 * 2) { "Original 200 MP DNG ${k + 1} incomplete" }
            DngCaptureMetadata.applyCrop(dng, cropFactor)
            val name = CaptureFileNames.fileName(captureTime, if (count == 1) "200MP" else "200MP_${k + 1}of$count", "dng")
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/x-adobe-dng")
                put(MediaStore.Images.Media.RELATIVE_PATH, "DCIM/RawLens")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: error("Cannot create DNG media entry")
            try {
                resolver.openOutputStream(uri, "w")!!.use { output -> dng.inputStream().use { it.copyTo(output) } }
                values.clear(); values.put(MediaStore.Images.Media.IS_PENDING, 0)
                check(resolver.update(uri, values, null, null) == 1)
            } catch (failure: Throwable) { resolver.delete(uri, null, null); throw failure }
            dng.delete()
            saved += name
        }
        File(context.noBackupFilesDir, "lapis-last-capture.json").writeText(report.put("fileName", saved.joinToString(" + "))
            .apply { mergeError?.let { put("mergeError", it) } }.toString(2))
        val dngs = if (count == 1) saved.last() else "$count × 200 MP DNG"
        return when {
            quads >= 2 && count == 0 -> saved.joinToString(" + ")
            quads >= 2 && mergeError == null -> saved.first() + " + " + dngs
            mergeError != null -> "$dngs • merge failed"
            else -> if (count == 1) saved.single() else dngs
        }
    }

    private fun quote(value: String): String = "'" + value.replace("'", "'\\''") + "'"
}
