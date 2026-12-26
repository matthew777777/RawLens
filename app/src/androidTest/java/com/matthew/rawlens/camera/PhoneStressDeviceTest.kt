// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Fast use of the whole app, for one run per phone model. [ordinaryUseAtAFastPace] (about 90 s): start, photos,
 * leaving and coming back, every lens, exposure modes, hasty lens switches, restart. [mergesAndVideo] (3 to 4 min):
 * every merge, a bracket, encoded and RAW video. A failed step is noted and the next one still runs.
 * Read the "STEP" and "RESULT" lines (tag PhoneStress). Opt-in: -e rawlensStress true
 */
@RunWith(AndroidJUnit4::class)
class PhoneStressDeviceTest {
    private val ins = InstrumentationRegistry.getInstrumentation()
    private val context = ins.targetContext
    private val failed = ArrayList<String>()
    private lateinit var activity: MainActivity
    private lateinit var controller: RawCameraController

    private fun get(target: Any, name: String): Any? =
        target.javaClass.getDeclaredField(name).apply { isAccessible = true }.get(target)

    private fun fps(): Float = listOf("rawViewfinder", "bguViewfinder").maxOf { name ->
        (get(controller, name)?.let { get(it, "statFps") } as? Float) ?: 0f
    }

    /** RAW frames arrive now, and either viewfinder draws them. */
    private fun live(): Boolean = (get(controller, "rawStreamImages") as Int) >= 5 && fps() > 0f &&
        SystemClock.elapsedRealtime() - (get(controller, "lastRawImageReceivedMs") as Long) < 1000

    private fun wait(limitMs: Long, check: () -> Boolean): Boolean {
        val end = SystemClock.elapsedRealtime() + limitMs
        while (SystemClock.elapsedRealtime() < end) { follow(); if (check()) return true; SystemClock.sleep(50) }
        return check()
    }

    /** Android replaces the screen when a system setting changes or WebView updates (Edge 40 Neo): use the new one. */
    private fun follow() {
        if (!::activity.isInitialized || !activity.isDestroyed) return
        var now: MainActivity? = null
        ins.runOnMainSync {
            now = androidx.test.runner.lifecycle.ActivityLifecycleMonitorRegistry.getInstance()
                .getActivitiesInStage(androidx.test.runner.lifecycle.Stage.RESUMED).filterIsInstance<MainActivity>().firstOrNull()
        }
        now?.let {
            Log.i(TAG, "SCREEN replaced by Android")
            activity = it
            controller = get(it, "controller") as RawCameraController
        }
    }

    private fun step(name: String, limitMs: Long, action: () -> Unit = {}, check: () -> Boolean = ::live) {
        val start = SystemClock.elapsedRealtime()
        follow()
        val ok = runCatching { action(); wait(limitMs, check) }.getOrElse { Log.w(TAG, name, it); false }
        if (!ok) failed += name
        Log.i(TAG, "STEP $name ${if (ok) "ok" else "FAILED"} ${SystemClock.elapsedRealtime() - start}ms fps=${fps()} " +
            "lens=${get(controller, "selectedCameraId")} images=${get(controller, "rawStreamImages")} pss=${android.os.Debug.getPss() / 1024}MB")
        if (!ok) stacks()
    }

    /** After a failed step: what every thread that is not idle is doing, so that a hang shows its place. */
    private fun stacks() = Thread.getAllStackTraces().forEach { (thread, trace) ->
        if (trace.any { "rawlens" in it.className } || trace.firstOrNull()?.className?.startsWith("android.opengl") == true) {
            Log.w(TAG, "STACK ${thread.name} ${thread.state}: " + trace.take(14).joinToString(" < ") { "${it.className.substringAfterLast('.')}.${it.methodName}:${it.lineNumber}" })
        }
    }

    private fun open() {
        val monitor = ins.addMonitor(MainActivity::class.java.name, null, false)
        show()
        activity = ins.waitForMonitorWithTimeout(monitor, 20_000) as? MainActivity ?: throw AssertionError("the app did not open")
        ins.removeMonitor(monitor)
        controller = get(activity, "controller") as RawCameraController
    }

    private fun show() = ins.uiAutomation.executeShellCommand("am start -n ${context.packageName}/${MainActivity::class.java.name}").close()

    private fun files(): Int = context.contentResolver.query(MediaStore.Files.getContentUri("external"),
        arrayOf(MediaStore.Files.FileColumns._ID),
        "${MediaStore.Files.FileColumns.RELATIVE_PATH} LIKE ? AND ${MediaStore.Files.FileColumns.IS_PENDING}=0",
        arrayOf("%RawLens%"), null)?.use { it.count } ?: 0

    private fun saved() = (get(controller, "pendingSaveCount") as AtomicInteger).get() == 0

    /** Opens the app; false on a phone without a RAW camera, which RawLens does not support. */
    private fun begin(): Boolean {
        assumeTrue("Pass -e rawlensStress true", InstrumentationRegistry.getArguments().getString("rawlensStress") == "true")
        for (p in listOf("CAMERA", "RECORD_AUDIO"))
            ins.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.$p").close()
        SystemClock.sleep(1000)
        context.getSharedPreferences("rawlens_settings", Context.MODE_PRIVATE).edit().putBoolean("lens_setup_complete", true)
            .remove(MainActivity.KEY_VF_ENGINE_MODE).commit()   // Auto: a forced engine never falls back
        Log.i(TAG, "PHONE ${android.os.Build.MODEL} api=${android.os.Build.VERSION.SDK_INT} ${android.os.Build.HARDWARE}")
        open()
        // Phones without any RAW camera are not supported; say so instead of failing every step.
        if (!wait(15_000) { controller.switcherCameraIds().isNotEmpty() }) {
            Log.i(TAG, "RESULT no RAW camera on this phone")
            ins.runOnMainSync { activity.finish() }
            return false
        }
        // Listed no RAW and refused it on every lens: the app has to say so and stay calm.
        if (wait(20_000) { live() || controller.switcherCameraIds().isEmpty() } && controller.switcherCameraIds().isEmpty()) {
            Log.i(TAG, "RESULT no lens gives RAW on this phone")
            ins.runOnMainSync { activity.finish() }
            return false
        }
        return true
    }

    private fun end() {
        Log.i(TAG, "RESULT ${if (failed.isEmpty()) "all steps ok" else "FAILED: $failed"}")
        ins.runOnMainSync { activity.finish() }
    }

    @Test fun ordinaryUseAtAFastPace() {
        assumeTrue("no RAW camera", begin())
        try {
            step("start", 25_000)
            for (format in listOf(CaptureFormat.DNG_ONLY, CaptureFormat.JPEG_DNG)) {
                val before = files()
                step("photo $format", 25_000, {
                    ins.runOnMainSync { controller.setCaptureFormat(format) }
                    wait(5_000) { activity.findViewById<View>(R.id.shutter).isEnabled }
                    ins.runOnMainSync { controller.capture() }
                }) { files() > before && saved() }
                step("viewfinder after $format", 8_000)
            }
            step("leave and return", 12_000, {
                context.startActivity(Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                SystemClock.sleep(1500)
                show()
                SystemClock.sleep(1000)
            })
            val lenses = controller.switcherCameraIds()
            Log.i(TAG, "LENSES $lenses")
            val home = get(controller, "selectedCameraId") as String
            for (id in lenses.filter { it != home }.take(4) + home)
                // The Note20 Ultra's camera service needs some 10 s to come back after its fourth lens.
                step("lens $id", 25_000, { controller.selectLens(id); SystemClock.sleep(300) }) {
                    // A lens without RAW must leave the row, with another lens running.
                    (get(controller, "selectedCameraId") == id || id !in controller.switcherCameraIds()) && live()
                }
            focus()
            for (mode in listOf(CaptureExposureMode.PROGRAM, CaptureExposureMode.ZSL, CaptureExposureMode.NIGHT, CaptureExposureMode.AUTO))
                step("mode $mode", 12_000, { ins.runOnMainSync { activity.applyCaptureExposureMode(mode) }; SystemClock.sleep(1000) })
            if (lenses.size > 1) step("hasty lens switches", 15_000, {
                for (id in lenses.filter { it in controller.switcherCameraIds() }.take(3) + home) { controller.selectLens(id); SystemClock.sleep(250) }
            }) { get(controller, "selectedCameraId") == home && live() }
            packedRaw()
            step("restart", 15_000, { ins.runOnMainSync { activity.finish() }; SystemClock.sleep(1500); open() })
        } finally { end() }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    private fun distance(): Float? = controller.snapshotVideoMeteredFocus()

    /**
     * Focus on the main lens: continuous focus runs, a tap ends with an answer and then lets go, a photo works while
     * the tap holds, manual focus moves the lens and automatic focus comes back. The lab is dark and flat, so "not
     * sharp" is a fair answer to a tap; no answer, a lens that stays put, or a focus that never lets go is not.
     */
    private fun focus() {
        val lens = get(controller, "characteristics") as? android.hardware.camera2.CameraCharacteristics ?: return
        val nearest = lens.get(android.hardware.camera2.CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val modes = lens.get(android.hardware.camera2.CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)?.toList().orEmpty()
        Log.i(TAG, "FOCUS lens=${get(controller, "selectedCameraId")} nearest=$nearest modes=$modes " +
            "regions=${lens.get(android.hardware.camera2.CameraCharacteristics.CONTROL_MAX_REGIONS_AF)} now=${distance()}")
        if (nearest <= 0f || modes.none { it != 0 }) { Log.i(TAG, "FOCUS fixed lens, nothing to test"); return }
        val af = get(controller, "touchFocus") as PhotoAutoFocus
        val size = get(controller, "viewfinder") as View
        val taps = (lens.get(android.hardware.camera2.CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0) > 0
        if (taps) for ((name, x, y) in listOf(Triple("centre", 0.5f, 0.5f), Triple("side", 0.25f, 0.3f))) {
            step("focus tap $name", 12_000, {
                controller.setFocusAndMeteringPoint(size.width * x, size.height * y)
                // Not the answer of the tap before.
                wait(2_000) { af.active && !af.completed }
            }) { af.active && af.completed }
            Log.i(TAG, "FOCUS tap $name sharp=${get(af, "focusLocked")} at=${distance()}")
        }
        val before = files()
        step("focus photo while held", 25_000, {
            wait(5_000) { activity.findViewById<View>(R.id.shutter).isEnabled }
            ins.runOnMainSync { controller.capture() }
        }) { files() > before && saved() }
        step("focus lets go", 16_000) { !af.active && live() }
        if (0 in modes) for ((name, target) in listOf("near" to nearest * 0.8f, "far" to nearest * 0.1f)) {
            step("focus manual $name", 5_000, {
                controller.setManualControl(ManualControl.FOCUS_DISTANCE,
                    (target * 1000f).toLong())
                SystemClock.sleep(400)
            }) { reported()?.let { kotlin.math.abs(it - target) <= nearest * 0.15f } == true }
            Log.i(TAG, "FOCUS manual $name asked=$target reported=${reported()}")
        }
        step("focus automatic again", 8_000, {
            controller.setManualControl(ManualControl.FOCUS_DISTANCE, null)
            SystemClock.sleep(500)
        }) { result(android.hardware.camera2.CaptureResult.CONTROL_AF_MODE).let { it != null && it != 0 } && live() }
        Log.i(TAG, "FOCUS automatic state=${result(android.hardware.camera2.CaptureResult.CONTROL_AF_STATE)} at=${reported()}")
    }

    /** From the camera's newest result, not from what the app asked for. */
    private fun <T> result(key: android.hardware.camera2.CaptureResult.Key<T>): T? = runCatching {
        @Suppress("UNCHECKED_CAST")
        controller.javaClass.getDeclaredMethod("latestSensorValue", android.hardware.camera2.CaptureResult.Key::class.java)
            .apply { isAccessible = true }.invoke(controller, key) as T?
    }.getOrNull()

    private fun reported(): Float? = result(android.hardware.camera2.CaptureResult.LENS_FOCUS_DISTANCE)

    /** Where the open lens lists RAW10: picture, pace and photo with it, next to the unpacked times above. */
    private fun packedRaw() {
        val lens = get(controller, "characteristics") as? android.hardware.camera2.CameraCharacteristics ?: return
        val map = lens.get(android.hardware.camera2.CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return
        val sizes = map.getOutputSizes(android.graphics.ImageFormat.RAW10).orEmpty()
        Log.i(TAG, "PACKED raw10=${sizes.joinToString()} white=${lens.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)}")
        val key = controller.activeSettingsKey()
        if (sizes.isEmpty() || key == null) return
        val store = RawFormatPreferenceStore(context)
        val before = store.get(key)
        fun reopen() { ins.runOnMainSync { activity.finish() }; SystemClock.sleep(1500); open() }
        try {
            step("RAW10 start", 15_000, { store.set(key, "RAW10"); reopen() })
            Log.i(TAG, "PACKED streams format=${get(controller, "lastSessionRawFormat")} (RAW10 is 37) stored=${store.get(key)}")
            SystemClock.sleep(2000)
            val count = files()
            step("RAW10 photo", 25_000, {
                wait(5_000) { activity.findViewById<View>(R.id.shutter).isEnabled }
                ins.runOnMainSync { controller.capture() }
            }) { files() > count && saved() }
            SystemClock.sleep(3000)   // The first pictures are still compared or copied.
            step("RAW10 viewfinder", 8_000)
            get(controller, "rawViewfinder")?.let { vf ->
                Log.i(TAG, "PACKED copies=${get(vf, "raw10Copies")} file=${get(vf, "raw10File")} checksLeft=${get(vf, "raw10ChecksLeft")} " +
                    "gles=${get(get(vf, "glesPlane")!!, "draws")}")
            }
        } finally { store.set(key, before) }
    }

    private fun shutter() = ins.runOnMainSync { activity.findViewById<View>(R.id.shutter).performClick() }

    /** Three seconds of RAW Lite where the phone offers it. The take is copied to the app's own folder, to be converted and looked at on a computer. */
    private fun rawLite() {
        val offered = CrawWriter.normalizeCodec(CrawWriter.CODEC_RAW_LITE) == CrawWriter.CODEC_RAW_LITE
        Log.i(TAG, "RAW LITE offered=$offered encoder=${RawLiteEncoder.hardware?.let { "${it.name} ${it.maxWidth}x${it.maxHeight}" }}")
        if (!offered) return
        val prefs = context.getSharedPreferences(MainActivity.PREFS_NAME, android.content.Context.MODE_PRIVATE)
        val had = prefs.contains(MainActivity.KEY_VIDEO_CRAW_CODEC)
        val codec = prefs.getInt(MainActivity.KEY_VIDEO_CRAW_CODEC, 0)
        prefs.edit().putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, CrawWriter.CODEC_RAW_LITE).commit()
        try {
            val before = files()
            step("RAW Lite starts", 30_000, {
                ins.runOnMainSync { activity.encodedVideoEnabled = false; activity.enterVideoMode() }
                SystemClock.sleep(1500)
                shutter()
            }) { activity.videoRecording }
            if (activity.videoRecording) {
                SystemClock.sleep(3000)
                activity.videoRecorder?.snapshot()?.let { Log.i(TAG, "RAW LITE acquired=${it.framesAcquired} encoded=${it.framesEncoded} dropped=${it.framesDropped} " +
                    "gaps=${it.cameraGaps} encodeMs=${it.encodeMsAvg}/${it.encodeMsMax} bytes=${it.fileBytes}") }
                step("RAW Lite saves", 30_000, { shutter() }) { !activity.videoRecording && files() > before && newestVideoPlays() }
                runCatching { keepRawLite() }.onFailure { Log.w(TAG, "RAW LITE copy", it) }
            }
            step("viewfinder after RAW Lite", 20_000, { ins.runOnMainSync { activity.exitVideoMode() }; SystemClock.sleep(700) })
        } finally {
            prefs.edit().apply { if (had) putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, codec) else remove(MainActivity.KEY_VIDEO_CRAW_CODEC) }.commit()
        }
    }

    private fun keepRawLite() = context.contentResolver.query(MediaStore.Files.getContentUri("external"),
        arrayOf(MediaStore.Files.FileColumns._ID), "${MediaStore.Files.FileColumns.DISPLAY_NAME} LIKE ?", arrayOf("%_LITE.craw"),
        "${MediaStore.Files.FileColumns._ID} DESC")?.use { c ->
        if (!c.moveToFirst()) return@use
        val source = android.content.ContentUris.withAppendedId(MediaStore.Files.getContentUri("external"), c.getLong(0))
        context.contentResolver.openInputStream(source)?.use { from ->
            java.io.File(context.getExternalFilesDir(null), "take_LITE.craw").outputStream().use { from.copyTo(it, 1 shl 20) }
        }
    }

    /** Newest video of this app: name, size, length and whether a frame decodes (RAW video has no player: size only). */
    private fun newestVideoPlays(): Boolean = context.contentResolver.query(MediaStore.Files.getContentUri("external"),
        arrayOf(MediaStore.Files.FileColumns._ID, MediaStore.Files.FileColumns.DISPLAY_NAME, MediaStore.Files.FileColumns.SIZE),
        "${MediaStore.Files.FileColumns.RELATIVE_PATH} LIKE ?", arrayOf("%RawLens%"),
        "${MediaStore.Files.FileColumns._ID} DESC")?.use { c ->
        while (c.moveToNext()) {
            val name = c.getString(1) ?: continue
            if (!name.endsWith(".mp4") && !name.endsWith(".mov") && !name.endsWith(".craw")) continue
            val size = c.getLong(2)
            if (name.endsWith(".craw")) { Log.i(TAG, "VIDEO $name size=$size"); return@use size > 1_000_000 }
            val media = android.media.MediaMetadataRetriever()
            return@use try {
                media.setDataSource(context, android.content.ContentUris.withAppendedId(MediaStore.Files.getContentUri("external"), c.getLong(0)))
                val ms = media.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0
                val count = media.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)
                val frame = media.getFrameAtTime(1_000_000L)
                Log.i(TAG, "VIDEO $name size=$size length=${ms}ms frames=$count decodes=${frame != null}")
                ms > 2000 && frame != null
            } finally { media.release() }
        }
        false
    } ?: false

    /** Zero-copy routes made to draw black, as a bad driver would: the app must notice and end on a route that works. */
    @Test fun blackPictureIsReplaced() {
        OnePassCheck.judgeAnything = true   // the lab is dark
        VfScreenCheck.breakRoutes = setOf("vulkan-raw10", "vulkan-image", "vulkan-zero", "vulkan-bridge", "vulkan-plane", "vulkan-copy", "gles-plane", "one-pass buffer", "egl")
        try {
            assumeTrue("no RAW camera", begin())
            step("black routes given up", 25_000) {
                val vf = get(controller, "rawViewfinder")!!
                get(vf, "gpuDisabledForSession") == true && live()
            }
        } finally {
            VfScreenCheck.breakRoutes = emptySet()
            OnePassCheck.judgeAnything = false
            if (::activity.isInitialized) end()
        }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    @Test fun mergesAndVideo() {
        assumeTrue("no RAW camera", begin())
        try {
            step("start", 25_000)
            ins.runOnMainSync { activity.applyCaptureExposureMode(CaptureExposureMode.PROGRAM); controller.setCaptureFormat(CaptureFormat.JPEG_DNG) }
            val plus = controller.hdrPlusSettings(); val sharp = controller.mfsrSettings()
            fun merge(name: String, limitMs: Long, on: () -> Boolean, off: () -> Boolean = { true }, press: () -> Unit = { controller.capture() }) {
                val before = files()
                step(name, limitMs, {
                    wait(10_000) { saved() && on() }
                    SystemClock.sleep(1000)
                    ins.runOnMainSync(press)
                }) { files() > before && saved() }
                wait(10_000) { saved() && off() }
                step("viewfinder after $name", 10_000)
            }
            merge("HDR+", 45_000, { controller.setHdrPlusSettings(plus.copy(enabled = true)) }, { controller.setHdrPlusSettings(plus.copy(enabled = false)) })
            for (engine in MfsrEngine.entries) merge("merge $engine", 75_000,
                { controller.setMfsrSettings(sharp.copy(enabled = true, engine = engine)) }, { controller.setMfsrSettings(sharp.copy(enabled = false)) })
            merge("HDR bracket", 30_000, { true }) { controller.captureHdrBracket() }
            for (encoded in listOf(true, false)) {
                val name = if (encoded) "video" else "RAW video"
                val before = files()
                step("$name starts", 40_000, {
                    ins.runOnMainSync { activity.encodedVideoEnabled = encoded; activity.enterVideoMode() }
                    SystemClock.sleep(2500)
                    shutter()
                }) { activity.videoRecording }
                if (activity.videoRecording) {
                    SystemClock.sleep(5000)
                    step("$name saves", 30_000, { shutter() }) {
                        !activity.videoRecording && files() > before && newestVideoPlays()
                    }
                }
                step("photo after $name", 20_000, { ins.runOnMainSync { activity.exitVideoMode() }; SystemClock.sleep(1000) })
            }
        } finally { end() }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    /** JPEG photos one after the other for a minute, for a driver that hangs now and then; stops at the first photo that is not saved. */
    @Test fun manyPhotos() {
        assumeTrue("no RAW camera", begin())
        try {
            step("start", 25_000)
            ins.runOnMainSync { controller.setCaptureFormat(CaptureFormat.JPEG_DNG) }
            val end = SystemClock.elapsedRealtime() + 60_000
            var taken = 0
            while (failed.isEmpty() && SystemClock.elapsedRealtime() < end) {
                val before = files()
                step("photo ${++taken}", 25_000, {
                    wait(8_000) { saved() && activity.findViewById<View>(R.id.shutter).isEnabled }
                    ins.runOnMainSync { controller.capture() }
                }) { files() > before && saved() }
            }
        } finally { end() }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    /** Only the RAW Lite take, for phones that passed the rest already. */
    @Test fun rawLiteOnly() {
        assumeTrue("no RAW camera", begin())
        try { step("start", 25_000); rawLite() } finally { end() }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    /** The shortest useful look at a release, about 20 s: start, photo, HDR+ photo, a video with the app's own button, photo. */
    @Test fun releaseCheck() {
        assumeTrue("no RAW camera", begin())
        try {
            step("start", 25_000)
            fun photo(name: String, limitMs: Long) {
                val before = files()
                step(name, limitMs, {
                    wait(8_000) { saved() && activity.findViewById<View>(R.id.shutter).isEnabled }
                    ins.runOnMainSync { controller.capture() }
                }) { files() > before && saved() }
            }
            ins.runOnMainSync { controller.setCaptureFormat(CaptureFormat.JPEG_DNG) }
            photo("photo", 25_000)
            val plus = controller.hdrPlusSettings()
            wait(10_000) { saved() && controller.setHdrPlusSettings(plus.copy(enabled = true)) }
            SystemClock.sleep(500)
            photo("HDR+", 40_000)
            wait(10_000) { saved() && controller.setHdrPlusSettings(plus.copy(enabled = false)) }
            step("viewfinder after HDR+", 8_000)
            val before = files()
            step("video starts", 40_000, {
                ins.runOnMainSync { activity.encodedVideoEnabled = true; activity.enterVideoMode() }
                SystemClock.sleep(1500)
                shutter()
            }) { activity.videoRecording }
            if (activity.videoRecording) {
                SystemClock.sleep(3500)
                step("video saves", 30_000, { shutter() }) { !activity.videoRecording && files() > before && newestVideoPlays() }
            }
            step("viewfinder after video", 20_000, { ins.runOnMainSync { activity.exitVideoMode() }; SystemClock.sleep(700) })
            photo("photo after video", 25_000)
            // -e merges true: about a minute more, for one phone per kind of graphics chip.
            if (InstrumentationRegistry.getArguments().getString("merges") == "true") {
                val rawBefore = files()
                step("RAW video starts", 30_000, {
                    ins.runOnMainSync { activity.encodedVideoEnabled = false; activity.enterVideoMode() }
                    SystemClock.sleep(1500)
                    shutter()
                }) { activity.videoRecording }
                if (activity.videoRecording) {
                    SystemClock.sleep(3000)
                    step("RAW video saves", 30_000, { shutter() }) { !activity.videoRecording && files() > rawBefore && newestVideoPlays() }
                }
                step("viewfinder after RAW video", 20_000, { ins.runOnMainSync { activity.exitVideoMode() }; SystemClock.sleep(700) })
                rawLite()
                val sharp = controller.mfsrSettings()
                for (engine in MfsrEngine.entries) {
                    wait(10_000) { saved() && controller.setMfsrSettings(sharp.copy(enabled = true, engine = engine)) }
                    SystemClock.sleep(500)
                    photo("merge $engine", 60_000)
                }
                wait(10_000) { saved() && controller.setMfsrSettings(sharp.copy(enabled = false)) }
                step("viewfinder after merges", 10_000)
            }
        } finally { end() }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    private companion object { const val TAG = "PhoneStress" }
}
