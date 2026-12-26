// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.Instrumentation
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.ActivityInfo
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.CompoundButton
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * What an impatient owner does to the app: it is closed, left and put to sleep while it saves, merges and
 * records; settings are opened everywhere; every video codec records. Each test is one suite of 1 to 5 minutes.
 * A failed step is noted and the next one still runs. Read the "STEP", "NOTE" and "RESULT" lines (tag
 * ReleaseStress). The settings are put back at the end. Opt-in: -e rawlensStress true
 */
@RunWith(AndroidJUnit4::class)
class ReleaseStressDeviceTest {
    private val ins: Instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context: Context = ins.targetContext
    private val failed = ArrayList<String>()
    private lateinit var activity: MainActivity
    private lateinit var controller: RawCameraController
    private val prefs: SharedPreferences get() = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)

    // ------------------------------------------------------------------ helpers

    private fun get(target: Any, name: String): Any? = target.javaClass.getDeclaredField(name).apply { isAccessible = true }.get(target)
    private fun shell(command: String) = android.os.ParcelFileDescriptor.AutoCloseInputStream(
        ins.uiAutomation.executeShellCommand(command)).use { it.readBytes().decodeToString() }
    private fun ui(action: () -> Unit) = ins.runOnMainSync(action)
    private fun until(limitMs: Long, check: () -> Boolean): Boolean {
        val end = SystemClock.elapsedRealtime() + limitMs
        while (SystemClock.elapsedRealtime() < end) { if (check()) return true; SystemClock.sleep(50) }
        return check()
    }
    private fun fps() = listOf("rawViewfinder", "bguViewfinder").maxOf { n -> (get(controller, n)?.let { get(it, "statFps") } as? Float) ?: 0f }
    private fun live() = (get(controller, "rawStreamImages") as Int) >= 5 && fps() > 0f &&
        SystemClock.elapsedRealtime() - (get(controller, "lastRawImageReceivedMs") as Long) < 1000
    private fun saved() = (get(controller, "pendingSaveCount") as AtomicInteger).get() == 0
    private fun shutter() = ui { activity.findViewById<View>(R.id.shutter).performClick() }

    private class Shot(val id: Long, val name: String, val size: Long)
    /** Finished files of this app, newest first. */
    private fun files(): List<Shot> = context.contentResolver.query(MediaStore.Files.getContentUri("external"),
        arrayOf("_id", "_display_name", "_size"), "relative_path LIKE ? AND is_pending=0 AND _display_name LIKE 'IMG%'", arrayOf("%RawLens%"),
        "_id DESC")?.use { c -> buildList { while (c.moveToNext()) add(Shot(c.getLong(0), c.getString(1) ?: "", c.getLong(2))) } }.orEmpty()

    private fun step(name: String, limitMs: Long, action: () -> Unit = {}, check: () -> Boolean = ::live): Boolean {
        val from = SystemClock.elapsedRealtime()
        val ok = runCatching { action(); until(limitMs, check) }.getOrElse { Log.w(TAG, name, it); false }
        if (!ok) failed += name
        Log.i(TAG, "STEP $name ${if (ok) "ok" else "FAILED"} ${SystemClock.elapsedRealtime() - from}ms fps=${fps()} " +
            "pss=${android.os.Debug.getPss() / 1024}MB native=${android.os.Debug.getNativeHeapAllocatedSize() shr 20}MB")
        if (!ok) Thread.getAllStackTraces().forEach { (t, trace) -> if (trace.any { "rawlens" in it.className })
            Log.w(TAG, "STACK ${t.name} ${t.state}: " + trace.take(12).joinToString(" < ") { "${it.className.substringAfterLast('.')}.${it.methodName}:${it.lineNumber}" }) }
        return ok
    }

    private fun show() = shell("am start -n ${context.packageName}/${MainActivity::class.java.name}")
    private fun open() {
        val monitor = ins.addMonitor(MainActivity::class.java.name, null, false)
        show()
        activity = ins.waitForMonitorWithTimeout(monitor, 20_000) as? MainActivity ?: throw AssertionError("the app did not open")
        ins.removeMonitor(monitor)
        controller = get(activity, "controller") as RawCameraController
    }
    /** A switch may open a system page (a permission): back to the app, whose screen may be a new one by then. */
    private fun backToApp() {
        if (!activity.isDestroyed && activity.hasWindowFocus()) return
        Log.i(TAG, "NOTE a system page was open")
        shell("input keyevent KEYCODE_BACK")   // starting the app again would only bring that page forward
        SystemClock.sleep(1500)
        ui { androidx.test.runner.lifecycle.ActivityLifecycleMonitorRegistry.getInstance()
            .getActivitiesInStage(androidx.test.runner.lifecycle.Stage.RESUMED).filterIsInstance<MainActivity>().firstOrNull()?.let {
                activity = it; controller = get(it, "controller") as RawCameraController } }
    }
    private fun close() { ui { activity.finish() }; SystemClock.sleep(700) }
    private fun home() { shell("input keyevent KEYCODE_HOME") }
    /** A phone with a PIN would stay locked: the screen-off steps are left out there. */
    private val mayLock get() = !context.getSystemService(android.app.KeyguardManager::class.java).isDeviceSecure
    private fun sleepPhone() { shell("input keyevent KEYCODE_SLEEP") }
    private fun wakePhone() { shell("input keyevent KEYCODE_WAKEUP"); SystemClock.sleep(400); shell("wm dismiss-keyguard"); SystemClock.sleep(400); show() }

    /** Runs a suite with the owner's settings kept safe. */
    private fun suite(work: () -> Unit) {
        assumeTrue("Pass -e rawlensStress true", InstrumentationRegistry.getArguments().getString("rawlensStress") == "true")
        for (p in listOf("CAMERA", "RECORD_AUDIO", "ACCESS_FINE_LOCATION", "ACCESS_COARSE_LOCATION")) shell("pm grant ${context.packageName} android.permission.$p")
        shell("cmd notification allow_dnd ${context.packageName}")   // else its switch opens a system page
        val before = HashMap(prefs.all)
        prefs.edit().putBoolean("lens_setup_complete", true).commit()
        try {
            open()
            step("start", 25_000)
            work()
        } finally {
            Log.i(TAG, "RESULT ${if (failed.isEmpty()) "all steps ok" else "FAILED: $failed"}")
            runCatching { ui { activity.finish() } }
            SystemClock.sleep(500)
            prefs.edit().clear().apply { before.forEach { (k, v) -> when (v) {
                is Boolean -> putBoolean(k, v); is Int -> putInt(k, v); is Long -> putLong(k, v); is Float -> putFloat(k, v)
                is String -> putString(k, v); is Set<*> -> putStringSet(k, v.filterIsInstance<String>().toSet())
            } } }.commit()
        }
        assertTrue("failed steps: $failed", failed.isEmpty())
    }

    /** A tap while the camera restarts for a new setting is ignored: wait for a picture that stays. */
    private fun photoReady(): Boolean {
        fun ready() = saved() && live() && activity.findViewById<View>(R.id.shutter).isEnabled
        return until(20_000) { ready() && run { SystemClock.sleep(800); ready() } }
    }

    /** A shot ([press]), then something rude ([then]); the photo has to arrive, and the viewfinder after [back]. */
    private fun rude(name: String, limitMs: Long, back: () -> Unit = {}, press: () -> Unit = { controller.capture() }, then: () -> Unit) {
        photoReady()
        val had = files().mapTo(HashSet()) { it.id }
        // The name carries the time of the shot: a late file of the photo before does not count.
        val since = "IMG_" + java.text.SimpleDateFormat("yyyyMMdd_HHmmss_SSS", java.util.Locale.US).format(System.currentTimeMillis())
        fun new() = files().filter { it.id !in had && it.name >= since && it.size > 100_000 }
        step("$name: photo arrives", limitMs, { ui(press); then() }) { new().isNotEmpty() }
        if ((prefs.getString(MainActivity.KEY_CAPTURE_FORMAT, "") ?: "").startsWith("JPEG"))
            step("$name: JPEG too", 60_000) { new().any { it.name.endsWith(".jpg") } }
        Log.i(TAG, "NOTE $name: ${new().joinToString { it.name }}")
        step("$name: viewfinder", 20_000, back)
    }

    private fun sharp(engine: MfsrEngine?) = until(12_000) { saved() && controller.setMfsrSettings(
        controller.mfsrSettings().let { if (engine == null) it.copy(enabled = false) else it.copy(enabled = true, engine = engine) }) }
    private fun plus(on: Boolean) = until(12_000) { saved() && controller.setHdrPlusSettings(controller.hdrPlusSettings().copy(enabled = on)) }

    // ------------------------------------------------------------------ closing the app

    @Test fun closingWhilePhotosSave() = suite {
        ui { activity.selectPhotoFormat(CaptureFormat.JPEG_DNG, DevelopedFormat.JPEG) }
        rude("home at once", 25_000, { show() }) { home() }
        rude("closed at once", 25_000, { open() }) { ui { activity.finish() } }
        if (mayLock) rude("screen off at once", 25_000, { wakePhone() }) { sleepPhone() }
        rude("closed after 300 ms", 25_000, { open() }) { SystemClock.sleep(300); ui { activity.finish() } }
        photoReady()
        val had = files().size
        step("ten fast taps", 60_000, { repeat(10) { shutter(); SystemClock.sleep(120) } }) { files().size > had && saved() }
        Log.i(TAG, "NOTE ten fast taps made ${files().size - had} files")
        step("viewfinder after fast taps", 10_000)
        close()   // open() waits for a new screen
        for ((i, ms) in listOf(1500L, 900, 500, 300, 150, 80, 30, 600, 200, 1200, 50, 400).withIndex()) {
            runCatching { open() }.onFailure { failed += "open $i"; Log.w(TAG, "open $i", it) }
            SystemClock.sleep(ms)
            ui { activity.finish() }
            SystemClock.sleep(ms / 2)
        }
        step("open after 12 quick openings", 25_000, { SystemClock.sleep(500); open() })
        repeat(6) { home(); SystemClock.sleep(150L + 150 * it); show(); SystemClock.sleep(200L * it) }
        step("six quick returns", 20_000)
        if (mayLock) {
            repeat(3) { sleepPhone(); SystemClock.sleep(700); wakePhone(); SystemClock.sleep(300) }
            step("screen off and on three times", 20_000)
        }
        shell("am send-trim-memory ${context.packageName} RUNNING_CRITICAL")
        step("memory warning", 10_000, { SystemClock.sleep(500) })
        rude("photo after all that", 25_000) {}
    }

    @Test fun closingWhileMerging() = suite {
        ui { activity.applyCaptureExposureMode(CaptureExposureMode.PROGRAM); activity.selectPhotoFormat(CaptureFormat.JPEG_DNG, DevelopedFormat.JPEG) }
        plus(true)
        rude("HDR+ then home", 60_000, { show() }) { SystemClock.sleep(900); home() }
        rude("HDR+ then closed", 60_000, { open() }) { SystemClock.sleep(900); ui { activity.finish() } }
        plus(false)
        for (engine in MfsrEngine.entries) {
            sharp(engine)
            rude("$engine then home", 120_000, { show() }) { SystemClock.sleep(2500); home() }
            sharp(engine)
            rude("$engine then closed", 120_000, { open() }) { SystemClock.sleep(2500); ui { activity.finish() } }
            if (mayLock) sharp(engine)
            if (mayLock) rude("$engine then screen off", 120_000, { wakePhone() }) { SystemClock.sleep(2500); sleepPhone() }
        }
        for (engine in MfsrEngine.entries) {
            sharp(engine)
            photoReady()
            step("$engine merge starts", 20_000, { ui { controller.capture() } }) { MergeCancel.count > 0 }
            SystemClock.sleep(1500)
            step("$engine cancelled", 40_000, { MergeCancel.cancelAll { LkrBridge.nativeStopMerge(true) } }) { MergeCancel.count == 0 && saved() }
            step("viewfinder after cancel", 15_000)
            rude("$engine after a cancel", 120_000) {}
        }
        sharp(null)
        rude("plain photo after merges", 25_000) {}
    }

    @Test fun manyMergesAtOnce() = suite {
        ui { activity.applyCaptureExposureMode(CaptureExposureMode.PROGRAM); activity.selectPhotoFormat(CaptureFormat.JPEG, DevelopedFormat.JPEG) }
        for (engine in listOf(MfsrEngine.LKR, MfsrEngine.MFSR)) {
            sharp(engine); photoReady()
            val had = files().size
            var taps = 0
            val from = SystemClock.elapsedRealtime()
            while (SystemClock.elapsedRealtime() - from < 25_000 && taps < 5) {
                if (activity.findViewById<View>(R.id.shutter).isEnabled) { shutter(); taps++ }
                SystemClock.sleep(3500)
            }
            ui { activity.showSettings(5) }   // the merge page, while merges run
            SystemClock.sleep(1500)
            ui { activity.settingsDialog?.dismiss() }
            step("$engine: $taps taps in a row", 240_000) { MergeCancel.count == 0 && saved() && files().size > had }
            Log.i(TAG, "NOTE $engine: ${files().size - had} photos for $taps taps")
            step("viewfinder after $engine queue", 15_000)
        }
        sharp(null)
        for (mode in listOf(BurstSaveMode.CRAW, BurstSaveMode.CRAW_ONLY)) {
            sharp(MfsrEngine.LKR); photoReady()
            val had = files().firstOrNull()?.id ?: 0
            step("save burst as ${mode.label}", 120_000, { ui { activity.setBurstSaveMode(mode) }; photoReady(); shutter() }) {
                files().any { it.id > had && it.name.endsWith(".craw") && it.size > 1_000_000 } && saved() && MergeCancel.count == 0 }
        }
        ui { activity.setBurstSaveMode(BurstSaveMode.OFF) }
        sharp(null)
        step("viewfinder at the end", 15_000)
    }

    // ------------------------------------------------------------------ video

    private fun video(encoded: Boolean) { ui { activity.encodedVideoEnabled = encoded; if (!activity.isVideoMode) activity.enterVideoMode() }; SystemClock.sleep(1500) }
    private fun roll(name: String) = step("$name starts", 45_000, { shutter() }) { activity.videoRecording }
    private fun plays(had: Long, minMs: Long): Boolean {
        val f = files().firstOrNull { it.id > had && (it.name.endsWith(".mp4") || it.name.endsWith(".mov") || it.name.endsWith(".craw")) } ?: return false
        if (f.name.endsWith(".craw")) return (f.size > 1_000_000).also { if (it) Log.i(TAG, "NOTE ${f.name} ${f.size shr 20} MB") }
        if (f.name.endsWith(".mov") || prefs.getString(MainActivity.KEY_VIDEO_CODEC, "") == "APV") // Android has no decoder for these
            return (f.size > 1_000_000).also { if (it) Log.i(TAG, "NOTE ${f.name} ${f.size shr 20} MB") }
        val media = MediaMetadataRetriever()
        return try {
            media.setDataSource(context, ContentUris.withAppendedId(MediaStore.Files.getContentUri("external"), f.id))
            val ms = media.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0
            val frames = media.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)
            (ms >= minMs && media.getFrameAtTime(ms * 500) != null).also { if (it) Log.i(TAG, "NOTE ${f.name} ${ms}ms $frames frames") }
        } catch (e: Exception) { false } finally { media.release() }
    }
    private fun take(name: String, ms: Long, minMs: Long = ms / 2, stop: () -> Unit = { shutter() }, back: () -> Unit = {}) {
        val had = files().firstOrNull()?.id ?: 0
        if (!roll(name)) { ui { activity.exitVideoMode() }; SystemClock.sleep(1500); return }
        SystemClock.sleep(ms)
        val stats = activity.encodedVideoRecorder?.snapshot()
        if (stats != null) Log.i(TAG, "NOTE $name graded=${stats.framesGraded} dropped=${stats.framesDropped}")
        step("$name saves", 60_000, stop) { plays(had, minMs) }
        back()
        step("$name: ready again", 25_000) { !activity.videoRecording && activity.encodedVideoRecorder == null && activity.videoRecorder == null &&
            activity.findViewById<View>(R.id.shutter).isEnabled }
    }

    @Test fun closingWhileRecording() = suite {
        for (encoded in listOf(true, false)) {
            val kind = if (encoded) "video" else "RAW video"
            video(encoded)
            take("$kind left with home", 3000, stop = { home() }, back = { show(); SystemClock.sleep(1500) })
            video(encoded)
            if (mayLock) take("$kind with the screen off", 3000, stop = { sleepPhone() }, back = { wakePhone(); SystemClock.sleep(1500) })
            video(encoded)
            take("$kind closed", 3000, stop = { ui { activity.finish() } }, back = { SystemClock.sleep(1500); open(); until(20_000, ::live) })
            video(encoded)
            repeat(3) { take("$kind short take $it", 700, 100) }
            // Two taps at once: whatever comes of it, the next take must work.
            shutter(); SystemClock.sleep(60); shutter(); SystemClock.sleep(4000)
            if (activity.videoRecording) shutter()
            step("$kind after a double tap", 25_000) { !activity.videoRecording && activity.encodedVideoRecorder == null && activity.videoRecorder == null }
            take("$kind after that", 2500)
            step("photo mode after $kind", 20_000, { ui { activity.exitVideoMode() }; SystemClock.sleep(700) })
        }
        rude("photo after video", 25_000) {}
    }

    /** Every codec, with stabilization live, off and after the take. -e only HEVC */
    @Test fun everyVideoFormat() = suite {
        val only = InstrumentationRegistry.getArguments().getString("only")
        for (codec in listOf(VideoCodec.HEVC, VideoCodec.H264, VideoCodec.APV, VideoCodec.CINEFORM).filter { only == null || it.name == only })
            for ((res, stab) in listOf("FHD1080" to StabOutputMode.LIVE, "UHD4K" to StabOutputMode.LIVE, "UHD4K" to StabOutputMode.OG_ONLY) +
                (if (codec == VideoCodec.HEVC) listOf("FHD1080" to StabOutputMode.BOTH) else emptyList())) {
                prefs.edit().putString(MainActivity.KEY_VIDEO_CODEC, codec.name).putString(MainActivity.KEY_ENCODED_VIDEO_RES, res)
                    .putString(MainActivity.KEY_VIDEO_STAB_OUTPUT, stab.name).commit()
                video(true)
                take("$codec $res ${stab.name}", 4000)
                ui { activity.exitVideoMode() }
                SystemClock.sleep(1000)
            }
        step("viewfinder after the formats", 20_000)
    }

    @Test fun everyRawVideoFormat() = suite {
        for ((name, codec) in listOf("Auto" to CrawWriter.CODEC_AUTO, "Live" to CrawWriter.CODEC_LIVE, "Dense" to CrawWriter.CODEC_DENSE,
            "Live VL" to CrawWriter.CODEC_LIVE_VL, "Lite" to CrawWriter.CODEC_RAW_LITE)) {
            prefs.edit().putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, codec).commit()
            video(false)
            take("CRAW $name", 3000)
            ui { activity.exitVideoMode() }
            SystemClock.sleep(800)
        }
        step("viewfinder after RAW video", 20_000)
    }

    // ------------------------------------------------------------------ settings and modes

    private fun views(root: View, into: ArrayList<CompoundButton>) {
        if (root is CompoundButton && root.isShown && root.isEnabled) into += root
        if (root is ViewGroup) for (i in 0 until root.childCount) views(root.getChildAt(i), into)
    }

    @Test fun settingsEverywhere() = suite {
        val pages = (0..10).filter { it != SETTINGS_LENSES_TAB }
        for (page in pages) {
            step("settings page $page", 8_000, { ui { activity.showSettings(page) }; SystemClock.sleep(500) }) { activity.settingsDialog?.isShowing == true }
            ui { activity.settingsDialog?.dismiss() }
            SystemClock.sleep(150)
        }
        step("viewfinder after settings", 20_000)
        // Every visible switch there and back. Not on the diagnostics and About pages: they act outside the app.
        for (page in listOf(1, 2, 3, 4, 5, 6)) {
            var n = 0
            step("switches of page $page", 90_000, {
                ui { activity.showSettings(page) }
                SystemClock.sleep(400)
                while (n < 40) {
                    var done = true
                    for (press in 0..1) ui {
                        val all = ArrayList<CompoundButton>()
                        activity.settingsDialog?.window?.decorView?.let { views(it, all) }
                        all.getOrNull(n)?.let { it.performClick(); done = false }
                    }
                    if (done) break
                    n++
                    SystemClock.sleep(40)
                }
            }) { activity.settingsDialog != null }
            Log.i(TAG, "NOTE page $page: $n switches")
            ui { activity.settingsDialog?.dismiss() }
            SystemClock.sleep(500)
            backToApp()
            step("viewfinder after page $page", 25_000)
        }
        for (side in listOf(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE, ActivityInfo.SCREEN_ORIENTATION_REVERSE_LANDSCAPE, ActivityInfo.SCREEN_ORIENTATION_PORTRAIT)) {
            ui { activity.showSettings(2); activity.requestedOrientation = side }
            SystemClock.sleep(700)
            ui { activity.settingsDialog?.dismiss() }
        }
        step("viewfinder after turning", 20_000)
        repeat(8) { ui { activity.showSettings(pages[it]) }; SystemClock.sleep(60L * it); ui { activity.settingsDialog?.dismiss() } }
        step("settings opened and closed fast", 20_000)
        video(true)
        if (roll("video for settings")) {
            ui { activity.showSettings(2) }
            SystemClock.sleep(1500)
            ui { activity.settingsDialog?.dismiss() }
            SystemClock.sleep(1000)
            step("recording survived settings", 5_000) { activity.videoRecording }
            step("that take saves", 30_000, { shutter() }) { !activity.videoRecording && activity.encodedVideoRecorder == null }
        }
        step("viewfinder at the end", 20_000, { ui { activity.exitVideoMode() }; SystemClock.sleep(700) })
        rude("photo after settings", 25_000) {}
    }

    @Test fun modesAndLenses() = suite {
        ui { activity.selectPhotoFormat(CaptureFormat.JPEG_DNG, DevelopedFormat.JPEG) }
        val lenses = controller.switcherCameraIds()
        val main = get(controller, "selectedCameraId") as String
        Log.i(TAG, "NOTE lenses $lenses")
        for (id in lenses.filter { it != main } + main) {
            step("lens $id", 25_000, { controller.selectLens(id); SystemClock.sleep(300) }) { (get(controller, "selectedCameraId") == id || id !in controller.switcherCameraIds()) && live() }
            rude("photo on lens $id", 40_000) {}
        }
        for (mode in listOf(CaptureExposureMode.PROGRAM, CaptureExposureMode.SHUTTER_PRIORITY, CaptureExposureMode.ZSL, CaptureExposureMode.MANUAL, CaptureExposureMode.NIGHT, CaptureExposureMode.AUTO)) {
            step("mode $mode", 15_000, { ui { activity.applyCaptureExposureMode(mode) }; SystemClock.sleep(1000) })
            rude("photo in $mode", 40_000) {}
        }
        rude("HDR bracket", 60_000, press = { controller.captureHdrBracket() }) {}
        for (mm in controller.outputCropChoices().take(3)) { ui { controller.setOutputCropMm(mm) }; rude("crop $mm mm", 30_000) {} }
        controller.outputCropNativeMm()?.let { ui { controller.setOutputCropMm(it) } }
        step("panorama opens", 15_000, { ui { activity.enterPanoramaMode() }; SystemClock.sleep(1200) })
        ui { activity.panoramaShutter(false) }
        SystemClock.sleep(2500)
        step("panorama cancelled", 20_000, { ui { activity.cancelPanoramaSweep() }; SystemClock.sleep(700) })
        ui { activity.panoramaShutter(false) }
        SystemClock.sleep(1500)
        step("panorama left in the middle", 25_000, { home(); SystemClock.sleep(1500); show(); SystemClock.sleep(1500) })
        step("photo mode after panorama", 25_000, { ui { activity.exitPanoramaMode() }; SystemClock.sleep(1000) })
        step("hasty modes", 25_000, {
            for (mode in CaptureExposureMode.entries + CaptureExposureMode.AUTO) { ui { activity.applyCaptureExposureMode(mode) }; SystemClock.sleep(120) }
            repeat(3) { ui { activity.enterVideoMode() }; SystemClock.sleep(250); ui { activity.exitVideoMode() }; SystemClock.sleep(150) }
        })
        rude("photo after hasty modes", 30_000) {}
    }

    private companion object { const val TAG = "ReleaseStress" }
}
