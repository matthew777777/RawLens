// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.os.BatteryManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.PixelCopy
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The one-pass RAW viewfinder on the live camera: does it take over, does it look like two passes, and what does each
 * cost? Alternates the two routes and logs fps and battery current (tag OnePassVf; current only means something off the
 * charger). Opt-in: am instrument -w -e class com.matthew.rawlens.OnePassViewfinderDeviceTest
 *   -e rawlensOnePass true [-e seconds 20] [-e rounds 3] [-e dark true] <pkg>.test/androidx.test.runner.AndroidJUnitRunner
 */
@RunWith(AndroidJUnit4::class)
class OnePassViewfinderDeviceTest {
    private val type = RawViewfinder::class.java
    private fun field(vf: RawViewfinder, name: String) = type.getDeclaredField(name).apply { isAccessible = true }.get(vf)

    @Test fun takesOverAndCostsLess() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensOnePass true to drive the camera", args.getString("rawlensOnePass") == "true")
        val seconds = args.getString("seconds")?.toIntOrNull() ?: 20
        val rounds = args.getString("rounds")?.toIntOrNull() ?: 3
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        for (p in listOf("CAMERA", "RECORD_AUDIO")) {
            instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.$p").close()
        }
        SystemClock.sleep(1000)
        val prefs = context.getSharedPreferences("rawlens_settings", Context.MODE_PRIVATE)
        val before = listOf(MainActivity.KEY_VF_PREVIEW_MODE, MainActivity.KEY_VF_ENGINE_MODE).associateWith { prefs.getString(it, null) }
        prefs.edit().putBoolean("lens_setup_complete", true)
            .putString(MainActivity.KEY_VF_PREVIEW_MODE, VfPreviewMode.JPEG.name)
            .putString(MainActivity.KEY_VF_ENGINE_MODE, VfEngineMode.GPU.name).commit()
        OnePassCheck.judgeAnything = args.getString("dark") == "true"
        val out = context.getExternalFilesDir("onepass")!!.apply { mkdirs() }
        val copier = HandlerThread("copy").apply { start() }
        // Through the shell: HyperOS blocks an activity that the test process starts from the background.
        val monitor = instrumentation.addMonitor(MainActivity::class.java.name, null, false)
        instrumentation.uiAutomation.executeShellCommand("am start -n ${context.packageName}/${MainActivity::class.java.name}").close()
        val activity = instrumentation.waitForMonitorWithTimeout(monitor, 30_000) as? MainActivity
            ?: throw AssertionError("the app did not open")
        instrumentation.waitForIdleSync()
        try {
            val vf = activity.findViewById<RawViewfinder>(R.id.rawViewfinder)
            fun <T> onWorker(work: () -> T): T {
                var result: Result<T>? = null
                val done = CountDownLatch(1)
                (field(vf, "worker") as Handler).post { result = runCatching(work); done.countDown() }
                assertTrue("viewfinder worker is stuck", done.await(10, TimeUnit.SECONDS))
                return result!!.getOrThrow()
            }
            @Suppress("UNCHECKED_CAST") fun verdicts() = field(vf, "onePassVerdicts") as HashMap<String, Boolean>
            fun state() = onWorker { "verdicts=${verdicts()} buffer=${field(vf, "bufferReads")} " +
                "surface=${field(vf, "viewportWidth")}x${field(vf, "viewportHeight")} frame=${field(vf, "statVfWidth")}x${field(vf, "statVfHeight")} " +
                "view=${vf.width}x${vf.height} fps=${field(vf, "statFps")} ltmFailed=${field(vf, "ltmFailed")} " +
                (field(vf, "glesPlane") as GlesRawPlane).let { "glesPlane=${if (it.refused) "refused" else "${it.draws} draws"}" } }
            fun picture(name: String): IntArray? {
                val size = vf.holder.surfaceFrame
                val bitmap = Bitmap.createBitmap(size.width(), size.height(), Bitmap.Config.ARGB_8888)
                val done = CountDownLatch(1)
                var ok = false
                PixelCopy.request(vf, bitmap, { ok = it == PixelCopy.SUCCESS; done.countDown() }, Handler(copier.looper))
                if (!done.await(5, TimeUnit.SECONDS) || !ok) return null
                File(out, "$name.png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
                return IntArray(bitmap.width * bitmap.height).also { bitmap.getPixels(it, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height) }
            }
            fun off(a: IntArray?, b: IntArray?): Float = if (a == null || b == null || a.size != b.size) Float.NaN else
                a.indices.sumOf { i -> (abs((a[i] shr 16 and 255) - (b[i] shr 16 and 255)) + abs((a[i] shr 8 and 255) - (b[i] shr 8 and 255)) +
                    abs((a[i] and 255) - (b[i] and 255))).toLong() }.toFloat() / (a.size * 3)

            val ready = SystemClock.elapsedRealtime() + 40_000
            // Settled: one pass runs, or the last route it could try (not the storage buffer) is refused too.
            fun settled() = onWorker { verdicts().let { v -> v.containsValue(true) || v.keys.any { !it.startsWith("buffer/") || "/${android.graphics.ImageFormat.RAW10}/" in it } } } &&
                (field(vf, "statFps") as Float) > 0f
            while (!settled() && SystemClock.elapsedRealtime() < ready) SystemClock.sleep(500)
            SystemClock.sleep(3000)
            Log.i(TAG, "start: ${android.os.Build.MODEL} ${state()}")
            instrumentation.uiAutomation.takeScreenshot()?.let { shot ->
                File(out, "screen.png").outputStream().use { shot.compress(Bitmap.CompressFormat.PNG, 100, it) }
            }
            assertTrue("no viewfinder frames: ${state()}", (field(vf, "statFps") as Float) > 0f)
            if (onWorker { field(vf, "onePassBlocked") == true }) {
                // PowerVR: the driver would crash. Two passes must keep the picture coming.
                assertTrue("two passes stopped: ${state()}", onWorker { field(vf, "statGlActive") == true && verdicts().isEmpty() })
                Log.i(TAG, "one pass is off on this GPU; two passes run: ${state()}")
                return
            }
            if (onWorker { field(vf, "bufferReads") == false && verdicts().keys.any { "/${android.graphics.ImageFormat.RAW10}/" in it } && verdicts().none { it.value } }) {
                // RAW10 that GLES cannot map (gralloc before 4.1): two passes, but still on the GPU.
                SystemClock.sleep(5000)
                assertTrue("RAW10 left the GPU: ${state()}", onWorker { field(vf, "statGlActive") == true && field(vf, "vulkanZeroCopyDisabled") == false })
                Log.i(TAG, "RAW10 with two passes, copies=${onWorker { field(vf, "raw10Copies") }}: ${state()}")
                return
            }
            assertTrue("one pass did not take over: ${state()}", onWorker { verdicts().containsValue(true) })

            val viaBuffer = onWorker { field(vf, "bufferReads") as Boolean }
            Log.i(TAG, "one pass reads the RAW as a ${if (viaBuffer) "storage buffer" else "texture"}")
            // Stop at the first failed draw: a viewfinder that keeps failing stalls the whole phone.
            fun healthy() = assertTrue("viewfinder failed: ${state()}", onWorker {
                field(vf, "bufferReads") == viaBuffer && field(vf, "gpuDisabledForSession") == false && field(vf, "statGlActive") == true })
            healthy()
            fun route(one: Boolean) = onWorker { verdicts().let { v -> v.keys.toList().forEach { v[it] = one } } }
            val battery = context.getSystemService(BatteryManager::class.java)
            val totals = Array(2) { ArrayList<Double>() }
            for (round in 0 until rounds) for (one in if (round % 2 == 0) listOf(true, false) else listOf(false, true)) {
                route(one)
                SystemClock.sleep(3000)
                var sum = 0.0; var fps = 0.0; var n = 0
                val end = SystemClock.elapsedRealtime() + seconds * 1000L
                while (SystemClock.elapsedRealtime() < end) {
                    sum += battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                    fps += field(vf, "statFps") as Float
                    if (n++ % 4 == 0) healthy()
                    SystemClock.sleep(250)
                }
                totals[if (one) 0 else 1] += sum / n
                Log.i(TAG, "round $round ${if (one) "ONE" else "TWO"}: current=%.0f fps=%.1f charging=${battery.isCharging}".format(java.util.Locale.US, sum / n, fps / n))
            }
            val pictures = listOf(true, true, false).mapIndexed { i, one -> route(one); SystemClock.sleep(700); picture(if (one) "one$i" else "two") }
            Log.i(TAG, "picture: one-one differs ${off(pictures[0], pictures[1])}, one-two differs ${off(pictures[1], pictures[2])} of 255")
            Log.i(TAG, "mean current ONE=${totals[0].average()} TWO=${totals[1].average()}; end ${state()}")
        } finally {
            OnePassCheck.judgeAnything = false
            instrumentation.runOnMainSync { activity.finish() }
            copier.quitSafely()
            prefs.edit().apply { before.forEach { (k, v) -> if (v == null) remove(k) else putString(k, v) } }.commit()
        }
    }

    private companion object { const val TAG = "OnePassVf" }
}
