// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.ContentUris
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.BatteryManager
import android.os.Debug
import android.provider.MediaStore
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.pow
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Real burst CRAWs through every offline merge, developed with the camera look of this phone (read only).
 * One scene must come out equally bright whatever the merge, and the press data must reach the photo.
 *
 * Opt-in: `-e offlineStress true`, takes named X_BURST.craw in the app's files/offline-stress folder.
 * Every photo it saves is deleted again; small copies stay beside the takes.
 * `-e offlineDng NAME` instead saves DNG + JPEG of the takes whose name holds NAME, all three merges, and keeps them.
 */
@RunWith(AndroidJUnit4::class)
class OfflineMergeStressDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val dir = File(context.getExternalFilesDir(null), "offline-stress")
    private val problems = ArrayList<String>()
    private val dng = InstrumentationRegistry.getArguments().getString("offlineDng")
    private val keep = dng != null
    private val images = MediaStore.Images.Media.EXTERNAL_CONTENT_URI

    private fun log(text: String) { Log.i("OfflineStress", text); File(dir, "result.txt").appendText(text + "\n") }
    private fun battery() = context.getSystemService(BatteryManager::class.java).getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)

    /** Newest own row; only rows after it are this test's photos. */
    private fun rowsAfter(id: Long): List<Long> = context.contentResolver.query(images, arrayOf(MediaStore.Images.Media._ID),
        "${MediaStore.Images.Media._ID} > ? AND ${MediaStore.Images.Media.OWNER_PACKAGE_NAME} = ?",
        arrayOf(id.toString(), context.packageName), MediaStore.Images.Media._ID)!!.use { c ->
        List(c.count) { c.moveToPosition(it); c.getLong(0) }
    }

    private class Shot(val median: Double, val pixels: IntArray)

    private fun look(id: Long, name: String): Shot? {
        val bitmap = context.contentResolver.openInputStream(ContentUris.withAppendedId(images, id))!!.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inSampleSize = 4 })
        } ?: return null
        File(dir, "$name.jpg").outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        val pixels = IntArray(bitmap.width * bitmap.height).also { bitmap.getPixels(it, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height) }
        bitmap.recycle()
        fun linear(v: Int) = (v / 255.0).let { if (it < .04045) it / 12.92 else ((it + .055) / 1.055).pow(2.4) }
        val light = DoubleArray(pixels.size / 7) { pixels[it * 7].let { p ->
            .2126 * linear(p shr 16 and 255) + .7152 * linear(p shr 8 and 255) + .0722 * linear(p and 255) } }.apply { sort() }
        return Shot(light[light.size / 2], pixels)
    }

    private fun merge(take: File, method: BurstMergeRunner.Method, tag: String, inputs: BurstMergeRunner.Inputs,
                      format: CaptureFormat = CaptureFormat.JPEG): Shot? {
        val level = battery()
        if (level in 0..5) { log("STOPPED: battery $level %"); assumeTrue("battery $level %", problems.isNotEmpty()); return null }
        val name = "${take.nameWithoutExtension}-$tag"
        val last = rowsAfter(-1).lastOrNull() ?: -1
        val start = System.nanoTime()
        var shot: Shot? = null
        try {
            val done = BurstMergeRunner(context).run(take, method, format, inputs)
            val seconds = (System.nanoTime() - start) / 1e9
            val ids = rowsAfter(last)
            shot = ids.firstNotNullOfOrNull { look(it, name) }
            val memory = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss / 1024
            log("OK $name %.1f s merge %d ms frames %d/%d %dx%d files %d median %.4f pss %d MB battery %d".format(java.util.Locale.US,
                seconds, done.mergeMs, done.keptFrames, done.pooledFrames, done.width, done.height, done.outputs.size,
                shot?.median ?: -1.0, memory, battery()))
            val wanted = if (format.includesDng && format.includesJpeg) 2 else 1
            if (done.outputs.size != wanted) problems += "$name saved ${done.outputs.size} files, not $wanted"
        } catch (failure: Throwable) {
            log("FAIL $name $failure"); problems += "$name: $failure"
        } finally {
            if (!keep) rowsAfter(last).forEach { context.contentResolver.delete(ContentUris.withAppendedId(images, it), null, null) }
        }
        return shot
    }

    private fun ev(a: Shot?, b: Shot?): Double = if (a == null || b == null) Double.NaN else ln(a.median / b.median) / ln(2.0)

    @Test fun burstsThroughEveryMerge() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("offlineStress") == "true")
        val takes = dir.listFiles { f -> BurstCrawStore.isBurstFile(f) }!!.sorted()
        assertTrue("no takes in $dir", takes.isNotEmpty())
        val prefs = context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE)
        val inputs = BurstMergeRunner.Inputs(mfsr = MfsrSettings.fromPreferences(prefs.all).copy(lkrFullRes = false),
            hdrPlus = HdrPlusSettings.fromPreferences(prefs.all),
            jpeg = MergeScreenSettings.jpeg(prefs, PhotoLutSelection(context).current()),
            denoise = MergeScreenSettings.denoise(prefs), jxl = MergeScreenSettings.jxl(prefs))
        log("START ${takes.size} takes, demosaic ${inputs.jpeg.demosaic}, auto exposure ${inputs.jpeg.adaptiveExposureAuto}, battery ${battery()}")
        val hdr = BurstMergeRunner.Method.HDRPLUS
        if (dng != null) {
            for (take in takes.filter { dng in it.name }) for (method in BurstMergeRunner.Method.entries)
                merge(take, method, "dng-$method", inputs, CaptureFormat.JPEG_DNG)
            return
        }
        for (take in takes) {
            val plus = merge(take, hdr, "hdrplus", inputs)
            val mfsr = merge(take, BurstMergeRunner.Method.MFSR, "mfsr", inputs)
            val lkr = merge(take, BurstMergeRunner.Method.LKR, "lkr", inputs)
            log("BRIGHTNESS ${take.name}: HDR+ against MFSR %+.2f EV, against LK-R %+.2f EV".format(java.util.Locale.US, ev(plus, mfsr), ev(plus, lkr)))
            for (other in listOf(mfsr, lkr)) if (abs(ev(plus, other)) > 0.5) problems += "${take.name}: HDR+ differs by ${ev(plus, other)} EV"
        }
        val take = takes.last()
        val first = merge(take, hdr, "again0", inputs)
        repeat(3) { n ->
            val next = merge(take, hdr, "again${n + 1}", inputs)
            if (first != null && next != null && !first.pixels.contentEquals(next.pixels)) problems += "HDR+ run ${n + 1} is a different picture"
        }
        fun press(mode: CaptureExposureMode, bias: Double = 0.0, lux: Float = Float.NaN) = inputs.atPress(PressDevelop(mode, biasEv = bias, nightLux = lux))
        val up = merge(take, hdr, "ev+1", press(CaptureExposureMode.AUTO, 1.0))
        val down = merge(take, hdr, "ev-1", press(CaptureExposureMode.AUTO, -1.0))
        merge(take, hdr, "manual", press(CaptureExposureMode.MANUAL))
        merge(take, hdr, "night", press(CaptureExposureMode.NIGHT, lux = 2f))
        log("EV DIAL: +1 gives %+.2f EV, -1 gives %+.2f EV".format(java.util.Locale.US, ev(up, first), ev(down, first)))
        if (!(ev(up, first) > 0.2 && ev(down, first) < -0.2)) problems += "the EV dial does not reach the photo"
        merge(take, hdr, "jxl", inputs.copy(developedFormat = DevelopedFormat.JXL))
        merge(take, hdr, "dng+jpeg", inputs, CaptureFormat.entries.first { it.includesDng && it.includesJpeg })
        log("END ${problems.size} problems\n" + problems.joinToString("\n"))
        assertTrue(problems.joinToString("\n"), problems.isEmpty())
    }
}
