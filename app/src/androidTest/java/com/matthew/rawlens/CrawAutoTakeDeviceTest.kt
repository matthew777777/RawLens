// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Headless CRAW Auto take: the real recorder and back camera, no activity or
 * viewfinder. The take is written to the cache and deleted.
 * `-e crawAutoTake true -e seconds 60`; `-e codec 3|5` and `-e workers N` compare without checking drops.
 */
class CrawAutoTakeDeviceTest {
    /** Control: how many frames the camera leaves out when nothing is encoded. `-e crawCameraOnly true`. */
    @Test fun cameraOnlyGaps() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("crawCameraOnly") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        val manager = context.getSystemService(CameraManager::class.java)
        val size = manager.getCameraCharacteristics("0").get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            .getOutputSizes(ImageFormat.RAW_SENSOR).maxBy { it.width.toLong() * it.height }
        val thread = android.os.HandlerThread("CameraOnly", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
        val handler = android.os.Handler(thread.looper)
        val times = java.util.Collections.synchronizedList(ArrayList<Long>())
        val reader = android.media.ImageReader.newInstance(size.width, size.height, ImageFormat.RAW_SENSOR, 15)
        reader.setOnImageAvailableListener({ r -> while (true) (r.acquireNextImage() ?: break).use { times += it.timestamp } }, handler)
        val opened = java.util.concurrent.CompletableFuture<android.hardware.camera2.CameraDevice>()
        manager.openCamera("0", object : android.hardware.camera2.CameraDevice.StateCallback() {
            override fun onOpened(d: android.hardware.camera2.CameraDevice) { opened.complete(d) }
            override fun onDisconnected(d: android.hardware.camera2.CameraDevice) { opened.completeExceptionally(IllegalStateException("disconnected")) }
            override fun onError(d: android.hardware.camera2.CameraDevice, e: Int) { opened.completeExceptionally(IllegalStateException("error $e")) }
        }, handler)
        val device = opened.get(10, java.util.concurrent.TimeUnit.SECONDS)
        try {
            @Suppress("DEPRECATION")
            device.createCaptureSession(listOf(reader.surface), object : android.hardware.camera2.CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: android.hardware.camera2.CameraCaptureSession) {
                    s.setRepeatingRequest(device.createCaptureRequest(android.hardware.camera2.CameraDevice.TEMPLATE_RECORD).apply {
                        addTarget(reader.surface)
                        set(android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, android.util.Range(30, 30))
                    }.build(), null, handler)
                }
                override fun onConfigureFailed(s: android.hardware.camera2.CameraCaptureSession) = Unit
            }, handler)
            Thread.sleep(args.getString("seconds", "30").toLong() * 1000)
        } finally {
            device.close(); reader.close(); thread.quitSafely()
        }
        val t = times.toList()
        val gaps = t.zipWithNext { a, b -> RawVideoPerformance.missingFrames(b - a, 30, 0) }.sum()
        Log.i("CrawAutoTake", "camera only: frames=${t.size} cameraGaps=$gaps fps=${(t.size - 1) * 1e9 / (t.last() - t.first())}")
    }

    @Test fun autoRecordsDenseAt30FpsWithoutDrops() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("crawAutoTake") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        val seconds = args.getString("seconds", "60").toLong().coerceIn(5, 300)
        val manager = context.getSystemService(CameraManager::class.java)
        val size = manager.getCameraCharacteristics("0").get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            .getOutputSizes(ImageFormat.RAW_SENSOR).maxBy { it.width.toLong() * it.height }
        CrawAuto.measure(context, 0L) { false }
        val deadline = System.currentTimeMillis() + 10_000
        while (CrawAuto.describe() == null && System.currentTimeMillis() < deadline) Thread.sleep(50)
        assertEquals("60 fps", CrawWriter.CODEC_LIVE, CrawAuto.choose(size.width, size.height, 60))
        // Deleting a take makes the storage clean up during the next one: keep=true leaves it (clear the test app afterwards).
        val keep = args.getString("keep") == "true"
        val file = File(context.cacheDir, if (keep) "take-${System.currentTimeMillis()}.craw" else "craw-auto-take.craw")
        val recorder = RawVideoRecorder(manager, "0", size, context)
        recorder.audioEnabled = false
        val codec = args.getString("codec")?.toInt() ?: CrawWriter.CODEC_AUTO
        recorder.compressionCodec = codec
        args.getString("workers")?.let { recorder.encodeWorkers = it.toInt() }
        // Without an activity Android may keep the process off the fast cores; the log shows it.
        val cpus = File("/proc/self/status").readLines().first { it.startsWith("Cpus_allowed_list") }.substringAfter(':').trim() +
            " cpuset " + File("/proc/self/cpuset").readText().trim()
        var stopped = false
        try {
            recorder.start(file, "{\"fps\":30}")
            Thread.sleep(seconds * 1000)
            val live = recorder.snapshot()
            val stats = recorder.stop()
            stopped = true
            val reader = CrawReader.open(file.path)
            try {
                val times = CrawReader.frameTimestamps(reader)!!
                val codecs = times.map { Regex("\"codec\":\"([^\"]*)").find(CrawReader.frameMetadata(reader, it)!!)!!.groupValues[1] }
                    .groupingBy { it }.eachCount()
                val first = CrawReader.frameMetadata(reader, times[times.size / 2])!!
                val exposure = Regex("\"(iso|exposureTime[A-Za-z]*|sensitivity)\":[0-9.]+").findAll(first).joinToString(" ") { it.value }
                val fps = (times.size - 1) * 1e9 / (times.last() - times.first())
                val gap = times.toList().zipWithNext { a, b -> b - a }.max() / 1e6
                Log.i("CrawAutoTake", "$size ${seconds}s: frames=${times.size} fps=$fps maxGapMs=$gap dropped=${stats.framesDropped} cameraGaps=${stats.cameraGaps} " +
                    "codecs=$codecs $exposure workers=${recorder.encodeWorkers} cpus=$cpus encodeMs=${live.encodeMsAvg} bytes=${file.length()} measured=${CrawAuto.describe()}")
                if (codec != CrawWriter.CODEC_AUTO || args.getString("workers") != null) return
                assertEquals("dropped frames", 0, stats.framesDropped)
                assertEquals("frames the camera left out", 0, stats.cameraGaps)
                assertTrue("Dense frames: $codecs", (codecs["CRAW Dense"] ?: 0) >= times.size * 0.95)
            } finally {
                CrawReader.closeReader(reader)
            }
        } finally {
            if (!stopped) runCatching { recorder.stop() }
            if (!keep) file.delete()
        }
    }
}
