// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.runner.lifecycle.ActivityLifecycleMonitorRegistry
import androidx.test.runner.lifecycle.Stage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * A RAW take in the real app with the RAW viewfinder on screen: both must hold 30 fps.
 * `-e crawViewfinderTake true [-e codec 5] [-e seconds 60]`; needs an unlocked phone.
 * Restores the settings it changes and deletes its recording (`-e keep true` leaves it; codec 100 = RAW Lite).
 */
class CrawViewfinderTakeDeviceTest {
    @Test fun viewfinderAndRecordingHold30Fps() {
        val inst = InstrumentationRegistry.getInstrumentation()
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("crawViewfinderTake") == "true")
        val seconds = args.getString("seconds", "60").toInt().coerceIn(5, 600)
        val codec = args.getString("codec", "${CrawWriter.CODEC_DENSE}").toInt()
        val context = inst.targetContext
        for (p in listOf(android.Manifest.permission.CAMERA, android.Manifest.permission.RECORD_AUDIO,
            "android.permission.POST_NOTIFICATIONS")) // an open permission dialog keeps the camera closed
            runCatching { inst.uiAutomation.grantRuntimePermission(context.packageName, p) }
        val prefs = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        val keys = listOf("lens_setup_complete", "encoded_video_enabled", MainActivity.KEY_VIDEO_CRAW_CODEC)
        val saved = prefs.all.filterKeys { it in keys }
        prefs.edit().putBoolean("lens_setup_complete", true).putBoolean("encoded_video_enabled", false)
            .putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, codec).commit()
        var uri: android.net.Uri? = null
        var activity: MainActivity? = null
        fun call(name: String) = inst.runOnMainSync {
            MainActivity::class.java.getDeclaredMethod(name).apply { isAccessible = true }.invoke(activity)
        }
        fun <T> field(name: String): T? {
            @Suppress("UNCHECKED_CAST")
            return MainActivity::class.java.getDeclaredField(name).apply { isAccessible = true }.get(activity) as T?
        }
        fun viewfinder(): RawVfStats = listOfNotNull(
            activity!!.findViewById<RawViewfinder>(R.id.rawViewfinder)?.snapshot(),
            activity!!.findViewById<BguViewfinder>(R.id.bguViewfinder)?.snapshot()
        ).let { all -> all.firstOrNull { it.glActive } ?: all.first() }
        fun rates(count: Int) = List(count) { SystemClock.sleep(1_000); viewfinder().fps }
        try {
            inst.runOnMainSync {
                context.startActivity(Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            val deadline = SystemClock.elapsedRealtime() + 15_000
            while (activity == null && SystemClock.elapsedRealtime() < deadline) {
                inst.runOnMainSync {
                    activity = ActivityLifecycleMonitorRegistry.getInstance()
                        .getActivitiesInStage(Stage.RESUMED).filterIsInstance<MainActivity>().firstOrNull()
                }
                SystemClock.sleep(50)
            }
            assertNotNull("MainActivity did not resume", activity)
            SystemClock.sleep(4_000)
            inst.runOnMainSync { activity!!.enterVideoMode() }
            SystemClock.sleep(6_000) // also lets the CRAW Auto measurement finish
            val idle = rates(8)
            call("startVideoRecording")
            val recorder = requireNotNull(activity!!.videoRecorder) { "recording did not start" }
            uri = field<DirectRecordingOutput>("recordingDestination")!!.uri
            SystemClock.sleep(3_000)
            val rolling = rates(seconds)
            val stats = recorder.snapshot()
            val vf = viewfinder()
            call("toggleVideoRecording")
            val end = SystemClock.elapsedRealtime() + 30_000
            while (activity!!.videoRecorder != null && SystemClock.elapsedRealtime() < end) SystemClock.sleep(100)
            Log.i("CrawViewfinderTake", "codec=$codec ${seconds}s: vfIdle avg=%.1f min=%.1f vfRecording avg=%.1f min=%.1f gpu=${vf.gpu} ${vf.vfWidth}x${vf.vfHeight} | ".format(
                idle.average(), idle.min(), rolling.average(), rolling.min()) +
                "acquired=${stats.framesAcquired} encoded=${stats.framesEncoded} dropped=${stats.framesDropped} cameraGaps=${stats.cameraGaps} " +
                "encodeMs=${stats.encodeMsAvg}/${stats.encodeMsMax} writeMs=${stats.writeMsAvg}/${stats.writeMsMax} bytes=${stats.fileBytes}")
            assertEquals("dropped frames", 0, stats.framesDropped)
            // The camera skips a few frames a minute even when nothing is recorded.
            assertTrue("camera left out ${stats.cameraGaps} frames", stats.cameraGaps <= stats.framesAcquired / 200)
            assertTrue("idle viewfinder ${idle.average()} fps", idle.average() >= 29.0)
            assertTrue("viewfinder ${rolling.average()} fps", rolling.average() >= 29.0)
        } finally {
            inst.runOnMainSync { activity?.finish() }
            prefs.edit().apply {
                keys.forEach(::remove)
                saved.forEach { (k, v) -> if (v is Boolean) putBoolean(k, v) else if (v is Int) putInt(k, v) }
            }.commit()
            if (args.getString("keep") == "true") Log.i("CrawViewfinderTake", "kept $uri")
            else uri?.let { DirectRecordingOutput.delete(context, it) }
        }
    }
}
