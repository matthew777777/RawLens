// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Intent
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Encoded Video takes through the real UI: start delay, UI responsiveness and
 * monitor rate while rolling, and how soon the viewfinder is back after stop.
 * Guards the 2026-12-10 report (phone frozen for 10+ s during a 4K take).
 *
 * Opt-in: `-e rawlensEncodedUi true [-e takes 2] [-e seconds 10]`.
 * `-e stab LIVE` stabilizes while recording; `-e res HD1080|QHD1440|UHD4K` picks the size.
 * `-e banners true` posts a heads-up notification every 8 s of the take (-e dnd true: with
 * Do Not Disturb while recording; grant it first with `cmd notification allow_dnd <pkg>`).
 * `adb shell setprop debug.rawlens.rec_pressure 0` is the take without monitor back-pressure.
 * `-e codec APV [-e demosaic DUALGREEN]` picks the codec, `-e codec HEVC,APV` alternates per take; `-e apvPrio high` runs the APV
 * encoder at high GPU priority for an A/B run.
 * `adb shell setprop debug.rawlens.recprio high|default|low` overrides the recorder's GPU
 * priority for an A/B run (set it to "" afterwards).
 */
@RunWith(AndroidJUnit4::class)
class EncodedVideoTakeUiTest {
    @Test fun takesKeepThePhoneResponsive() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensEncodedUi true", args.getString("rawlensEncodedUi") == "true")
        val takes = args.getString("takes")?.toInt() ?: 2
        val seconds = args.getString("seconds")?.toLong() ?: 10L
        val codecs = args.getString("codec")?.split(',')
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        context.getSharedPreferences("rawlens_settings", android.content.Context.MODE_PRIVATE).edit()
            .putBoolean("lens_setup_complete", true)
            .putBoolean(MainActivity.KEY_ENCODED_VIDEO, true)
            .putString(MainActivity.KEY_VIDEO_STAB_OUTPUT, args.getString("stab") ?: "OG_ONLY")
            .apply {
                args.getString("res")?.let { putString(MainActivity.KEY_ENCODED_VIDEO_RES, it) }
                args.getString("fps")?.let { putInt(MainActivity.KEY_ENCODED_VIDEO_FPS, it.toInt()) }
            }
            .apply {
                codecs?.let { putString(MainActivity.KEY_VIDEO_CODEC, it.first()) }
                args.getString("demosaic")?.let { putString(MainActivity.KEY_VIDEO_DEMOSAIC, it) }
            }
            .putBoolean(RecordingQuiet.KEY, args.getString("dnd") == "true")
            .putString(MainActivity.KEY_ENCODED_VIDEO_PROFILE, args.getString("profile") ?: "ACES").commit()
        ApvVideoEncoder.highPriority = args.getString("apvPrio") == "high"
        val activity = instrumentation.startActivitySync(
            Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        ) as MainActivity
        fun click(id: Int) = instrumentation.runOnMainSync { activity.findViewById<View>(id).performClick() }
        fun until(timeoutMs: Long, what: String, ready: () -> Boolean): Long {
            val from = SystemClock.elapsedRealtime()
            while (!ready()) {
                assertTrue("timed out: $what", SystemClock.elapsedRealtime() - from < timeoutMs)
                SystemClock.sleep(5)
            }
            return SystemClock.elapsedRealtime() - from
        }
        fun vfLive(): Boolean {
            val bgu = activity.findViewById<BguViewfinder>(R.id.bguViewfinder)
            return if (bgu != null && bgu.visibility == View.VISIBLE) bgu.snapshot().glActive
            else activity.findViewById<RawViewfinder>(R.id.rawViewfinder).snapshot().glActive
        }
        until(30_000, "photo viewfinder") { activity.findViewById<View>(R.id.shutter).isEnabled && vfLive() }
        SystemClock.sleep(2_000)
        if (!activity.isVideoMode) click(R.id.videoRecordButton)
        SystemClock.sleep(3_000)

        repeat(takes) { take ->
            codecs?.let {
                context.getSharedPreferences("rawlens_settings", android.content.Context.MODE_PRIVATE).edit()
                    .putString(MainActivity.KEY_VIDEO_CODEC, it[take % it.size]).commit()
            }
            val rolling = AtomicBoolean(true)
            val worstUiMs = AtomicLong(0)
            val main = Handler(Looper.getMainLooper())
            val tap = SystemClock.elapsedRealtime()
            click(R.id.shutter)
            // The first take after an install starts by itself once the GPU programs are compiled.
            until(30_000, "take $take start") { activity.encodedVideoRecorder != null }
            val recorder = checkNotNull(activity.encodedVideoRecorder)
            val returned = SystemClock.elapsedRealtime() - tap
            until(5_000, "first frame") { recorder.snapshot().framesGraded > 0 }
            val firstFrame = SystemClock.elapsedRealtime() - tap
            val ping = Thread {
                while (rolling.get()) {
                    val sent = SystemClock.elapsedRealtime()
                    val seen = java.util.concurrent.CountDownLatch(1)
                    main.post { seen.countDown() }
                    seen.await()
                    worstUiMs.accumulateAndGet(SystemClock.elapsedRealtime() - sent, ::maxOf)
                    SystemClock.sleep(20)
                }
            }.apply { start() }
            if (args.getString("banners") == "true") {
                val notifications = context.getSystemService(android.app.NotificationManager::class.java)
                notifications.createNotificationChannel(android.app.NotificationChannel(
                    "banner_test", "Banner test", android.app.NotificationManager.IMPORTANCE_HIGH))
                val until = SystemClock.elapsedRealtime() + seconds * 1000
                SystemClock.sleep(3_000)
                var id = 0
                while (SystemClock.elapsedRealtime() < until) {
                    val before = recorder.snapshot()
                    notifications.notify("banner", ++id, android.app.Notification.Builder(context, "banner_test")
                        .setSmallIcon(android.R.drawable.ic_dialog_info).setContentTitle("Banner $id")
                        .setContentText("Encoded Video take test").build())
                    SystemClock.sleep((until - SystemClock.elapsedRealtime()).coerceIn(0, 8_000))
                    val after = recorder.snapshot()
                    Log.i(TAG, "BANNER take=$take n=$id graded=${after.framesGraded - before.framesGraded} " +
                        "dropped=${after.framesDropped - before.framesDropped} preview=${after.previewFrames - before.previewFrames}")
                }
                notifications.cancelAll()
            } else SystemClock.sleep(seconds * 1000)
            val end = recorder.snapshot()
            rolling.set(false)
            ping.join()
            val stopTap = SystemClock.elapsedRealtime()
            click(R.id.shutter)
            until(15_000, "viewfinder after stop") { activity.controllerRunningForTest() && vfLive() }
            val vfBack = SystemClock.elapsedRealtime() - stopTap
            until(15_000, "file finished") { activity.encodedVideoRecorder == null }
            val saved = SystemClock.elapsedRealtime() - stopTap
            Log.i(TAG, "SPIKE take=$take returnedMs=$returned firstFrameMs=$firstFrame worstUiMs=${worstUiMs.get()} " +
                "graded=${end.framesGraded} dropped=${end.framesDropped} preview=${end.previewFrames} " +
                "vfBackMs=$vfBack savedMs=$saved")
            assertTrue("UI stalled ${worstUiMs.get()} ms while rolling", worstUiMs.get() < 1_000)
            assertTrue("monitor starved: ${end.previewFrames}/${end.framesGraded}", end.previewFrames * 3 > end.framesGraded)
            SystemClock.sleep(3_000)
        }
        instrumentation.runOnMainSync { activity.finish() }
    }

    private fun MainActivity.controllerRunningForTest(): Boolean = controller.isRunning()

    private companion object { const val TAG = "EncodedVideoTakeUi" }
}
