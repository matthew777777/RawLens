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
 * `adb shell setprop debug.rawlens.recprio high` restores the old GPU priority
 * for an A/B run.
 */
@RunWith(AndroidJUnit4::class)
class EncodedVideoTakeUiTest {
    @Test fun takesKeepThePhoneResponsive() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensEncodedUi true", args.getString("rawlensEncodedUi") == "true")
        val takes = args.getString("takes")?.toInt() ?: 2
        val seconds = args.getString("seconds")?.toLong() ?: 10L
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        context.getSharedPreferences("rawlens_settings", android.content.Context.MODE_PRIVATE).edit()
            .putBoolean("lens_setup_complete", true)
            .putBoolean(MainActivity.KEY_ENCODED_VIDEO, true)
            .putString(MainActivity.KEY_ENCODED_VIDEO_PROFILE, args.getString("profile") ?: "ACES").commit()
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
            SystemClock.sleep(seconds * 1000)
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
