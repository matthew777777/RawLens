package com.matthew.rawlens

import android.content.Intent
import android.os.SystemClock
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Viewfinder smoothness while an LK-R merge runs (LK-R v2 plan step 6b, 2026-12-19): turns on LK-R merging at
 * [lkrZoom] (default X2), opens the camera, takes one shot and logs the viewfinder's fps every 250 ms for [seconds]
 * (tag MergeVfSmooth). Keep [seconds] longer than the merge: closing the app mid-merge while LiteRT models sit on the
 * MediaTek NPU left the NPU unable to allocate until reboot on lapis (2026-12-19). The merge's own timing is in logcat (RawLensLkr "merge ... total"), so fps samples can be lined
 * up with it. Opt-in: adb shell am instrument -w -e class com.matthew.rawlens.MergeViewfinderSmoothDeviceTest
 *   -e rawlensMergeVf true [-e lkrZoom X2] [-e seconds 30] <pkg>.test/androidx.test.runner.AndroidJUnitRunner
 */
@RunWith(AndroidJUnit4::class)
class MergeViewfinderSmoothDeviceTest {
    @Test fun viewfinderStaysSmoothDuringMerge() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensMergeVf true to drive the camera", args.getString("rawlensMergeVf") == "true")
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.CAMERA").close()
        val prefs = context.getSharedPreferences("rawlens_settings", android.content.Context.MODE_PRIVATE)
        prefs.edit()
            .putBoolean("lens_setup_complete", true)
            .putBoolean(MfsrSettings.KEY_ENABLED, true)
            .putString("mfsr_engine", MfsrEngine.LKR.name)
            .putString("lkr_zoom", args.getString("lkrZoom") ?: LkrZoom.X2.name)
            .putString("lkr_hdr", LkrHdrMode.OFF.name)
            .apply()
        val seconds = args.getString("seconds")?.toIntOrNull() ?: 90
        val activity = instrumentation.startActivitySync(
            Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        ) as MainActivity
        try {
            fun view(id: Int): View = activity.findViewById(id)
            val deadline = SystemClock.elapsedRealtime() + 30_000
            while (!view(R.id.shutter).isEnabled && SystemClock.elapsedRealtime() < deadline) SystemClock.sleep(200)
            assertTrue("Stills preview never became live", view(R.id.shutter).isEnabled)
            SystemClock.sleep(4000)
            fun sample(tag: String) {
                val vf = activity.findViewById<RawViewfinder>(R.id.rawViewfinder).snapshot()
                android.util.Log.i(TAG, "$tag fps=${vf.fps} gpu=${vf.gpu} busySkips=${vf.busySkips} vf=${vf.vfWidth}x${vf.vfHeight}")
            }
            repeat(8) { sample("idle"); SystemClock.sleep(250) }
            instrumentation.runOnMainSync { view(R.id.shutter).performClick() }
            android.util.Log.i(TAG, "shutter")
            val end = SystemClock.elapsedRealtime() + seconds * 1000L
            var i = 0
            while (SystemClock.elapsedRealtime() < end) { sample("t=${i * 250}ms"); i++; SystemClock.sleep(250) }
        } finally {
            activity.finish()
        }
    }

    private companion object { const val TAG = "MergeVfSmooth" }
}
