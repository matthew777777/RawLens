// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.SystemClock
import android.util.Log
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Every lens of this phone's profile that records in a sensor mode of its own: viewfinder, a DNG, a RAW and an encoded take.
 * Read the "TAKE" and "RESULT" lines (tag SensorVideoTest). Opt-in: -e rawlensSensorVideo true
 */
@RunWith(AndroidJUnit4::class)
class SensorVideoDeviceTest {
    private val failed = ArrayList<String>()
    private fun get(target: Any, name: String): Any? = target.javaClass.getDeclaredField(name).apply { isAccessible = true }.get(target)
    private fun wait(limitMs: Long, check: () -> Boolean): Boolean {
        val end = SystemClock.elapsedRealtime() + limitMs
        while (SystemClock.elapsedRealtime() < end) { if (check()) return true; SystemClock.sleep(50) }
        return check()
    }
    private fun expect(what: String, ok: Boolean) { Log.i(TAG, "STEP $what ${if (ok) "ok" else "FAILED"}"); if (!ok) failed += what }

    @Test fun everyVideoModeLens() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue("Pass -e rawlensSensorVideo true", args.getString("rawlensSensorVideo") == "true")
        val ins = InstrumentationRegistry.getInstrumentation(); val context = ins.targetContext
        for (p in listOf("CAMERA", "RECORD_AUDIO")) ins.uiAutomation.grantRuntimePermission(context.packageName, "android.permission.$p")
        context.getSharedPreferences("rawlens_settings", Context.MODE_PRIVATE).edit().putBoolean("lens_setup_complete", true).commit()
        val profile = DeviceLensProfiles.resolve(DeviceLensProfiles.matching().first { p -> p.lenses.any { it.video != null } }) { DeviceLensProfiles.routeListed(context, it) }
        DeviceLensProfiles.apply(context, profile)
        val lenses = DeviceLensProfiles.plan(profile).filter { it.first.video != null }
        Log.i(TAG, "PHONE ${android.os.Build.MODEL} api=${android.os.Build.VERSION.SDK_INT} lenses=${profile.lenses.map { "${it.name}=${it.cameraId}" }}")
        val monitor = ins.addMonitor(MainActivity::class.java.name, null, false)
        ins.uiAutomation.executeShellCommand("am start -n ${context.packageName}/${MainActivity::class.java.name}").close()
        val activity = ins.waitForMonitorWithTimeout(monitor, 20_000) as MainActivity
        val c = activity.controller
        fun live() = (get(c, "rawStreamImages") as Int) >= 5 && SystemClock.elapsedRealtime() - (get(c, "lastRawImageReceivedMs") as Long) < 1000
        fun shutter() = ins.runOnMainSync { activity.findViewById<View>(R.id.shutter).performClick() }
        expect("start", wait(30_000, ::live))
        Log.i(TAG, "OPTIONS ${c.lensOptions().map { "${it.label}=${it.cameraId}/${it.readout}" }}")
        ins.runOnMainSync { c.setCaptureFormat(CaptureFormat.DNG_ONLY) }
        for ((lens, key) in lenses) {
            val name = lens.name; val mode = lens.video!!
            c.selectLens(lens.cameraId, key); SystemClock.sleep(1500)
            expect("$name viewfinder", wait(12_000) { c.activeSettingsKey() == key && live() })
            val from = get(c, "rawStreamImages") as Int; val at = SystemClock.elapsedRealtime(); SystemClock.sleep(2000)
            Log.i(TAG, "TAKE $name viewfinder images=${(get(c, "rawStreamImages") as Int) - from} in ${SystemClock.elapsedRealtime() - at}ms")
            val pending = get(c, "pendingSaveCount") as java.util.concurrent.atomic.AtomicInteger
            ins.runOnMainSync { c.capture() }; SystemClock.sleep(1500)
            expect("$name photo", wait(15_000) { pending.get() == 0 && live() })
            for (encoded in listOf(false, true)) {
                val what = "$name ${if (encoded) "encoded" else "RAW"} video"
                ins.runOnMainSync { activity.encodedVideoEnabled = encoded; activity.enterVideoMode() }
                SystemClock.sleep(2500)
                Log.i(TAG, "TAKE $what wants=${activity.sensorVideoMode()}")
                shutter()
                val started = wait(40_000) { activity.videoRecording }
                expect("$what starts", started)
                if (started) {
                    SystemClock.sleep(6500)
                    Log.i(TAG, "TAKE $what ${(if (encoded) activity.encodedVideoRecorder?.snapshot() else activity.videoRecorder?.snapshot())}")
                    expect("$what still rolling", activity.videoRecording)
                    if (activity.videoRecording) shutter()
                    expect("$what stops", wait(25_000) { !activity.videoRecording && activity.videoRecorder == null && activity.encodedVideoRecorder == null })
                }
                expect("$what in its mode", mode !in SensorVideoMode.refused)
                ins.runOnMainSync { activity.exitVideoMode() }; SystemClock.sleep(1500)
            }
        }
        Log.i(TAG, "RESULT ${if (failed.isEmpty()) "all ok" else "FAILED: $failed"}")
        ins.runOnMainSync { activity.finish() }
        assertTrue("failed: $failed", failed.isEmpty())
    }

    private companion object { const val TAG = "SensorVideoTest" }
}
