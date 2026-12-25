// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.Intent
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters

/**
 * The normal probe run without anyone at the phone, for tools/device/probe-cloud (`-e probeSeconds 240`). With the test
 * orchestrator each step has its own process: when a camera driver takes the app down in the first, the second saves
 * what was found and goes on without the step that crashed. Files: Download/RawLens/probe.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class CloudProbeDeviceTest {
    private val ins = InstrumentationRegistry.getInstrumentation()
    private val context = ins.targetContext
    private val seconds = InstrumentationRegistry.getArguments().getString("probeSeconds")?.toLongOrNull() ?: 0L
    private val notes = context.getSharedPreferences("cloud_probe", Context.MODE_PRIVATE)

    @Test fun a_run() {
        assumeTrue("needs probeSeconds", seconds > 0)
        notes.edit().putLong(END, SystemClock.elapsedRealtime() + seconds * 1000).putBoolean(DONE, false).commit()
        probe(resume = false)
    }

    @Test fun b_goOnAfterCrash() {
        val left = notes.getLong(END, 0L) - SystemClock.elapsedRealtime()
        assumeTrue("the run finished by itself", seconds > 0 && !notes.getBoolean(DONE, true))
        // Opening the app saves what the crashed run had found, even when no time is left to go on.
        open()
        SystemClock.sleep(6_000)
        if (left > 25_000) probe(resume = true)
    }

    /** Last, because it can leave the camera broken: does this phone survive lens switches with RAW alone? */
    @Test fun c_closeRawAlone() {
        assumeTrue("needs probeSeconds", seconds > 0)
        open()
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val lenses = manager.cameraIdList.filter { id ->
            manager.getCameraCharacteristics(id).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.RAW_SENSOR)?.isNotEmpty() == true
        }.take(4)
        // The hang depends on the order, so most lenses follow different ones.
        val order = lenses + lenses.reversed() + lenses
        for (id in order) {
            val ms = RawAloneClose(manager).visit(id)
            val answer = "CLOSE lens=$id ${ms?.let { "ok $it ms" } ?: "HANG"}"
            Log.i(TAG, answer)
            if (ms == null) return
        }
        Log.i(TAG, "CLOSE all ok (${order.joinToString("-")})")
    }

    private fun open() {
        ins.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        context.startActivity(Intent(context, ProbeActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        ins.waitForIdleSync()
    }

    private fun probe(resume: Boolean) {
        open()
        SystemClock.sleep(1_500)
        ins.runOnMainSync { ProbeSession.start(context, resume = resume) }
        var stopped = false
        while (running()) {
            val left = notes.getLong(END, 0L) - SystemClock.elapsedRealtime()
            if (left <= 0 && !stopped) { stopped = true; Log.i(TAG, "time is up, saving"); ProbeSession.stop() }
            assertTrue("did not stop", left > -SAVING_MS)
            SystemClock.sleep(500)
        }
        notes.edit().putBoolean(DONE, true).commit()
        val saved = AtomicBoolean()
        ins.runOnMainSync { saved.set(ProbeSession.logsZip != null) }
        Log.i(TAG, "FINISHED stopped=$stopped saved=${saved.get()}")
        assertTrue("nothing was saved", saved.get())
    }

    private fun running() = AtomicBoolean().also { r -> ins.runOnMainSync { r.set(ProbeSession.running) } }.get()

    private companion object {
        const val TAG = "CloudProbe"
        const val END = "end"
        const val DONE = "done"
        const val SAVING_MS = 40_000L
    }
}
