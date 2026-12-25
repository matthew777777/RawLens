// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.concurrent.thread
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The hidden full-size sessions of one camera (`-e camera 50`), with what only the shell may read: the whole phone's log and
 * the camera service's own description while a photo hangs. Galaxies need the -PsamsungName build. Files: Download/probe-lab.
 */
@RunWith(AndroidJUnit4::class)
class HiddenSizesDeviceTest {
    @Test fun sessionsWithTheWholeLog() {
        val ins = InstrumentationRegistry.getInstrumentation(); val context = ins.targetContext
        val id = InstrumentationRegistry.getArguments().getString("camera") ?: "50"
        fun shell(command: String): ByteArray = ParcelFileDescriptor.AutoCloseInputStream(ins.uiAutomation.executeShellCommand(command)).use { it.readBytes() }
        ins.uiAutomation.grantRuntimePermission(context.packageName, android.Manifest.permission.CAMERA)
        PackageSpoof.unlock()
        shell("mkdir -p $OUT"); shell("logcat -G 16M")
        val cameras = CameraApiScan.scan(context, CameraApiScan.publicIds(context)) {}
        Log.i(TAG, "PHONE ${android.os.Build.MODEL} ${android.os.Build.FINGERPRINT} cameras ${cameras.map { it.id }}")
        val camera = cameras.firstOrNull { it.id == id }
        assertTrue("no camera $id", camera != null)
        val dir = File(context.getExternalFilesDir(null), "hidden").apply { mkdirs() }
        val running = java.util.concurrent.atomic.AtomicBoolean(true)
        val said = ArrayList<String>()
        // The service answers while a photo hangs; its text names the streams and the request that waits.
        val dumps = thread { var n = 0; while (running.get() && n < 12) { Thread.sleep(6000)
            runCatching { File(dir, "camera-service-${n++}.txt").writeBytes("after: ${synchronized(said) { said.lastOrNull() }}\n".toByteArray() + shell("dumpsys media.camera")) } } }
        try {
            CameraTests(context, camera!!, dir, { text, _ -> synchronized(said) { said += text }; Log.i(TAG, "SAID $text") }) {}.runHiddenSizes()
        } finally {
            running.set(false); dumps.join(20_000)
            shell("logcat -d -b all -v threadtime -f $OUT/whole-log.txt")
            shell("cp -r ${dir.path} $OUT/")
            Log.i(TAG, "FILES ${String(shell("ls -la $OUT $OUT/hidden"))}")
        }
        assertTrue("nothing was tried", said.any { "session" in it })
    }

    private companion object { const val TAG = "HiddenSizes"; const val OUT = "/sdcard/Download/probe-lab" }
}
