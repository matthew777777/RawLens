// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.Activity
import android.content.ClipData
import android.content.Intent
import android.net.Uri
import android.os.SystemClock
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** The develop queue after "Import": its message bar once crashed the app. -e queueDng <path of a DNG> also exports that photo. */
@RunWith(AndroidJUnit4::class)
class DevelopQueueDeviceTest {
    private val ins = InstrumentationRegistry.getInstrumentation()
    private val context = ins.targetContext

    private fun open() = ins.startActivitySync(Intent(context, DevelopQueueActivity::class.java)
        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) as DevelopQueueActivity
    private fun texts(v: View): List<String> = when (v) {
        is TextView -> listOf(v.text.toString())
        is ViewGroup -> (0 until v.childCount).flatMap { texts(v.getChildAt(it)) }
        else -> emptyList()
    }

    @Test fun importShowsItsMessage() {
        val activity = open()
        val result = Activity::class.java.getDeclaredMethod("onActivityResult", Int::class.java, Int::class.java, Intent::class.java)
            .apply { isAccessible = true }
        val data = Intent().apply { clipData = ClipData.newRawUri("", Uri.parse("content://none/a.txt")) }
        ins.runOnMainSync { result.invoke(activity, 101, Activity.RESULT_OK, data) }
        SystemClock.sleep(600)
        var shown = emptyList<String>()
        ins.runOnMainSync { shown = texts(activity.window.decorView) }
        ins.runOnMainSync { activity.finish() }
        assertTrue("message on screen: $shown", shown.any { "could not be imported" in it })
    }

    @Test fun anImportedPhotoIsExported() {
        val path = InstrumentationRegistry.getArguments().getString("queueDng")
        assumeTrue("Pass -e queueDng <file>", path != null)
        // Read as the shell: the app may not open files it does not own.
        val copy = File(context.cacheDir, "queue-test.dng")
        android.os.ParcelFileDescriptor.AutoCloseInputStream(ins.uiAutomation.executeShellCommand("cat $path")).use { from ->
            copy.outputStream().use { from.copyTo(it) } }
        val uri = Uri.fromFile(copy).toString()
        assertTrue(DevelopQueue.add(context, listOf(uri to copy.name)) == 1)
        val activity = open()
        ins.runOnMainSync { DevelopQueueService.start(activity) }
        val end = SystemClock.elapsedRealtime() + 60_000
        fun state() = DevelopQueue.snapshot(context).first { it.uri == uri }.state
        while (state() !in setOf("Exported", "Failed") && SystemClock.elapsedRealtime() < end) SystemClock.sleep(200)
        val last = state()
        ins.runOnMainSync { activity.finish() }
        copy.delete()
        assertTrue("state $last", last == "Exported")
    }
}
