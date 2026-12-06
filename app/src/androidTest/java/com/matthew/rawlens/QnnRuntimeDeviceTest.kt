// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** QnnRuntime range download + SHA-256 check on any phone (GitHub build): two small QNN files. */
@RunWith(AndroidJUnit4::class)
class QnnRuntimeDeviceTest {
    @Test
    fun downloadSmallFiles() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val out = File(ctx.cacheDir, "qnn-test").apply { deleteRecursively() }
        val q = Class.forName("com.matthew.rawlens.QnnRuntime")
        q.getMethod("downloadForTest", File::class.java, List::class.java).invoke(null, out, listOf("libQnnHtpV75Stub.so", "libQnnSystem.so"))
        assertTrue(File(out, "libQnnHtpV75Stub.so").length() > 100_000)
        assertTrue(File(out, "libQnnSystem.so").length() > 1_000_000)
        out.deleteRecursively()
    }
}
