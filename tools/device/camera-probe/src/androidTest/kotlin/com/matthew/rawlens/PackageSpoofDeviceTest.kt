// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** The name change needs hidden Android members: does this Android version still let us reach them? Opens no camera. */
@RunWith(AndroidJUnit4::class)
class PackageSpoofDeviceTest {
    @Test fun anotherNameIsTaken() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val real = context.getSystemService(CameraManager::class.java)
        try {
            assertNotSame(real, PackageSpoof.cameraManager(context, real, "com.sec.android.app.camera"))
            assertTrue(PackageSpoof.active("com.sec.android.app.camera"))
        } finally { PackageSpoof.restore(context) }
        assertFalse(PackageSpoof.active("com.sec.android.app.camera"))
    }
}
