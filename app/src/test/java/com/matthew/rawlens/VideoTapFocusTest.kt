// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CameraMetadata.CONTROL_AF_MODE_AUTO
import android.hardware.camera2.CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO
import android.hardware.camera2.CameraMetadata.CONTROL_AF_MODE_OFF
import android.hardware.camera2.CameraMetadata.CONTROL_AF_TRIGGER_CANCEL
import android.hardware.camera2.CameraMetadata.CONTROL_AF_TRIGGER_START
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoTapFocusTest {
    @Test fun autoOnlyLensGetsOneStartWhenTheTakeBegins() {
        assertEquals(listOf(CONTROL_AF_TRIGGER_START), VideoTapFocus.triggers(CONTROL_AF_MODE_AUTO, null, false))
        // Repeating refreshes (slider moves) must not restart the sweep.
        assertEquals(emptyList<Int>(), VideoTapFocus.triggers(CONTROL_AF_MODE_AUTO, CONTROL_AF_MODE_AUTO, false))
        // Back from manual focus: scan once more.
        assertEquals(listOf(CONTROL_AF_TRIGGER_START), VideoTapFocus.triggers(CONTROL_AF_MODE_AUTO, CONTROL_AF_MODE_OFF, false))
    }

    @Test fun continuousLensNeedsNoTriggerUntilATap() {
        assertEquals(emptyList<Int>(), VideoTapFocus.triggers(CONTROL_AF_MODE_CONTINUOUS_VIDEO, null, false))
        assertEquals(listOf(CONTROL_AF_TRIGGER_CANCEL), VideoTapFocus.triggers(CONTROL_AF_MODE_CONTINUOUS_VIDEO, CONTROL_AF_MODE_CONTINUOUS_VIDEO, true))
    }

    @Test fun tapOnAutoLensRescans() {
        assertEquals(listOf(CONTROL_AF_TRIGGER_CANCEL, CONTROL_AF_TRIGGER_START),
            VideoTapFocus.triggers(CONTROL_AF_MODE_AUTO, CONTROL_AF_MODE_AUTO, true))
    }

    @Test fun manualFocusIgnoresTaps() {
        assertEquals(emptyList<Int>(), VideoTapFocus.triggers(CONTROL_AF_MODE_OFF, CONTROL_AF_MODE_OFF, true))
    }

    @Test fun regionUsesZeroBasedArrayCoordinates() {
        val active = SensorActiveArray(8, 8, 4008, 3008)
        val pre = SensorActiveArray(0, 0, 4016, 3016)
        // Distortion correction on: active-array space, origin at its top-left.
        val on = VideoTapFocus.regionBox(.5f, .5f, active, pre, distortionOff = false, supportsDistortion = true)
        assertEquals(2000, (on.left + on.right) / 2)
        assertEquals(1500, (on.top + on.bottom) / 2)
        // Correction off: pre-correction space.
        val off = VideoTapFocus.regionBox(.5f, .5f, active, pre, distortionOff = true, supportsDistortion = true)
        assertEquals(2008, (off.left + off.right) / 2)
        // A corner tap stays inside the array at full size.
        val corner = VideoTapFocus.regionBox(0f, 0f, active, pre, distortionOff = false, supportsDistortion = true)
        assertTrue(corner.left >= 0 && corner.top >= 0)
        assertEquals(on.right - on.left, corner.right - corner.left)
    }
}
