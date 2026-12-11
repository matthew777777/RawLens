// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class LensShadingAutoTest {
    @Test fun framesBelongToTheLensTheyWereShotWith() {
        LensShadingAuto.record("t2", 100, "t2")
        LensShadingAuto.record("t2", 200, "virtual:2x")
        LensShadingAuto.record("t2", 300, "t2")
        assertEquals("t2", LensShadingAuto.lensOf("t2", 150))
        assertEquals("virtual:2x", LensShadingAuto.lensOf("t2", 250))
        assertEquals("t2", LensShadingAuto.lensOf("t2", 300))
        assertEquals("other", LensShadingAuto.lensOf("other", 250))
        assertEquals("t2", LensShadingAuto.lensOf("t2", null))
    }

    @Test fun mapBelowOneKeepsItsShape() {
        val gains = LensShadingStrength.scale(floatArrayOf(0.8f, 1.6f, 2.4f, 0.8f))
        org.junit.Assert.assertArrayEquals(floatArrayOf(1f, 2f, 3f, 1f), gains, 1e-5f)
        org.junit.Assert.assertArrayEquals(floatArrayOf(1f, 2f), LensShadingStrength.scale(floatArrayOf(1f, 2f)), 0f)
    }
}
