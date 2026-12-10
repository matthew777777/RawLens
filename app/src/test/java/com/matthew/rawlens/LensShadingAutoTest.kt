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
}
