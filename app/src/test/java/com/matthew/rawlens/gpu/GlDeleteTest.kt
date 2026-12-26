// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GlDeleteTest {
    @Test fun onlyPowerVrIsHandledWithCare() {
        assertTrue(GlDelete.isCareful("PowerVR D-Series DXT-48-1536 MC1"))
        assertTrue(GlDelete.isCareful("ANGLE (Imagination Technologies, Vulkan 1.4 (PowerVR C-Series CXTP-48-1536))"))
        assertFalse(GlDelete.isCareful("Adreno (TM) 830"))
        assertFalse(GlDelete.isCareful("Mali-G615 MC2"))
        assertFalse(GlDelete.isCareful(null))
    }
}
