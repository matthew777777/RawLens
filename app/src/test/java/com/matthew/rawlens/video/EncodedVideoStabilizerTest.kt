// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EncodedVideoStabilizerTest {
    @Test fun `ten-bit detection follows the luma pixel stride`() {
        assertTrue(EncodedVideoStabilizer.isTenBitOutput(2))
        assertFalse(EncodedVideoStabilizer.isTenBitOutput(1))
        assertFalse(EncodedVideoStabilizer.isTenBitOutput(0))
    }
}
