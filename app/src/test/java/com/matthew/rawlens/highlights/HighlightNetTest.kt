// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.FloatBuffer
import org.junit.Assert.assertEquals
import org.junit.Test

class HighlightNetTest {
    @Test fun maskWithoutRowPaddingKeepsEverySite() {
        val lit = setOf(0, 33, 34, 69, 101, 135)
        val packed = HighlightNet.packed(CfaHighlightClipping.from(34, 4) { it in lit })
        for (i in 0 until 136) assertEquals("site $i", i in lit, (packed[i shr 6] ushr (i and 63)) and 1L == 1L)
    }

    @Test fun whiteIgnoresLoneSamplesAndFollowsRealHighlights() {
        val n = 300_000                                     // 0.01 % = 30 samples
        val calm = FloatArray(n) { 0.5f }.also { for (i in 0 until 20) it[i * 7] = 9f }
        assertEquals(1f, HighlightNet.whiteOf(FloatBuffer.wrap(calm), n), 0f)
        val bright = FloatArray(n) { if (it % 100 == 0) 2f else 0.5f }.also { for (i in 1..20) it[i] = 9f }
        assertEquals(2f, HighlightNet.whiteOf(FloatBuffer.wrap(bright), n), 0.01f)
    }
}
