// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class HudOptionStripTest {
    @Test fun fewChoicesShareOneRow() {
        assertEquals(5, HudOptionStrip.perRow(5, 336f))
        assertEquals(7, HudOptionStrip.perRow(7, 0f))
        assertEquals(1, HudOptionStrip.perRow(0, 336f))
    }

    @Test fun guidesFillEvenRows() {
        assertEquals(4, HudOptionStrip.perRow(16, 336f)) // Upright: 4 x 4.
        assertEquals(6, HudOptionStrip.perRow(16, 456f)) // On its side: 6 + 6 + 4.
        assertEquals(8, HudOptionStrip.perRow(16, 600f))
    }
}
