// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class FocusReadoutTest {
    private fun range(automatic: Boolean) = ManualControlRange(0L, 10_000L, 2_000L, automatic)
    private fun read(range: ManualControlRange?, fixed: Boolean?, live: Boolean) =
        focusReadout(range, fixed, live) { "0.50 m" }

    @Test fun autoFocusShowsTheLiveDistance() = assertEquals("AF" to "0.50m", read(range(true), false, true))
    @Test fun autoFocusWithoutDistanceIsNeverBlank() = assertEquals("AF" to "Auto", read(range(true), false, false))
    @Test fun manualFocusIsLabelled() = assertEquals("MF" to "0.50m", read(range(false), false, false))
    @Test fun fixedLensSaysSo() = assertEquals("AF" to "Fixed", read(null, true, true))
    @Test fun closedCameraKeepsTheDash() = assertEquals("AF" to "--", read(null, null, false))
}
