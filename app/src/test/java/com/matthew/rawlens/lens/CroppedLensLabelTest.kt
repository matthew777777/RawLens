// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class CroppedLensLabelTest {
    @Test fun mmLabelsShowTheCrop() {
        assertEquals("24mm", croppedLensLabel("24mm", 0, 24))
        assertEquals("35mm", croppedLensLabel("24mm", 35, 24))
    }

    @Test fun zoomLabelsScaleByTheCrop() {
        assertEquals("1.5x", croppedLensLabel("1x", 36, 24))
        assertEquals("2x", croppedLensLabel("1x", 48, 24))
        assertEquals("2.1×", croppedLensLabel("1×", 50, 24))
    }

    @Test fun unknownLabelsFallBackToMm() = assertEquals("28mm", croppedLensLabel("Main", 28, 24))
}
