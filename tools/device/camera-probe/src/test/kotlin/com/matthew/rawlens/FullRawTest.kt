// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FullRawTest {
    /** It can restart a phone: no other model may see the button. */
    @Test fun onlyTheM35IsAsked() {
        assertTrue(FullRaw.offered("SM-M356B"))
        for (model in listOf("SM-S921B", "SM-S928B", "SM-M346B", "SM-A546B", "Pixel 8", "")) assertEquals(model, false, FullRaw.offered(model))
    }

    @Test fun onlyAFullRowOfPhotosCountsAsWorking() {
        assertTrue(FullRaw.verdict(FullRaw.PHOTOS).startsWith("WORKS"))
        for (came in 0 until FullRaw.PHOTOS) assertEquals("$came", false, "WORKS" in FullRaw.verdict(came))
    }
}
