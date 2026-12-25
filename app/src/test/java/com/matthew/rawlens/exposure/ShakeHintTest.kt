// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ShakeHintTest {
    @Test fun onlySlowShakyTeleShotsAreAtRisk() {
        assertTrue(ShakeHint.risk(120f, 33_000_000, 0.08f, true))
        assertFalse("wide lens", ShakeHint.risk(24f, 33_000_000, 0.08f, true))
        assertFalse("short exposure", ShakeHint.risk(120f, 4_000_000, 0.5f, true))
        assertFalse("steady hand", ShakeHint.risk(120f, 33_000_000, 0.02f, true))
        assertFalse("the lens holds this", ShakeHint.risk(70f, 33_000_000, 0.08f, true))
        assertTrue("without a stabilizer it does not", ShakeHint.risk(70f, 33_000_000, 0.08f, false))
    }

    @Test fun threeReadingsThenAPauseAndACalmHand() {
        val hint = ShakeHint()
        var t = 0L
        fun step(risk: Boolean) = hint.show(t, risk).also { t += ShakeHint.EVERY_MS }
        assertEquals(listOf(false, false, true, false), List(4) { step(true) })
        repeat(100) { assertFalse("still shaking", step(true)) }
        repeat(3) { step(false) }
        assertEquals(listOf(false, false, true), List(3) { step(true) })
        repeat(3) { step(false) }
        repeat(5) { assertFalse("within the pause", step(true)) }
    }

    @Test fun gyroJitterIgnoresAPan() {
        val nanos = 20_000_000L
        fun tracker(x: (Int) -> Float) = CameraMotionTracker(org.mockito.Mockito.mock(android.content.Context::class.java)).apply {
            for (i in 0..20) addSampleForTest(i * nanos, x(i), 0.1f, 0f)
        }
        assertEquals(0f, tracker { 0.6f }.jitter(20 * nanos), 1e-4f)
        assertEquals(0.1f, tracker { if (it % 2 == 0) 0.5f else 0.7f }.jitter(20 * nanos), 0.01f)
        assertEquals("old readings", 0f, tracker { if (it % 2 == 0) 0.5f else 0.7f }.jitter(40 * nanos), 0f)
    }
}
