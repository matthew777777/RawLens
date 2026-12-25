// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CoolDownTest {
    private val fine = CoolDown.Heat(1, 35f)
    private val hot = CoolDown.Heat(3, 44f)

    @Test fun noBreakWhileThePhoneIsCool() {
        assertFalse(CoolDown.due(3_600_000, CoolDown.Heat(0, 27.7f))); assertFalse(CoolDown.due(3_600_000, CoolDown.Heat(1, 39.9f)))
    }

    @Test fun aBreakEveryFiveMinutesWhenWarmAndSoonerWhenHot() {
        for (warm in listOf(CoolDown.Heat(0, 40f), CoolDown.Heat(2, 30f), CoolDown.Heat(0, null))) {
            assertFalse(CoolDown.due(299_000, warm)); assertTrue(CoolDown.due(300_000, warm))
        }
        assertFalse(CoolDown.due(59_000, hot))
        assertTrue(CoolDown.due(60_000, CoolDown.Heat(3, null))); assertTrue(CoolDown.due(60_000, CoolDown.Heat(0, 43f)))
    }

    @Test fun aMinuteAndLongerOnlyWhileHot() {
        assertFalse(CoolDown.over(59_000, fine)); assertTrue(CoolDown.over(60_000, fine))
        assertTrue(CoolDown.over(60_000, CoolDown.Heat(0, null)))
        assertFalse(CoolDown.over(60_000, hot)); assertFalse(CoolDown.over(60_000, CoolDown.Heat(0, 42f)))
        assertTrue(CoolDown.over(180_000, hot))
    }
}
