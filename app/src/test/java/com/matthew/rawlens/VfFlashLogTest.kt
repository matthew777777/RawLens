// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VfFlashLogTest {
    private fun VfFlashLog.run(vararg means: Double) = means.map { add(it, 1.0, 400, 20_000_000L) }

    @Test fun reportsAShortFlashOnce() {
        val out = VfFlashLog().run(.1, .1, .1, .2, .1, .1, .1, .1, .1, .1, .1, .1)
        assertTrue("$out", out.filterNotNull().size == 1)
        assertTrue("$out", out.filterNotNull().first().contains("iso 400 20.0ms"))
    }

    @Test fun aRampOrANewLevelIsNotAFlash() {
        VfFlashLog().run(.1, .11, .12, .13, .14, .15, .16, .17).forEach { assertNull(it) }
        VfFlashLog().run(.1, .1, .1, .1, .1, .2, .2, .2, .2, .2, .2, .2).forEach { assertNull(it) }
    }
}
