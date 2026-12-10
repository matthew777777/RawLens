// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CrawAutoTest {
    @Test fun storedSpeedsMustBeCompleteAndPositive() {
        assertArrayEquals(doubleArrayOf(3.0, 1500.0, 5.0, 700.5), CrawAuto.parse("3.0,1500.0,5.0,700.5"), 0.0)
        for (bad in listOf(null, "", "3", "3,x", "3,1500,5", "3,0", "3,NaN")) assertNull(bad, CrawAuto.parse(bad))
    }

    @Test fun keepsTheBestSpeedPerCodec() {
        val now = doubleArrayOf(3.0, 1118.0, 5.0, 749.0)
        assertArrayEquals(now, CrawAuto.fastest(now, null), 0.0)
        assertArrayEquals(doubleArrayOf(3.0, 1718.0, 5.0, 749.0), CrawAuto.fastest(now, doubleArrayOf(5.0, 507.0, 3.0, 1718.0)), 0.0)
    }

    @Test fun queueGuardFallsBackUntilTheQueueDrains() {
        val guard = CrawAuto.QueueGuard(high = 3)
        val used = listOf(0, 2, 3, 2, 4, 2, 1, 2, 0).map { guard.codec(preferred = 5, fastest = 3, queued = it) }
        assertEquals(listOf(5, 5, 3, 3, 3, 3, 5, 5, 5), used)
    }
}
