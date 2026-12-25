// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VfCpuRowsTest {
    private val rows = VfCpuRows()
    private fun settle() = repeat(VfCpuRows.SETTLED_FRAMES) { rows.shown(usedRows = false) }

    @Test fun `rows stop once a zero-copy route is settled`() {
        assertTrue(rows.wanted)
        repeat(VfCpuRows.SETTLED_FRAMES - 1) { rows.shown(usedRows = false) }
        assertTrue(rows.wanted)
        rows.shown(usedRows = false)
        assertFalse(rows.wanted)
    }

    @Test fun `a copy route always gets its rows`() {
        repeat(200) { rows.shown(usedRows = true) }
        assertTrue(rows.wanted)
    }

    @Test fun `a route that breaks later gets rows with the next frame`() {
        settle()
        rows.ask()
        assertTrue(rows.wanted)
    }

    @Test fun `the layout is read once per stream`() {
        var reads = 0
        repeat(5) { assertEquals(8192, rows.layout("a") { reads++; 8192 to 2 }.rowStride) }
        assertEquals(1, reads)
        assertEquals(6000, rows.layout("b") { reads++; 6000 to 2 }.rowStride)
        assertEquals(2, reads)
    }
}
