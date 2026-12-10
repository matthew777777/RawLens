// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class RecordingSpaceTest {
    private val calls = ArrayList<Pair<Long, Long>>()
    private var works = true
    private var trims = 0
    private val space = RecordingSpace(3, { _, o, n -> calls += o to n; works }, { trims++; true })
    private val plenty = 100L shl 30

    @Test fun `stays ahead of the writer in adjoining pieces`() {
        var position = 0L
        repeat(200) { space.ensure(position, plenty); position += 9_000_000 }
        assertEquals((0 until calls.size).map { it * RecordingSpace.PIECE to RecordingSpace.PIECE }, calls)
        assertTrue(calls.last().let { it.first + it.second } >= position)
        assertTrue(calls.size <= position / RecordingSpace.PIECE + 2)
    }

    @Test fun `a drive that cannot reserve is asked once`() {
        works = false
        repeat(5) { space.ensure(it * RecordingSpace.PIECE, plenty) }
        assertEquals(1, calls.size)
        space.release()
        assertEquals(0, trims)
    }

    @Test fun `nothing is reserved when the drive is nearly full`() {
        space.ensure(0, 2 * RecordingSpace.PIECE - 1)
        assertTrue(calls.isEmpty())
    }

    @Test fun `unused space is given back once`() {
        space.ensure(0, plenty)
        space.release(); space.release()
        space.ensure(0, plenty)
        assertEquals(1, trims)
        assertEquals(1, calls.size)
    }
}
