// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class PackageSpoofTest {
    private fun find(words: List<Int>, start: Int, end: Int) = PackageSpoof.sizeField(start, end, words.size * 4) { words[it / 4] }

    @Test fun theSizeAroundTheNameIsFound() {
        // Two arguments, then size 76, pid, uid, device, the name (56 bytes), one more field, and one argument after the object.
        val name = List(14) { 7 }
        assertEquals(8, find(listOf(36, 0, 76, -1, -1, 0) + name + listOf(-1, 0), 24, 80))
        // Real process and user numbers are far larger than the call.
        assertEquals(8, find(listOf(36, 0, 76, 30661, 10234, 0) + name + listOf(-1, 0), 24, 80))
    }

    @Test fun aNameOfItsOwnHasNoSize() {
        assertEquals(-1, find(listOf(36, 0, 1) + List(14) { 7 } + listOf(0), 12, 68))
        assertEquals(-1, find(List(14) { 7 }, 0, 56))
    }
}
