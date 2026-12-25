// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VivoShotTest {
    private fun size(w: Int, h: Int) = VivoShot.Size2(w, h)

    @Test fun sizesStartWithTheCamerasOwn() {
        assertEquals(listOf(size(8192, 6144), size(8160, 6144)), VivoShot.sizes(size(4096, 3072), 2))
        assertEquals(listOf(size(8160, 6144), size(8192, 6144)), VivoShot.sizes(size(4080, 3072), 2))
        assertEquals(listOf(size(8160, 6120), size(8192, 6144)), VivoShot.sizes(size(4080, 3060), 2))
        assertEquals(size(16320, 12288), VivoShot.sizes(size(4080, 3072), 4).first())
    }

    @Test fun fullSizeAsksForTheRightKey() {
        fun names(times: Int) = VivoShot.ways(times).first().keys.map { it.name }.toSet()
        assertTrue("vivo.control.ai_highresolution" in names(2) && "vivo.control.ultra_highresolution" !in names(2))
        assertTrue("vivo.control.ultra_highresolution" in names(4) && "vivo.control.ai_highresolution" !in names(4))
        for (times in listOf(2, 4)) VivoShot.ways(times).let { ways ->
            assertEquals(0x100000L, ways.first().usage)
            // The same reader and keys twice would tell nothing new.
            assertEquals(ways.size, ways.map { it.usage to it.keys }.distinct().size)
        }
    }

    @Test fun onlyMainAndTeleAreTried() {
        val s = android.util.Size(4096, 3072)
        fun mm(value: Int) = VivoShot.worthTrying(VivoShot.Rear("2", s, value, "x"))
        assertTrue(mm(24) && mm(85) && !mm(15))
    }

    @Test fun pieceKeepsTheColourPhase() {
        for (length in listOf(3060, 6120, 6144, 8160, 8192, 12288, 16320)) VivoShot.pieceStart(length, 2048).let {
            assertEquals(0, it % 16); assertTrue(it + 2048 <= length)
        }
        assertEquals(0, VivoShot.pieceStart(1000, 1000))
    }
}
