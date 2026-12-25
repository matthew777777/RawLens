// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class CameraApiScanTest {
    /** Galaxy S26 Ultra, 2026-12-25: camera 0 was unticked, so 5, 6 and 7 were looked for behind the ultra-wide. */
    @Test fun aLeftOutMainCameraIsStillTheWayToHiddenLenses() {
        val tested = listOf("2" to "BACK")
        assertEquals(listOf("0"), CameraApiScan.likelyParent("5", "BACK", tested, listOf("0" to "BACK", "1" to "FRONT")))
        assertEquals(listOf("2"), CameraApiScan.likelyParent("5", "BACK", tested, emptyList()))
        assertEquals(listOf("0"), CameraApiScan.likelyParent("5", "BACK", listOf("0" to "BACK", "2" to "BACK"), emptyList()))
        assertEquals(emptyList<String>(), CameraApiScan.likelyParent("0", "BACK", listOf("0" to "BACK"), listOf("1" to "FRONT")))
    }

    /** Galaxy S21+, camera 50, probe 1.44. The preview list has no RAW, other lists have another shape. */
    @Test fun rawSizesAreReadFromAListWithoutAName() {
        val tags = NativeTags.parse("""
            0x80C10003 int 8 34 9248 6936 0 34 4624 3468 0 34 1920 1080 0 34 640 480 0
            0x80C10004 int 8 33 9248 6936 0 33 640 480 0 32 9248 6936 0 32 4864 3648 0
            0x80C10009 int 8 35 0 0 0 35 320 138 0 35 320 144 0 32 320 180 0
            0x80C10002 int 8 1920 1440 30 30 25 0 1920 1080 30 30 25 0 32 1 2 3""".trimIndent())
        assertEquals(mapOf(MtkImgsensorElf.Size(9248, 6936) to "80C10004", MtkImgsensorElf.Size(4864, 3648) to "80C10004"), NativeTags.rawSizes(tags))
    }

    /** OPPO CPH2841, 2026-12-24: printing the stream map threw and ended a 46 minute run. */
    @Test fun aValueThatCannotBePrintedDoesNotEndTheRun() {
        val broken = object { override fun toString(): String = throw IllegalArgumentException("must not leak") }
        assertEquals(listOf("not readable: must not leak"), CameraApiScan.tokens(broken))
        assertEquals(listOf("1", "not readable: must not leak", "null"), CameraApiScan.tokens(arrayOf(1, broken, null)))
        assertEquals(listOf("3", "4"), CameraApiScan.tokens(intArrayOf(3, 4)))
    }
}
