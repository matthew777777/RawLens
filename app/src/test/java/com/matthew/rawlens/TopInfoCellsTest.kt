// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TopInfoCellsTest {
    @Test fun sensorModeAndDepthAreLeftOut() =
        assertEquals(TopInfoCells("JPEG", "12 MP", null), TopInfoCells.of("JPEG · DCG14", "4080×3060", ""))

    @Test fun everyBadgeGivesFormatAndSize() {
        fun of(badge: String) = TopInfoCells.of(badge, "4080×3060", "").let { it.format to it.size }
        assertEquals("JPEG+DNG" to "12 MP", of("JPEG + DNG"))
        assertEquals("JXL" to "12 MP", of("DCG14 16:9 • AUTO AE • JXL"))
        assertEquals("DNG" to "50 MP", of("DNG · 200 → 50 MP"))
        assertEquals("JXL+DNG" to "9.4 MP", of("9.4 MP • RAW10 • JXL + DNG"))
        assertEquals("RAW" to "200 MP", of("2× · 200 MP"))
    }

    @Test fun sizeWaitsForTheSensor() = assertEquals(null, TopInfoCells.of("DNG", "", "").size)

    @Test fun oneGoldCellCountsTheRest() {
        fun feature(tags: String) = TopInfoCells.of("JPEG", "", tags).feature
        assertEquals("HDR+", feature("HDR+"))
        assertEquals("LK-R +1", feature("LK-R · ETTR"))
        assertEquals("HDR+", feature("HDR+ · 3S"))
        assertEquals(null, feature("10S"))
    }

    @Test fun specialModeTakesThePlaceOfTheSize() {
        assertEquals("12 MP", TopInfoCells.of("JPEG", "4080×3060", "").second)
        assertEquals("LK-R", TopInfoCells.of("JPEG", "4080×3060", "LK-R").second)
    }

    @Test fun longCaptionsShareTheRoom() {
        assertEquals(listOf(38f, 38f), TopInfoCells.widths(listOf(20f, 30f), 38f, 5f, 120f))
        val tight = TopInfoCells.widths(listOf(55f, 30f, 40f), 38f, 5f, 110f)
        assertEquals(110f, tight.sum(), 0.01f)
        assertTrue(tight[0] > tight[1])
    }
}
