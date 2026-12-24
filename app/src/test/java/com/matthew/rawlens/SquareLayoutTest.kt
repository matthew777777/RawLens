// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class SquareLayoutTest {
    @Test fun squareScreenGetsRailAndFullHeightPicture() {
        val plan = SquareLayout.plan(1276, 1280, 2.46f)!!
        assertTrue(plan.railPx >= 120 * 2.46f - 1)
        assertEquals(1276, plan.railPx + plan.pictureAreaPx)
        val (w, h) = SquareLayout.picture(plan.pictureAreaPx, 1280, wide = false)
        assertTrue("picture $w x $h", w >= 940 && h >= 1250)
    }

    @Test fun ordinaryPhonesKeepTheBottomPanel() {
        assertNull(SquareLayout.plan(1220, 2712, 3f))
        assertNull(SquareLayout.plan(1080, 1920, 3f))
        assertNull(SquareLayout.plan(720, 1280, 2f))
        assertNull(SquareLayout.plan(1600, 2560, 2f))   // tablet upright
    }

    @Test fun unfoldedFoldableAndTabletOnItsSideGetTheRail() {
        assertNotNull(SquareLayout.plan(2200, 2480, 2.5f))
        val tablet = SquareLayout.plan(2560, 1600, 2f)!!
        assertEquals(SquareLayout.MAX_RAIL_DP * 2, tablet.railPx)
    }

    @Test fun tooShortForTheRailRowsKeepsTheBottomPanel() = assertNull(SquareLayout.plan(1200, 1200, 3f))

    @Test fun widePictureIsNineBySixteen() = assertEquals(720 to 1280, SquareLayout.picture(960, 1280, wide = true))
}
