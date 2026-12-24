// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class MeteringGeometryTest {
    private val active = SensorActiveArray(100, 200, 4100, 3200)
    private val pre = SensorActiveArray(20, 40, 4220, 3240)

    @Test fun distortionModeSelectsTheAdvertisedCoordinateSpace() {
        assertEquals(pre, MeteringGeometry.activeArray(active, pre, true, true))
        assertEquals(active, MeteringGeometry.activeArray(active, pre, true, false))
        assertEquals(active, MeteringGeometry.activeArray(active, pre, false, true))
        assertEquals(active, MeteringGeometry.activeArray(active, null, true, true))
    }

    @Test fun processedPreviewCropsWithinOffsetSensorBounds() {
        assertEquals(SensorActiveArray(100, 575, 4100, 2825), MeteringGeometry.streamCrop(active, 1920, 1080))
        assertEquals(SensorActiveArray(600, 200, 3600, 3200), MeteringGeometry.streamCrop(active, 1000, 1000))
        assertEquals(active, MeteringGeometry.streamCrop(active, 4000, 3000))
    }

    @Test fun tapsAndFaceBoxesAreInverseInsideTheDisplayedCrop() {
        val crop = SensorActiveArray(1000, 750, 3000, 2250)
        for (rotation in listOf(0, 90, 180, 270)) for (mirrored in listOf(false, true)) {
            val region = MeteringGeometry.tap(.25f, .75f, crop, rotation, mirrored)
            val box = FacePriority.mapToView(HalFace(region.left, region.top, region.right, region.bottom, 100),
                crop, rotation, mirrored)
            assertEquals(.25f, (box.left + box.right) / 2, .001f)
            assertEquals(.75f, (box.top + box.bottom) / 2, .001f)
        }
    }

    @Test fun cropIntersectsActiveAndReportedInOneSpace() {
        val reported = SensorActiveArray(600, 700, 3600, 2700)
        assertEquals(reported, MeteringGeometry.crop(active, reported))
        assertEquals(active, MeteringGeometry.crop(active, null))
        // A reported crop larger than the active array clips to the array.
        assertEquals(active, MeteringGeometry.crop(active, SensorActiveArray(0, 0, 5000, 4000)))
    }

    @Test fun cropRejectsSliverIntersectionsFromMismatchedSpaces() {
        // Galaxy S26 Ultra 2.9x (0/6): every tap region collapsed to (0,0,1,1)
        // because the logical result's crop was intersected with an array from
        // another coordinate space. A usable reported crop wins over a sliver.
        val reported = SensorActiveArray(0, 0, 4080, 3060)
        assertEquals(reported, MeteringGeometry.crop(SensorActiveArray(0, 0, 1, 1), reported))
        val offset = SensorActiveArray(4079, 3059, 8159, 6119)
        assertEquals(offset, MeteringGeometry.crop(reported, offset))
        // No overlap at all is the same mismatch, not an empty metering area.
        val disjoint = SensorActiveArray(5000, 4000, 9000, 7000)
        assertEquals(disjoint, MeteringGeometry.crop(reported, disjoint))
    }

    @Test fun cropFallsBackToActiveWhenReportedIsTheSliver() {
        assertEquals(active, MeteringGeometry.crop(active, SensorActiveArray(0, 0, 1, 1)))
        assertEquals(active, MeteringGeometry.crop(active, SensorActiveArray(2000, 1500, 2000, 4000)))
    }

    @Test fun edgeTapsRemainNonemptyAndInsideTheVisibleCrop() {
        for (crop in listOf(active, SensorActiveArray(10, 20, 11, 21))) {
            for (x in listOf(0f, 1f)) for (y in listOf(0f, 1f)) {
                val region = MeteringGeometry.tap(x, y, crop, 90, true)
                assertTrue(region.left >= crop.left && region.top >= crop.top)
                assertTrue(region.right <= crop.right && region.bottom <= crop.bottom)
                assertTrue(region.right > region.left && region.bottom > region.top)
            }
        }
    }

    @Test fun edgeTapKeepsFullBoxInsideCrop() {
        val crop = SensorActiveArray(0, 0, 4000, 3000)
        val centre = MeteringGeometry.tap(.5f, .5f, crop, 0, false)
        for ((x, y) in listOf(0f to 0f, 1f to 1f, 0f to 1f, 1f to .5f)) {
            val r = MeteringGeometry.tap(x, y, crop, 0, false)
            assertEquals(centre.right - centre.left, r.right - r.left)
            assertEquals(centre.bottom - centre.top, r.bottom - r.top)
            assertTrue(r.left >= 0 && r.top >= 0 && r.right <= 4000 && r.bottom <= 3000)
        }
    }
}
