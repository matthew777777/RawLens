// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test

/** PhotonCamera bursts of early December 2026, which keep everything in the `sensor` block. */
class PhotonBurstFillTest {
    private val gains = (0 until 4).joinToString(",") { "1.1,1.2,1.3,1.4" }
    private val container = """{"sensor":{"width":64,"height":48,"cfa":"BGGR","black_level":[64,64,64,64],"white_level":1023,
        "color_matrix1":[[1,2],[0,1],[1,4],[0,1],[1,1],[0,1],[0,1],[0,1],[3,4]],"illuminant1":21,"white_point":[0.5,1,0.4],
        "noise_profile":[1e-4,1e-7,1e-4,1e-7,1e-4,1e-7],"gain_map":[$gains],"gain_map_width":2,"gain_map_height":2},"video":{"rotation":90}}"""

    @Test fun olderPhotonBurstOpens() {
        val full = PhotonBurstFields.completeContainer(container)
        val frame = PhotonBurstFields.completeFrame(full, """{"width":64,"height":48,"exposure_ns":65106815,"iso":492}""", 7L)
        val m = OfflineBurstMetadata.synthesize(full, frame, 0)
        assertEquals(BayerPattern.BGGR, m.cfaPattern)
        assertEquals(64 to 48, m.imageWidth to m.imageHeight)
        assertEquals(65106815L, m.exposureTimeNanos)
        assertEquals(492, m.sensitivityIso)
        assertEquals(6, m.exifOrientation)
        assertEquals(0.25, m.colorMatrix1!!.toDoubleArray()[6], 0.0) // row 0, column 2, held column by column
        assertEquals(listOf(1.1f, 1.2f, 1.3f, 1.4f), m.lensShadingMap!!.gains.toFloatArray().take(4))
        assertEquals(6, m.noiseProfile!!.size)
    }

    @Test fun otherBurstsAreLeftAlone() {
        val json = """{"sensorArrangment":"rggb","sensor":{"cfa":"RGGB"}}"""
        assertSame(json, PhotonBurstFields.completeContainer(json))
        val frame = """{"timestamp":"1"}"""
        assertSame(frame, PhotonBurstFields.completeFrame(json, frame, 0L))
    }
}
