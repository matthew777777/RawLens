// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class CrawSpecFieldsTest {
    private val matrix = List(9) { listOf(it, 128) }

    private fun container(fps: Int? = 24, audioRate: Int = 48000) = CrawSpecFields.container(
        generator = "RawLens-Video 1.0", make = "Maker", model = "Phone", cameraId = "2",
        sensor = CrawSpecFields.Sensor(4080, 2040, 10, 2, listOf(64, 64, 64, 64), 1023,
            mapOf("color_matrix1" to matrix, "forward_matrix1" to matrix, "color_matrix2" to null), 21, null, true),
        facing = "BACK", focalLengths = listOf(5.5f), apertures = null,
        fps = fps, audioRate = audioRate, audioChannels = 2, audioFloat = false)

    @Test fun `container uses the specification's names and nesting`() {
        val meta = container()
        assertEquals("RawLens-Video 1.0", meta["generator"])
        assertEquals(mapOf("make" to "Maker", "model" to "Phone", "camera_id" to "2"), meta["camera"])
        val sensor = meta["sensor"] as Map<*, *>
        assertEquals(4080, sensor["width"]); assertEquals(2040, sensor["height"])
        assertEquals("GBRG", sensor["cfa"]); assertEquals(10, sensor["bit_depth"])
        assertEquals(listOf(64, 64, 64, 64), sensor["black_level"]); assertEquals(1023, sensor["white_level"])
        assertEquals(matrix, sensor["color_matrix1"]); assertEquals(matrix, sensor["forward_matrix1"])
        assertEquals(21, sensor["illuminant1"]); assertEquals("REALTIME", sensor["timestamp_source"])
        assertEquals(mapOf("fps_num" to 24, "fps_den" to 1), meta["video"])
        assertEquals(mapOf("sample_rate" to 48000, "channels" to 2, "format" to "S16"), meta["audio"])
    }

    @Test fun `absent values are left out`() {
        val meta = container(fps = null, audioRate = 0)
        assertFalse("video" in meta); assertFalse("audio" in meta)
        val sensor = meta["sensor"] as Map<*, *>
        assertFalse("color_matrix2" in sensor); assertFalse("illuminant2" in sensor)
        assertFalse("apertures" in meta["lens"] as Map<*, *>)
        assertTrue(CrawSpecFields.frame(null, null, Float.NaN, null, null).isEmpty())
    }

    @Test fun `frame uses the specification's names`() {
        val frame = CrawSpecFields.frame(10_000_000L, 41_666_667L, 0.5f, floatArrayOf(2f, 1f, 1f, 1.5f),
            DoubleArray(8) { it.toDouble() })
        assertEquals(10_000_000L, frame["exposure_ns"]); assertEquals(41_666_667L, frame["frame_duration_ns"])
        assertEquals(0.5f, frame["focus_distance"]); assertEquals(listOf(2.0, 1.0, 1.0, 1.5), frame["awb_gains"])
        assertEquals(listOf(listOf(0.0, 1.0), listOf(2.0, 3.0), listOf(4.0, 5.0), listOf(6.0, 7.0)), frame["noise_profile"])
    }

    @Test fun `noise profile is four pairs or absent`() {
        assertEquals(List(4) { listOf(1.0, 2.0) }, CrawSpecFields.noisePairs(doubleArrayOf(1.0, 2.0)))
        assertNull(CrawSpecFields.noisePairs(DoubleArray(6)))
        assertNull(CrawSpecFields.noisePairs(DoubleArray(8) { -1.0 }))
        assertNull(CrawSpecFields.noisePairs(DoubleArray(8) { Double.NaN }))
    }

    @Test fun `an unchanged shading map is not written again`() {
        fun grid(gain: Float) = CrawLensShading.Grid(2, 1, FloatArray(8) { gain })
        assertFalse(CrawLensShading.sameMap(grid(1f), null))
        assertTrue(CrawLensShading.sameMap(grid(1f), grid(1f)))
        assertFalse(CrawLensShading.sameMap(grid(1f), grid(2f)))
    }
}
