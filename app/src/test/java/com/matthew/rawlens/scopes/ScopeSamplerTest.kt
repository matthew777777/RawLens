// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.media.Image
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.mockito.Mockito
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ScopeSamplerTest {
    private val w = 2000
    private val h = 1500
    private val black = IntArray(4) { 64 }

    private fun frame(code: (Int, Int) -> Int): Image {
        val bytes = ByteBuffer.allocate(w * h * 2).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w) bytes.putShort((y * w + x) * 2, code(x, y).toShort())
        val image = Mockito.mock(Image::class.java)
        val plane = Mockito.mock(Image.Plane::class.java)
        Mockito.`when`(image.width).thenReturn(w)
        Mockito.`when`(image.height).thenReturn(h)
        Mockito.`when`(image.planes).thenReturn(arrayOf(plane))
        Mockito.`when`(plane.buffer).thenReturn(bytes)
        Mockito.`when`(plane.rowStride).thenReturn(w * 2)
        Mockito.`when`(plane.pixelStride).thenReturn(2)
        return image
    }

    private fun wave(image: Image, cfa: Int = 0, lut: FloatArray? = null) =
        ScopeSampler.sample(image, cfa, black, 1023, ScopeMode.WAVEFORM, lut)!!.waveform!!

    @Test fun everyColumnGetsEveryRowAndClippingStaysOnTop() {
        val scope = wave(frame { x, _ -> if (x < w / 2) 64 else 1023 })
        for (channel in listOf(scope.red, scope.green, scope.blue)) for (c in 0 until scope.columns) {
            val level = if (c < scope.columns / 2) 0 else scope.levels - 1
            assertEquals("column $c", ScopeSampler.WAVE_ROWS, channel[c * scope.levels + level])
        }
    }

    @Test fun greyLandsOnTheSameLevelInEveryChannel() {
        // Coloured specks came from each channel being counted at other places.
        val scope = wave(frame { x, y -> 80 + (x / 2 * 37 + y / 2 * 11) % 800 })
        assertArrayEquals(scope.red, scope.green)
        assertArrayEquals(scope.red, scope.blue)
    }

    @Test fun channelsFollowEveryBayerOrder() {
        for (cfa in 0..3) {
            val sites = RawPreviewGeometry.channels(cfa)
            val scope = ScopeSampler.sample(frame { x, y ->
                when (sites.indexOf((y and 1) * 2 + (x and 1))) { 0 -> 1023; 3 -> 64; else -> 543 }
            }, cfa, black, 1023, ScopeMode.HISTOGRAM, null)!!.histogram!!
            val all = ScopeSampler.COLUMNS * ScopeSampler.ROWS
            assertEquals(all, scope.red[255])
            assertEquals(all, scope.blue[0])
            assertEquals(all, (125..130).sumOf { scope.green[it] })
        }
    }

    @Test fun steepShadowsLeaveNoComb() {
        // 40 sensor codes through a steep display curve: fewer codes than bins.
        val lut = FloatArray(1024) { Math.pow(it / 1023.0, 0.3).toFloat() }
        val bins = ScopeSampler.sample(frame { x, _ -> 65 + x * 40 / w }, 0, black, 1023,
            ScopeMode.HISTOGRAM, lut)!!.histogram!!.green
        val from = bins.indexOfFirst { it > 0 }
        val to = bins.indexOfLast { it > 0 }
        assertTrue(((from + to) / 2..to).all { bins[it] > 0 })
    }

    @Test fun darkWaveformHasNoEmptyStripes() {
        val lut = FloatArray(1024) { Math.pow(it / 1023.0, 1 / 2.2).toFloat() }
        val scope = wave(frame { x, y -> 64 + (x / 2 * 7 + y / 2 * 13) % 12 }, lut = lut)
        val sums = IntArray(scope.levels) { l -> (0 until scope.columns).sumOf { scope.green[it * scope.levels + l] } }
        // From half a code above black up to the brightest code: no level stays empty.
        val from = (Math.pow(0.5 / 959, 1 / 2.2) * scope.levels).toInt()
        assertTrue((from..sums.indexOfLast { it > 0 }).all { sums[it] > 0 })
    }

    @Test fun onlyTheShownScopeIsCounted() {
        val image = frame { _, _ -> 500 }
        assertNull(ScopeSampler.sample(image, 0, black, 1023, ScopeMode.HISTOGRAM, null)!!.waveform)
        assertNull(ScopeSampler.sample(image, 0, black, 1023, ScopeMode.WAVEFORM, null)!!.histogram)
        assertNull(ScopeSampler.sample(image, 5, black, 1023, ScopeMode.WAVEFORM, null))
    }

    @Test fun onlyTheRecordedPictureIsMeasured() {
        // White where a 2.39:1 take cuts rows off, then where RAW Lite cuts columns off too.
        val rows = (w / 2.39f).toInt()
        val wide = RecordedFrame(2.39f, null)
        val bars = frame { _, y -> if (y < (h - rows) / 2 - 4 || y > (h + rows) / 2 + 4) 1023 else 64 }
        val part = RecordedFrame(null, 0.5f to 0.5f)
        val around = frame { x, y -> if (x < w / 4 - 4 || x > w * 3 / 4 + 4 || y < h / 4 - 4 || y > h * 3 / 4 + 4) 1023 else 64 }
        for ((image, kept) in listOf(bars to wide, around to part)) {
            val bins = ScopeSampler.sample(image, 0, black, 1023, ScopeMode.HISTOGRAM, null, frame = kept)!!.histogram!!
            assertEquals(ScopeSampler.COLUMNS * ScopeSampler.ROWS, bins.green[0])
            val scope = ScopeSampler.sample(image, 0, black, 1023, ScopeMode.WAVEFORM, null, frame = kept)!!.waveform!!
            for (c in 0 until scope.columns) assertEquals(ScopeSampler.WAVE_ROWS, scope.green[c * scope.levels])
        }
    }

    @Test fun savedPictureUsesTheSameGrid() {
        for (value in 0..255) {
            val bins = ScopeSampler.samplePicture(300, 400, ScopeMode.HISTOGRAM) { _, line ->
                line.fill((255 shl 24) or (value shl 16) or (value shl 8) or value)
            }.histogram!!
            assertEquals(ScopeSampler.COLUMNS * ScopeSampler.ROWS, bins.red[value])
            assertArrayEquals(bins.red, bins.blue)
        }
        val scope = ScopeSampler.samplePicture(300, 400, ScopeMode.WAVEFORM) { _, line ->
            for (x in line.indices) line[x] = if (x < 150) 0xFF000000.toInt() else 0xFFFFFFFF.toInt()
        }.waveform!!
        assertEquals(ScopeSampler.WAVE_ROWS, scope.red[0])
        assertEquals(ScopeSampler.WAVE_ROWS, scope.red.last())
        assertTrue(scope.agxApplied)
    }
}
