// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.mockito.Mockito.mock
import org.mockito.Mockito.`when`
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Quick look of a single still from its sensor codes. */
class DngPreviewRawTest {
    private val w = 160
    private val h = 96

    private fun metadata(pattern: BayerPattern?) = mock(RawFrameMetadata::class.java).also {
        `when`(it.cfaPattern).thenReturn(pattern)
        `when`(it.blackLevels).thenReturn(ImmutableFloatValues(floatArrayOf(64f, 65f, 66f, 67f)))
        `when`(it.whiteLevel).thenReturn(1023f)
        `when`(it.neutralColorPoint).thenReturn(ImmutableDoubleValues(doubleArrayOf(0.4, 1.0, 0.6)))
        `when`(it.bufferGeometry).thenReturn(RawBufferGeometry.Supported(1, 0, RawCrop(0, 0, w, h), "test"))
    }

    /** A grey card (left half darker) as the sensor sees it, padded rows. */
    private fun view(pattern: BayerPattern, quad: Boolean): RawImageView {
        val stride = w * 2 + 32
        val buffer = ByteBuffer.allocate(stride * h).order(ByteOrder.nativeOrder())
        val shift = if (quad) 1 else 0
        for (y in 0 until h) for (x in 0 until w) {
            val sx = (x shr shift) + 1; val sy = y shr shift
            val neutral = doubleArrayOf(0.4, 1.0, 0.6)[pattern.colorAt(sx, sy).ordinal]
            val black = 64 + (((sy and 1) shl 1) or (sx and 1))
            buffer.putShort(y * stride + x * 2, (black + (if (x < w / 2) 100 else 400) * neutral).toInt().toShort())
        }
        return RawImageView(w, h, 32, 0L, null, buffer, stride, 2, 1, quadBayer = quad)
    }

    @Test fun greyStaysGreyForEveryPatternAndQuad() {
        for (pattern in BayerPattern.entries) for (quad in listOf(false, true)) {
            val (pw, ph, px) = DngPreview.renderRaw(view(pattern, quad), metadata(pattern))!!
            val cell = if (quad) 4 else 2
            assertEquals(w / cell / 2, pw); assertEquals(h / cell / 2, ph)
            for (p in px) {
                val c = intArrayOf(p shr 16 and 255, p shr 8 and 255, p and 255)
                assertTrue("$pattern quad=$quad ${c.toList()}", c.max() - c.min() <= 3)
            }
            assertTrue((px[pw - 1] and 255) > (px[0] and 255) + 40)
        }
    }

    @Test fun noCfaMeansNoPreview() {
        assertNull(DngPreview.renderRaw(view(BayerPattern.RGGB, false), metadata(null)))
    }
}
