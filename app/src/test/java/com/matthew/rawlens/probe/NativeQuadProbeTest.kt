// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.ImageFormat
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class NativeQuadProbeTest {
    private val w = 2048
    private val h = 1536

    private fun view(bytes: ByteBuffer) = RawImageView(w, h, ImageFormat.RAW_SENSOR, 0L, null, bytes, w * 2, 2, 1)

    /** Smooth scene luminance varying across the frame, per-pixel value = luminance. */
    private fun luminance(x: Int, y: Int): Double = 300.0 + (x * 37 + y * 91) % 700

    @Test fun nativeQuadMosaicIsDetected() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (y in 0 until h) for (x in 0 until w) {
            // One colour per 2x2 block (block luminance), +-1% deterministic dither.
            val blockMean = luminance(x and 1.inv(), y and 1.inv())
            val dither = 1.0 + (((x * 31 + y * 17) % 5) - 2) * 0.005
            shorts.put(y * w + x, (blockMean * dither).toInt().toShort())
        }
        assertEquals(true, NativeQuadProbe.isNativeQuad(view(buf)))
    }

    @Test fun remosaicedBayerIsRejected() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        val gains = doubleArrayOf(0.55, 1.0, 1.0, 0.5) // RGGB per phase
        for (y in 0 until h) for (x in 0 until w) {
            val gain = gains[(y % 2) * 2 + (x % 2)]
            shorts.put(y * w + x, (64.0 + luminance(x, y) * gain).toInt().toShort())
        }
        assertEquals(false, NativeQuadProbe.isNativeQuad(view(buf)))
    }

    @Test fun flatQuadFrameIsInconclusive() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        val shorts = buf.asShortBuffer()
        for (i in 0 until w * h) shorts.put(i, 500.toShort())
        assertNull(NativeQuadProbe.isNativeQuad(view(buf)))
    }

    @Test fun emptyBufferIsInconclusive() {
        val buf = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
        assertNull(NativeQuadProbe.isNativeQuad(view(buf)))
    }
}
