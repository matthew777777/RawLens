// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class BguSampleTest {
    @Test fun parityMatchesScalarForOddAndEvenStepsAndCrops() {
        val w = 32
        val stride = w * 2 + 16
        val buf = ByteBuffer.allocate(stride * w).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until w) for (x in 0 until w) buf.putShort(y * stride + x * 2, ((x * 71 + y * 97) % 1024).toShort())
        val levels = floatArrayOf(10f, 30f, 50f, 70f)
        val inv = FloatArray(4) { 1f / (1023f - levels[it]) }
        for (step in 2..5) for (left in 0..1) for (top in 0..1) {
            for (channels in arrayOf(intArrayOf(0, 1, 2, 3), intArrayOf(3, 2, 1, 0), intArrayOf(1, 0, 3, 2), intArrayOf(2, 3, 0, 1))) {
                val out = ByteArray(4 * 4 * 4)
                val linear = FloatArray(out.size)
                assertTrue(BguSample.sampleLowFrameLinear(buf, stride, 2, left, top, step, 4, 4, channels, levels, inv, linear))
                assertTrue(BguSample.sampleLowFrame(buf, stride, 2, left, top, step, 4, 4, channels, levels, inv, out))
                for (y in 0..3) for (x in 0..3) for (k in 0..3) {
                    val sx = left + x * step + channels[k] % 2
                    val sy = top + y * step + channels[k] / 2
                    val phase = (sy and 1) * 2 + (sx and 1)
                    val code = buf.getShort(sy * stride + sx * 2).toInt() and 65535
                    assertEquals(((code - levels[phase]) * inv[phase]).coerceIn(0f, 1f), linear[k * 16 + y * 4 + x], 1e-7f)
                    val expected = (((code - levels[phase]) * inv[phase]).coerceIn(0f, 1f) * 255f + .5f).toInt()
                    assertEquals(expected, out[k * 16 + y * 4 + x].toInt() and 255)
                }
            }
        }
    }
    @Test fun linearSamplerPreservesSensorStepsThatCollapseToOneByte() {
        val width = 8
        val buf = ByteBuffer.allocate(width * 2 * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0..1) for (x in 0 until width) {
            buf.putShort((y * width + x) * 2, (128 + x / 2).toShort())
        }
        val out = FloatArray(16)
        val bytes = ByteArray(16)
        val args = intArrayOf(0, 1, 2, 3)
        val black = FloatArray(4)
        val inv = FloatArray(4) { 1f / 4095f }
        assertTrue(BguSample.sampleLowFrameLinear(buf, width * 2, 2, 0, 0, 2, 4, 1, args, black, inv, out))
        assertTrue(BguSample.sampleLowFrame(buf, width * 2, 2, 0, 0, 2, 4, 1, args, black, inv, bytes))
        for (ch in 0..3) for (x in 0..3) {
            assertEquals((128 + x) / 4095f, out[ch * 4 + x], 1e-8f)
            if (x > 0) assertTrue(out[ch * 4 + x] > out[ch * 4 + x - 1])
            assertEquals(bytes[ch * 4], bytes[ch * 4 + x])
        }
    }

    private fun plane8(): ByteBuffer {
        // 8x8 u16 codes: code(x, y) = (x + y * 8) * 16 (0..1008).
        val buf = ByteBuffer.allocate(8 * 8 * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until 8) for (x in 0 until 8) {
            buf.putShort((y * 8 + x) * 2, ((x + y * 8) * 16).toShort())
        }
        return buf
    }

    @Test fun samplesQuadsPlanar() {
        val out = ByteArray(2 * 2 * 4)
        val ok = BguSample.sampleLowFrame(
            plane8(), 16, 2, 0, 0, 4, 2, 2,
            intArrayOf(0, 1, 2, 3), FloatArray(4), FloatArray(4) { 1f / 1023 },
            out
        )
        assertTrue(ok)
        // Texel (0,0) <- quad (0,0): codes 0, 16, 128, 144.
        assertEquals(0.toByte(), out[0])
        assertEquals(4.toByte(), out[4])
        assertEquals(32.toByte(), out[8])
        assertEquals(36.toByte(), out[12])
        // Texel (1,0) <- quad (4,0): codes 64, 80, 192, 208.
        assertEquals(16.toByte(), out[1])
        assertEquals(20.toByte(), out[5])
        assertEquals(48.toByte(), out[9])
        assertEquals(52.toByte(), out[13])
        // Texel (0,1) <- quad (0,4): codes 512, 528, 640, 656.
        assertEquals(128.toByte(), out[2])
        assertEquals(132.toByte(), out[6])
        assertEquals(160.toByte(), out[10])
        assertEquals(164.toByte(), out[14])
    }

    @Test fun samplesStridedPlane() {
        // Same codes at pixelStride 4 (rowStride 32).
        val buf = ByteBuffer.allocate(8 * 32).order(ByteOrder.LITTLE_ENDIAN)
        for (y in 0 until 8) for (x in 0 until 8) {
            buf.putShort(y * 32 + x * 4, ((x + y * 8) * 16).toShort())
        }
        val out = ByteArray(2 * 2 * 4)
        val ok = BguSample.sampleLowFrame(
            buf, 32, 4, 0, 0, 4, 2, 2,
            intArrayOf(0, 1, 2, 3), FloatArray(4), FloatArray(4) { 1f / 1023 },
            out
        )
        assertTrue(ok)
        assertEquals(0.toByte(), out[0])
        assertEquals(4.toByte(), out[4])
        assertEquals(32.toByte(), out[8])
        assertEquals(36.toByte(), out[12])
    }

    @Test fun clampsAndBlackLevel() {
        val out = ByteArray(1 * 1 * 4)
        val ok = BguSample.sampleLowFrame(
            plane8(), 16, 2, 6, 6, 4, 1, 1,
            intArrayOf(0, 1, 2, 3), FloatArray(4) { 64f }, FloatArray(4) { 1f / (1023 - 64) },
            out
        )
        assertTrue(ok)
        // Quad (6,6): codes 864, 880, 992, 1008 -> (code-64)/959.
        assertEquals(213.toByte(), out[0]) // (800/959*255+.5) = 213.2 -> 213
        assertEquals(217.toByte(), out[1]) // (816/959*255+.5) = 217.5 -> 217 (banker's? no: toInt truncates 217.45 -> 217)
        assertEquals(247.toByte(), out[2])
        assertEquals(251.toByte(), out[3])
    }

    @Test fun lensGlideFadesInFromUnity() {
        // First arrival: t=0 emits unity (no pop vs unlensed), t=1 the map.
        assertEquals(1f, BguViewfinder.glideGain(1f, 1.39f, 0f), 1e-6f)
        assertEquals(1.39f, BguViewfinder.glideGain(1f, 1.39f, 1f), 1e-6f)
        // Midpoint is the average: linear glide.
        assertEquals(1.195f, BguViewfinder.glideGain(1f, 1.39f, 0.5f), 1e-6f)
        // Per-offer step for the worst observed edge gain (1.39x) stays tiny:
        // 0.39/24 offers ~ 0.016 gain per frame — a smooth gradient, not a pop.
        val step = (1.39f - 1f) / BguViewfinder.LENS_GLIDE_OFFERS
        assertTrue("glide step $step too coarse", step < 0.02f)
    }

    @Test fun aeFeedForwardCancelsSensorStep() {
        // Doubling exposure (or ISO) is +1 EV of sensor light.
        val base = BguViewfinder.aeExposureLog2(20_000_000L, 1000)
        assertEquals(1.0, BguViewfinder.aeExposureLog2(40_000_000L, 1000) - base, 1e-9)
        assertEquals(1.0, BguViewfinder.aeExposureLog2(20_000_000L, 2000) - base, 1e-9)
        assertTrue(BguViewfinder.aeExposureLog2(0L, 1000).isNaN())
        assertTrue(BguViewfinder.aeExposureLog2(20_000_000L, 0).isNaN())
        // First call seeds: no compensation against itself.
        val (ref0, norm0) = BguViewfinder.aeUpdate(Double.NaN, base, BguViewfinder.AE_REF_ALPHA)
        assertEquals(base, ref0, 1e-9)
        assertEquals(0f, norm0, 1e-6f)
        // A +1 EV sensor step is cancelled ~fully on the same offer: the
        // reference (alpha 0.01) barely moves, normEv ~= -1.
        val (ref1, norm1) = BguViewfinder.aeUpdate(ref0, base + 1.0, BguViewfinder.AE_REF_ALPHA)
        assertEquals(0.01, ref1 - ref0, 1e-9)
        assertEquals(-0.99f, norm1, 1e-6f)
        // Holding the new exposure converges the reference: compensation
        // migrates into the (scene-only) meter target, sum never moves.
        var ref = ref1
        var norm = norm1
        repeat(2000) {
            val (r, n) = BguViewfinder.aeUpdate(ref, base + 1.0, BguViewfinder.AE_REF_ALPHA)
            ref = r; norm = n
        }
        assertEquals(0f, norm, 1e-3f)
        // The observed 1/49 -> 1/100 step (~-1.03 EV) cancels the same way.
        val dark = BguViewfinder.aeExposureLog2(10_000_000L, 8000)
        val (_, normStep) = BguViewfinder.aeUpdate(dark + 1.03, dark, BguViewfinder.AE_REF_ALPHA)
        assertEquals(1.02f, normStep, 0.02f)
    }

    @Test fun colorHoldFillsNullResultFromLastGood() {
        // Last-good preview color (daylight-ish): the recording case, where
        // the recorder offers frames with result=null and unity/identity
        // would flash green.
        val hold = ColorHold(
            wb = floatArrayOf(1.9f, 1f, 1f, 1.5f),
            ccm = FloatArray(9) { if (it % 4 == 0) 1.2f else 0.1f },
            neutral = doubleArrayOf(0.4, 1.0, 0.7),
            gainsSensor = floatArrayOf(1.9f, 1f, 1f, 1.5f)
        )
        val held = BguViewfinder.resolveColorHold(null, null, null, null, hold)
        assertArrayEquals(hold.wb, held.wb, 0f)
        assertArrayEquals(hold.ccm, held.ccm, 0f)
        assertArrayEquals(hold.neutral, held.neutral, 0.0)
        assertArrayEquals(hold.gainsSensor, held.gainsSensor, 0f)
        // No hold ever seeded: unity/identity defaults (unchanged fallback).
        val fresh = BguViewfinder.resolveColorHold(null, null, null, null, null)
        assertArrayEquals(floatArrayOf(1f, 1f, 1f, 1f), fresh.wb, 0f)
        assertArrayEquals(FloatArray(9) { if (it % 4 == 0) 1f else 0f }, fresh.ccm, 0f)
        assertNull(fresh.neutral)
        assertNull(fresh.gainsSensor)
        // Fresh result parts win over a stale hold; missing parts mix.
        val mixed = BguViewfinder.resolveColorHold(
            floatArrayOf(2.1f, 1f, 1f, 1.3f), null, null,
            floatArrayOf(2.1f, 1f, 1f, 1.3f), hold
        )
        assertArrayEquals(floatArrayOf(2.1f, 1f, 1f, 1.3f), mixed.wb, 0f)
        assertArrayEquals(hold.ccm, mixed.ccm, 0f)
        assertArrayEquals(hold.neutral, mixed.neutral, 0.0)
        assertArrayEquals(floatArrayOf(2.1f, 1f, 1f, 1.3f), mixed.gainsSensor, 0f)
        // Defensive copies: mutating inputs after resolve is contained.
        val wbIn = floatArrayOf(2f, 1f, 1f, 1f)
        val out = BguViewfinder.resolveColorHold(wbIn, null, null, null, hold)
        wbIn[0] = 99f
        hold.wb[1] = 99f
        assertEquals(2f, out.wb[0], 0f)
        assertEquals(1f, out.wb[1], 0f)
    }

    @Test fun levelsHoldFillsNullResultFromLastGood() {
        // Recording offers no result: the dynamic per-frame black/white
        // levels must hold preview's last-good values, not fall back to the
        // static pattern (per-channel delta reads as a greenish cast).
        val held = LevelsHold(floatArrayOf(66f, 64f, 65f, 63f), 1023f)
        val statik = LevelsHold(floatArrayOf(64f, 64f, 64f, 64f), 1023f)
        val rec = BguViewfinder.resolveLevelsHold(null, held, statik)
        assertArrayEquals(held.levels, rec.levels, 0f)
        assertEquals(held.white, rec.white, 0f)
        // Cold engine, no hold ever seeded: static fallback unchanged.
        val cold = BguViewfinder.resolveLevelsHold(null, null, statik)
        assertArrayEquals(statik.levels, cold.levels, 0f)
        assertEquals(statik.white, cold.white, 0f)
        // Fresh result levels win over a stale hold.
        val fresh = LevelsHold(floatArrayOf(67f, 64f, 64f, 62f), 4095f)
        val live = BguViewfinder.resolveLevelsHold(fresh, held, statik)
        assertArrayEquals(fresh.levels, live.levels, 0f)
        assertEquals(fresh.white, live.white, 0f)
        // Defensive copies: mutating inputs after resolve is contained.
        val inLv = floatArrayOf(70f, 70f, 70f, 70f)
        val out = BguViewfinder.resolveLevelsHold(LevelsHold(inLv, 1023f), held, statik)
        inLv[0] = 99f
        held.levels[1] = 99f
        assertEquals(70f, out.levels[0], 0f)
        assertEquals(1023f, out.white, 0f)
    }

    @Test fun sharpnessFlatIsZeroCheckerboardIsHigh() {
        val w = 8
        val h = 8
        val flat = ByteArray(w * h * 4) { 100 }
        assertEquals(0f, BguSample.guideSharpness(flat, w, h), 0.0001f)
        // Gr plane (plane 1) as a 0/255 checkerboard: every neighbour
        // gradient is 255, so the score saturates at 1.
        val check = ByteArray(w * h * 4)
        for (j in 0 until h) for (i in 0 until w) {
            check[w * h + j * w + i] = if ((i + j) % 2 == 0) 0 else -1
        }
        assertEquals(1f, BguSample.guideSharpness(check, w, h), 0.0001f)
        // Degenerate sizes score 0 instead of dividing by zero.
        assertEquals(0f, BguSample.guideSharpness(ByteArray(4), 1, 1), 0.0001f)
    }

    @Test fun rejectsOutOfBounds() {
        val out = ByteArray(2 * 2 * 4)
        assertFalse(
            BguSample.sampleLowFrame(
                plane8(), 16, 2, 0, 0, 64, 2, 2,
                intArrayOf(0, 1, 2, 3), FloatArray(4), FloatArray(4) { 1f / 1023 },
                out
            )
        )
        assertFalse(
            BguSample.sampleLowFrame(
                plane8(), 0, 2, 0, 0, 4, 2, 2,
                intArrayOf(0, 1, 2, 3), FloatArray(4), FloatArray(4) { 1f / 1023 },
                out
            )
        )
    }

    /** Packs 10/12/14-bit codes the way Camera2 does, rows [stride] bytes apart, [offset] bytes in. */
    private fun pack(codes: (Int, Int) -> Int, w: Int, h: Int, f: PackedRawFormat, stride: Int, offset: Int): ByteBuffer {
        val buf = ByteBuffer.allocateDirect(offset + stride * (h - 1) + f.packedRowBytes(w)).order(ByteOrder.nativeOrder())
        val group = if (f == PackedRawFormat.RAW12) 2 else 4
        val lowBits = f.bitsPerPixel - 8
        val bytes = group * f.bitsPerPixel / 8
        for (y in 0 until h) for (g in 0 until w / group) {
            val at = offset + y * stride + g * bytes
            var low = 0
            for (i in 0 until group) {
                val code = codes(g * group + i, y)
                buf.put(at + i, (code shr lowBits).toByte())
                low = low or ((code and ((1 shl lowBits) - 1)) shl (i * lowBits))
            }
            for (b in 0 until bytes - group) buf.put(at + group + b, (low shr (8 * b)).toByte())
        }
        buf.position(offset)
        return buf
    }

    @Test fun packedRowsGiveExactlyTheUnpackedSamples() {
        val w = 32
        for (f in PackedRawFormat.entries) {
            val max = (1 shl f.bitsPerPixel) - 1
            val stride = f.packedRowBytes(w) + 3
            val packed = pack({ x, y -> (x * 7919 + y * 104729) and max }, w, w, f, stride, 5)
            val plain = RawPackedUnpacker.PreviewPlaneReader().unpack(packed, w, w, stride, f)
            val levels = floatArrayOf(10f, 30f, 50f, 70f)
            val inv = FloatArray(4) { 1f / (max - levels[it]) }
            for (step in intArrayOf(2, 4, 8)) for (left in intArrayOf(0, 2)) for (cfa in 0..3) {
                val n = (w - left) / step
                val channels = BguGeometry.cfaSites(cfa)
                val expected = FloatArray(n * n * 4)
                val actual = FloatArray(n * n * 4)
                assertTrue(BguSample.sampleLowFrameLinear(plain, w * 2, 2, left, left, step, n, n, channels, levels, inv, expected))
                assertTrue(BguSample.sampleLowFramePacked(packed, stride, f, left, left, step, n, n, channels, levels, inv, actual))
                assertArrayEquals(expected, actual, 0f)
                assertEquals(5, packed.position())
            }
            // One row short: refused, nothing read past the end.
            assertFalse(BguSample.sampleLowFramePacked(packed, stride, f, 0, 0, 2, w / 2, w / 2 + 1, intArrayOf(0, 1, 2, 3),
                levels, inv, FloatArray(w / 2 * (w / 2 + 1) * 4)))
        }
    }
}
