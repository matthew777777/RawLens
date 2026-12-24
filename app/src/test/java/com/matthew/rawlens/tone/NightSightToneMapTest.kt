// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Liba et al. 2019 Sec. 5, Eq. 15-16 and the saturation / vignetting rules. */
class NightSightToneMapTest {
    @Test fun equation15And16() {
        assertEquals(1.0, NightSightToneMap.shadowGain(200.0), 1e-9)
        assertEquals(1.0, NightSightToneMap.shadowGain(5000.0), 1e-9)
        assertEquals(2.2, NightSightToneMap.shadowGain(0.1), 1e-9)
        assertEquals(2.2, NightSightToneMap.shadowGain(0.01), 1e-9)
        // Half way in log lux: sqrt(2.2).
        val mid = kotlin.math.sqrt(200.0 * 0.1)
        assertEquals(kotlin.math.sqrt(2.2), NightSightToneMap.shadowGain(mid), 1e-9)
        // A_h = 1 + 0.2 (A_s - 1)(1 - D)
        assertEquals(1.24, NightSightToneMap.highlightGain(2.2, 0.0), 1e-9)
        assertEquals(1.12, NightSightToneMap.highlightGain(2.2, 0.5), 1e-9)
        assertEquals(1.0, NightSightToneMap.highlightGain(2.2, 1.0), 1e-9)
    }

    @Test fun saturationAndVignette() {
        assertEquals(1.2, NightSightToneMap.saturation(0.1), 1e-9)
        assertEquals(1.0, NightSightToneMap.saturation(200.0), 1e-9)
        assertEquals(0.0, NightSightToneMap.vignetteStrength(5.0), 1e-9)
        assertEquals(1.0, NightSightToneMap.vignetteStrength(0.1), 1e-9)
        assertTrue(NightSightToneMap.vignetteStrength(1.0) in 0.3..0.6)
    }

    private class Img(val w: Int, val h: Int, init: (Int, Int) -> DoubleArray) : NightSightToneMap.Rows {
        val px = Array(w * h) { init(it % w, it / w) }
        override fun read(y: Int, out: FloatArray) { for (x in 0 until w) for (c in 0..2) out[x * 3 + c] = px[y * w + x][c].toFloat() }
        override fun write(y: Int, rgb: FloatArray) { for (x in 0 until w) px[y * w + x] = DoubleArray(3) { rgb[x * 3 + it].toDouble() } }
        fun lum(x: Int, y: Int) = px[y * w + x].let { 0.2722287 * it[0] + 0.6740818 * it[1] + 0.0536895 * it[2] }
    }

    @Test fun darkSceneLiftsShadowsMoreThanHighlightsAndKeepsBlack() {
        // Left half deep shadow (0.03), right half a lit wall (0.5), one black pixel row.
        val img = Img(256, 192) { x, y -> if (y == 0) doubleArrayOf(0.0, 0.0, 0.0)
            else if (x < 128) doubleArrayOf(0.03, 0.03, 0.03) else doubleArrayOf(0.5, 0.45, 0.4) }
        val r = NightSightToneMap.run(img, 256, 192, 0.3)!!
        val shadowGain = img.lum(40, 96) / 0.03
        val wall = 0.2722287 * 0.5 + 0.6740818 * 0.45 + 0.0536895 * 0.4
        val wallGain = img.lum(200, 96) / wall
        assertTrue("shadow $shadowGain wall $wallGain", shadowGain > wallGain)
        assertTrue(shadowGain <= r.params.shadowGain + 1e-6)
        // 0.3 lux: A_s = 2.2^(1 - ln 3 / ln 2000) = 1.96; deep-but-not-black shadow gets most of it.
        assertTrue("shadow gain $shadowGain of ${r.params.shadowGain}", shadowGain > 1.35)
        assertTrue(wallGain >= 1.0 - 0.3) // vignette only darkens towards the corners
        assertEquals(0.0, img.lum(100, 0), 1e-12)
    }

    @Test fun halfConversionRoundTripsEveryFiniteHalf() {
        // toHalf(halfToFloat(h)) == h for all finite halves (the LUT and the encoder agree).
        val f = NightSightToneMap::class.java.getDeclaredMethod("halfToFloat", Int::class.javaPrimitiveType).apply { isAccessible = true }
        for (h in 0 until 65536) {
            if ((h ushr 10) and 0x1f == 31) continue
            val v = f.invoke(NightSightToneMap, h) as Float
            assertEquals("half $h", h, NightSightToneMap.toHalf(v).toInt() and 0xffff)
        }
        assertEquals(0x3c00, NightSightToneMap.toHalf(1f).toInt() and 0xffff)
        assertEquals(0x7c00, NightSightToneMap.toHalf(1e6f).toInt() and 0xffff)
    }

    @Test fun brightSceneIsUntouched() {
        val img = Img(256, 192) { _, _ -> doubleArrayOf(0.2, 0.2, 0.2) }
        assertNull(NightSightToneMap.run(img, 256, 192, 500.0))
    }

    @Test fun saturationRaisedAroundLuminance() {
        val img = Img(256, 192) { _, _ -> doubleArrayOf(0.3, 0.2, 0.1) }
        NightSightToneMap.run(img, 256, 192, 0.1)
        val c = img.px[96 * 256 + 128]
        val before = 0.3 - 0.1
        val y = img.lum(128, 96)
        assertTrue("chroma grew", (c[0] - c[2]) / y > before / (0.2722287 * 0.3 + 0.6740818 * 0.2 + 0.0536895 * 0.1) * 1.1)
    }
}
