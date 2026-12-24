// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

class ProfileLensDistortionTest {
    private val cal = ProfileLensDistortion.OPPO_X9U_UW

    @Test fun onlyTheX9uUltraWideMatches() {
        assertNotNull(ProfileLensDistortion.forCamera("3", "CPH2841", null))
        assertNotNull(ProfileLensDistortion.forCamera("3", "PMA120", null))
        assertNotNull(ProfileLensDistortion.forCamera("virtual:dp_oppo_x9u_standard_H0.6", "CPH2841", null))
        assertNotNull(ProfileLensDistortion.forCamera("dp_oppo_x9u_standard_H0.6", "CPH2841", null))
        assertNull(ProfileLensDistortion.forCamera("2", "CPH2841", null))
        assertNull(ProfileLensDistortion.forCamera("dp_oppo_x9u_standard_H1x", "CPH2841", null))
        assertNull(ProfileLensDistortion.forCamera("3", "PKJ110", null))
    }

    @Test fun x200uUltraWideMatchesItsTwoLensesOnly() {
        assertSame(ProfileLensDistortion.VIVO_X200U_UW, ProfileLensDistortion.forCamera("4", "V2454A", null))
        assertSame(ProfileLensDistortion.VIVO_X200U_UW, ProfileLensDistortion.forCamera("dp_vivo_x200_ultra_H14", "V2454A", null))
        assertNull(ProfileLensDistortion.forCamera("3", "V2454A", null))
        assertNull(ProfileLensDistortion.forCamera("dp_vivo_x200_ultra_H35", "V2454A", null))
    }

    @Test fun warpRectilinear2FollowsTheRationalModelAtBothReadouts() {
        for (cal in listOf(ProfileLensDistortion.OPPO_X9U_UW, ProfileLensDistortion.VIVO_X200U_UW)) for (scale in intArrayOf(1, 2)) {
            val w = cal.width * scale; val h = cal.height * scale
            val bytes = requireNotNull(ProfileLensDistortion.opcodeList(cal, w, h, RawCrop(0, 0, w, h)))
            val b = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
            assertEquals(1, b.int); assertEquals(14, b.int); assertEquals(0x01060000, b.int)
            assertEquals(1, b.int); assertEquals(bytes.size - 20, b.int); assertEquals(1, b.int)
            val kr = DoubleArray(15) { b.double }; val kt = DoubleArray(2) { b.double }
            assertEquals(0.0, b.double, 0.0); assertEquals(1.0, b.double, 0.0)
            val cx = b.double * w; val cy = b.double * h
            assertEquals(0, b.int); assertFalse(b.hasRemaining())
            val n = hypot(max(cx, w - cx), max(cy, h - cy))
            var worst = 0.0
            for (j in 0..24) for (i in 0..32) {
                val x = w * i / 32.0; val y = h * j / 24.0
                val dx = (x - cx) / n; val dy = (y - cy) / n
                val r2 = dx * dx + dy * dy; val r = sqrt(r2)
                var f = 0.0; var p = 1.0
                for (c in kr) { f += c * p; p *= r }
                val wx = cx + n * (dx * f + 2 * kt[0] * dx * dy + kt[1] * (r2 + 2 * dx * dx))
                val wy = cy + n * (dy * f + kt[0] * (r2 + 2 * dy * dy) + 2 * kt[1] * dx * dy)
                // Calibration is in 4096x3072 pixel indices; the frame may be a 2x readout.
                val (sx, sy) = cal.sourcePixel((x / scale) - 0.5, (y / scale) - 0.5)
                worst = max(worst, hypot((sx + 0.5) * scale - wx, (sy + 0.5) * scale - wy) / scale)
            }
            assertTrue("max error $worst px", worst < 1.0)
        }
    }

    @Test fun otherAspectOrLargeCropIsRefused() {
        assertNull(ProfileLensDistortion.opcodeList(cal, 4000, 2250, RawCrop(0, 0, 4000, 2250)))
        assertNull(ProfileLensDistortion.opcodeList(cal, 4096, 3072, RawCrop(200, 100, 3600, 2800)))
        assertNotNull(ProfileLensDistortion.opcodeList(cal, 4096, 3072, RawCrop(4, 4, 4088, 3064)))
    }

    @Test fun tapAndOverlayMappingsAreInverse() {
        VfLensWarp.current = cal
        try {
            for ((u, v) in listOf(0.5f to 0.5f, 0.1f to 0.2f, 0.95f to 0.9f)) {
                val (su, sv) = VfLensWarp.toSource(u, v)
                val (cu, cv) = VfLensWarp.toCorrected(su, sv)
                assertEquals(u, cu, 1e-4f); assertEquals(v, cv, 1e-4f)
            }
            val map = requireNotNull(VfLensWarp.cellMap(64, 48))
            assertEquals(24 * 64 + 32, map[24 * 64 + 32])   // centre cell stays put
        } finally {
            VfLensWarp.current = null
        }
        assertEquals(0.3f to 0.7f, VfLensWarp.toSource(0.3f, 0.7f))
        assertNull(VfLensWarp.cellMap(64, 48))
    }
}
