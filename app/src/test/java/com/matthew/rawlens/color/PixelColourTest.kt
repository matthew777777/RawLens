// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class PixelColourTest {
    /** Row by row, as a DNG holds it, to Camera2 order. */
    private fun m(vararg rows: Double) = ImmutableDoubleValues(DoubleArray(9) { rows[it % 3 * 3 + it / 3] })

    private val srgb = m(0.4375, 0.3828125, 0.140625, 0.21875, 0.71875, 0.0625, 0.015625, 0.09375, 0.7109375)

    /** The tags of a real Pixel 4a DNG: plain sRGB with the white balance in it twice. */
    private val pixel4a = CameraColorRepair.StaticColor(
        m(1.7265625, -0.8203125, -0.265625, -0.96875, 1.875, 0.0390625, 0.0390625, -0.1484375, 0.7734375),
        m(2.8125, -1.9453125, -0.4921875, -1.0703125, 2.1796875, -0.0078125, 0.0546875, -0.140625, 1.2421875),
        m(0.46875, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.6640625), m(0.6640625, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.34375),
        srgb, srgb, 21, 17)

    private fun camera(color: CameraColorRepair.StaticColor, xyz: DoubleArray): DoubleArray {
        val cm = checkNotNull(color.colorMatrix1).toRowMajorList()
        return DoubleArray(3) { r -> (0..2).sumOf { cm[r * 3 + it] * xyz[it] } }
    }

    @Test fun `the file of a Pixel 4a gets real colours`() {
        assertTrue(pixel4a.hasPlaceholder)
        val real = CameraColorRepair.ofDng(pixel4a, "Pixel 4a", 4.38f)
        assertFalse(real.hasPlaceholder)
        // Daylight white looks to the camera as this phone's calibration says, once and not twice.
        val white = camera(real, doubleArrayOf(0.95047, 1.0, 1.08883))
        assertEquals(0.46875, white[0] / white[1], 0.002)
        assertEquals(0.6640625, white[2] / white[1], 0.002)
        assertEquals(listOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), real.calibration1!!.toRowMajorList())
        // Balanced white stays D50 white.
        val forward = real.forwardMatrix1!!.toRowMajorList()
        for ((row, want) in listOf(0.9642, 1.0, 0.8252).withIndex()) assertEquals(want, (0..2).sumOf { forward[row * 3 + it] }, 0.003)
    }

    @Test fun `real matrices and other makers stay as they are`() {
        val real = pixel4a.copy(
            colorMatrix1 = m(0.849, -0.2014, -0.1226, -0.585, 1.4801, 0.1018, -0.186, 0.3981, 0.4547), colorMatrix2 = null,
            forwardMatrix1 = m(0.6528, 0.1466, 0.1649, 0.2572, 0.7861, -0.0433, 0.0293, -0.4764, 1.2722), forwardMatrix2 = null)
        val same = CameraColorRepair.ofDng(real, "Pixel 8 Pro", 6.9f)
        assertSame(real.colorMatrix1, same.colorMatrix1)
        assertSame(real.forwardMatrix1, same.forwardMatrix1)
        assertSame(real, CameraColorRepair.ofDng(real, "SM-G950F", 4.2f))
        assertNull(PixelColour.matrices("SM-G950F", 4.2f))
        assertNull(PixelColour.matrices(null, null))
    }

    @Test fun `a forward matrix that leans on a lookup table is replaced`() {
        // Google's own Pixel 4a file: real ColorMatrix, nearly plain ForwardMatrix.
        val file = CameraColorRepair.StaticColor(m(1.0577, -0.4995, -0.0103, -0.33, 1.1359, 0.221, -0.0204, 0.1332, 0.5939),
            m(1.0626, -0.4466, -0.1116, -0.4205, 1.2766, 0.1562, -0.0739, 0.2132, 0.5474), null, null,
            m(0.4382, 0.4012, 0.1249, 0.2312, 0.732, 0.0368, 0.1145, 0.0006, 0.71),
            m(0.3811, 0.4327, 0.1505, 0.1819, 0.7717, 0.0464, 0.0658, 0.0011, 0.7582), 17, 21)
        val real = CameraColorRepair.ofDng(file, "Pixel 4a", 4.38f)
        assertSame(file.colorMatrix1, real.colorMatrix1)
        assertTrue(abs(real.forwardMatrix2!!.toRowMajorList()[0] - 0.3811) > 0.05)
    }

    @Test fun `the correction of a frame is used only when it is one`() {
        fun stored(vararg rows: Double) = m(*rows).toDoubleArray()
        val google = PixelColour.frame(stored(1.797, -0.383, -0.414, -0.297, 1.359, -0.062, -0.199, -1.465, 2.664))
        assertEquals(-0.383, assertNotNullValue(google).daylight[1], 1e-9)
        assertNull(PixelColour.frame(stored(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)))
        assertNull(PixelColour.frame(stored(1.8, 0.0, 0.0, 0.0, 1.3, 0.0, 0.0, 0.0, 1.6)))
        assertNull(PixelColour.frame(null))
    }

    private fun assertNotNullValue(value: PixelColour.Matrices?): PixelColour.Matrices { assertNotNull(value); return value!! }

    @Test fun `an old recording of a Pixel 4a gets the same colours as its photo`() {
        fun rows(v: ImmutableDoubleValues?) = checkNotNull(v).toRowMajorList().joinToString(",", "[", "]")
        fun take(color: CameraColorRepair.StaticColor, model: String) = OfflineBurstMetadata.synthesize(
            """{"UniqueCameraModel":"Google $model","sensorArrangment":"rggb","blackLevel":[64,64,64,64],"whiteLevel":1023,
            "colorMatrix1":${rows(color.colorMatrix1)},"colorMatrix2":${rows(color.colorMatrix2)},
            "calibrationMatrix1":${rows(color.calibration1)},"calibrationMatrix2":${rows(color.calibration2)},
            "forwardMatrix1":${rows(color.forwardMatrix1)},"forwardMatrix2":${rows(color.forwardMatrix2)},
            "referenceIlluminant1":21,"referenceIlluminant2":17}""",
            """{"width":8,"height":8,"timestamp":"1","focalLengthMm":4.38,"asShotNeutral":[0.5,1.0,0.6]}""", 0)
        val real = CameraColorRepair.ofDng(pixel4a, "Pixel 4a", 4.38f)
        val old = take(pixel4a, "Pixel 4a")
        assertEquals(real.colorMatrix1!!.toRowMajorList(), old.colorMatrix1!!.toRowMajorList())
        assertEquals(real.forwardMatrix2!!.toRowMajorList(), old.forwardMatrix2!!.toRowMajorList())
        assertEquals(real.calibration1!!.toRowMajorList(), old.cameraCalibration1!!.toRowMajorList())
        // A new take already holds real matrices, which stay.
        val new = take(real, "Pixel 4a")
        assertEquals(real.colorMatrix1!!.toRowMajorList(), new.colorMatrix1!!.toRowMajorList())
        assertEquals(real.forwardMatrix1!!.toRowMajorList(), new.forwardMatrix1!!.toRowMajorList())
    }
}
