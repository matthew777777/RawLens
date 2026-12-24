// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Kotlin AwbNet == tools/models/awb-net (numpy/torch) on a real Redmi mosaic crop. */
class AwbNetTest {
    private fun resource(name: String) = requireNotNull(javaClass.classLoader!!.getResourceAsStream("awb-net/$name")).readBytes()

    @Test fun matchesPythonOnRealMosaic() {
        val f = String(resource("fixture.tsv")).trim().split('\t')
        val w = f[0].toInt()
        val h = f[1].toInt()
        val black = f[3].split(',').map { it.toFloat() }.toFloatArray()
        val cm = SceneLinearColorProcessor.camera2MatrixOrNull(
            ImmutableDoubleValues(f[5].split(',').map { it.toDouble() }.toDoubleArray()))!!
        val expected = f[9].split(',').map { it.toDouble() }
        val expectedNeutral = f[10].split(',').map { it.toDouble() }
        val bytes = resource("mosaic.bin")
        val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
        buf.rewind()
        val toCanonical = AwbNet.cameraToCanonical(cm)!!
        val cells = AwbNet.cells(buf, w * 2, w, h, f[2].toInt(), black, f[4].toFloat())
        assertNotNull(cells)
        val hist = AwbNet.histograms(cells!!, toCanonical)
        val s0 = (0 until 1024).sumOf { hist[it] }
        val s1 = (1024 until 2048).sumOf { hist[it] }
        assertEquals(f[11].toDouble(), s0, 1e-3)
        assertEquals(f[12].toDouble(), s1, 1e-3)
        val out = AwbNet.predict(hist, AwbNet.meta(f[6].toDouble(), f[7].toDouble(), f[8].toDouble(), null))
        for (i in 0..2) assertEquals("output $i", expected[i], out[i], 2e-3)
        val n = AwbNet.neutral(out[0], out[1], toCanonical)!!
        for (i in 0..2) assertEquals("neutral $i", expectedNeutral[i], n[i], 2e-3)
    }

    @Test fun fallbackUsesTheNetWhenEnabled() {
        val f = String(resource("fixture.tsv")).trim().split('\t')
        val w = f[0].toInt()
        val h = f[1].toInt()
        val black = f[3].split(',').map { it.toFloat() }.toFloatArray()
        val cmValues = ImmutableDoubleValues(f[5].split(',').map { it.toDouble() }.toDoubleArray())
        val bytes = resource("mosaic.bin")
        val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes)
        buf.rewind()
        val locus = RawWhiteBalanceFallback.Locus.from(cmValues, cmValues, null, null, 21, 21)!!
        assertNotNull(locus.xyzToCameraD65)
        val learned = RawWhiteBalanceFallback.estimateDetailed(buf, w * 2, 2, w, h, f[2].toInt(), black, f[4].toFloat(), locus, 7.25)
        AwbNet.enabled = false
        try {
            val posterior = RawWhiteBalanceFallback.estimateDetailed(buf, w * 2, 2, w, h, f[2].toInt(), black, f[4].toFloat(), locus, 7.25)
            assertNotNull(learned)
            assertNotNull(posterior)
            assertTrue(learned!!.neutral.zip(posterior!!.neutral.toList()).any { (a, b) -> kotlin.math.abs(a - b) > 1e-6 })
            assertTrue(learned.confidence in 0.05..1.0)
        } finally {
            AwbNet.enabled = true
        }
    }
}
