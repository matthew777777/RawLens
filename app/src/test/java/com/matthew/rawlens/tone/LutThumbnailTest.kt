// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class LutThumbnailTest {
    private fun cube(map: (Float, Float, Float) -> String) = CubeLut.parse(java.io.StringReader(buildString {
        append("LUT_3D_SIZE 16\n")
        for (b in 0..15) for (g in 0..15) for (r in 0..15) append(map(r / 15f, g / 15f, b / 15f)).append('\n')
    }))

    private val pixels = intArrayOf(0xFF000000.toInt(), 0xFFFFFFFF.toInt(), 0xFF336699.toInt(), 0xFFFF0000.toInt(), 0xFF01FE80.toInt())

    @Test fun identityLutKeepsEveryPixel() {
        val out = LutThumbnail(cube { r, g, b -> "$r $g $b" }).apply(pixels)
        for (i in pixels.indices) for (shift in intArrayOf(0, 8, 16, 24))
            assertEquals((pixels[i] ushr shift and 255).toFloat(), (out[i] ushr shift and 255).toFloat(), 1f)
    }

    @Test fun channelOrderIsKept() {
        val out = LutThumbnail(cube { r, g, b -> "$b $r $g" }).apply(intArrayOf(0xFFFF0000.toInt()))
        assertEquals(0xFF00FF00.toInt(), out[0])
    }
}
