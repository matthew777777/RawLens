// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class LocalHighlightCompressionTest {
    private val identity = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    private fun frame(w: Int, h: Int, value: (Int, Int) -> Float): ByteBuffer {
        val b = ByteBuffer.allocateDirect(w * h * 12).order(ByteOrder.nativeOrder())
        for (y in 0 until h) for (x in 0 until w) { val v = value(x, y); b.putFloat(v).putFloat(v * 0.9f).putFloat(v * 0.7f) }
        b.rewind(); return b
    }
    private fun px(b: ByteBuffer, w: Int, x: Int, y: Int) = b.duplicate().order(ByteOrder.nativeOrder()).getFloat((y * w + x) * 12)

    @Test fun lampIsCompressedAndTheRestIsUntouched() {
        val w = 256; val h = 192
        // mid-grey textured room (0.1..0.3) with a small lamp at 60x display white, radius 6 px
        val scene = { x: Int, y: Int ->
            val r2 = (x - 180) * (x - 180) + (y - 60) * (y - 60)
            if (r2 <= 36) 60f * (1f - r2 / 72f) else 0.2f + 0.1f * kotlin.math.sin(x * 0.3f) * kotlin.math.cos(y * 0.2f)
        }
        val b = frame(w, h, scene)
        val r = LocalHighlightCompression.apply(b, w, h, identity, 0.0, 0.85, 1.0)
        assertNotNull(r)
        assertTrue("excess ${r!!.excessEv}", r.excessEv > 4.0)
        assertTrue("lamp centre compressed", px(b, w, 180, 60) < 60f / 4)
        // lamp keeps its own gradient (detail), not flattened
        assertTrue(px(b, w, 180, 60) > px(b, w, 184, 60))
        // far from the lamp: bit-identical
        for ((x, y) in listOf(10 to 10, 60 to 150, 250 to 190, 120 to 100)) assertEquals(scene(x, y), px(b, w, x, y), 0f)
        assertTrue("touched ${r.touched}", r.touched < 0.01)
    }

    @Test fun noHighlightsOverWhiteDoesNothing() {
        val w = 128; val h = 128
        val b = frame(w, h) { x, y -> 0.05f + 0.6f * x / w }
        assertNull(LocalHighlightCompression.apply(b, w, h, identity, 0.0, 0.85, 1.0))
        assertEquals(0.05f, px(b, w, 0, 0), 0f)
    }

    @Test fun realBulbMergeWhenProvided() {
        val path = System.getenv("LHC_IN") ?: return
        val w = System.getenv("LHC_W")!!.toInt(); val h = System.getenv("LHC_H")!!.toInt()
        val bytes = java.io.File(path).readBytes()
        val b = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()); b.put(bytes); b.rewind()
        val ev = System.getenv("LHC_EV")!!.toDouble()
        val t0 = System.currentTimeMillis()
        val r = LocalHighlightCompression.apply(b, w, h, identity, ev, 0.85, 1.0)
        println("LHC real: $r in ${System.currentTimeMillis() - t0} ms")
        val out = ByteArray(bytes.size); b.rewind(); b.get(out)
        java.io.File("$path.lhc").writeBytes(out)
    }
}
