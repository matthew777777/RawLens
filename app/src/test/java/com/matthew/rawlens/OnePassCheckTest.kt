// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OnePassCheckTest {
    private val w = 120
    private val h = 160

    private fun picture(pixel: (Int, Int, Int) -> Int): FloatArray {
        val out = ByteBuffer.allocate(w * h * 4)
        for (y in 0 until h) for (x in 0 until w) for (c in 0..3) out.put(pixel(x, y, c).coerceIn(0, 255).toByte())
        return OnePassCheck.blocks(out, w, h)
    }
    private val scene = { x: Int, y: Int, c: Int -> 40 + x + (if (y > 80) 60 else 0) - c * 10 }

    @Test fun roundingIsTheSamePicture() {
        val a = picture(scene)
        assertTrue(OnePassCheck.telling(a))
        assertTrue(OnePassCheck.same(a, picture { x, y, c -> scene(x, y, c) + (x + y) % 3 - 1 }))
    }

    @Test fun wrongReadsAreCaught() {
        val a = picture(scene)
        assertFalse("black", OnePassCheck.same(a, picture { _, _, _ -> 0 }))
        assertFalse("red and blue swapped", OnePassCheck.same(a, picture { x, y, c -> scene(x, y, 2 - c) }))
        assertFalse("wrong row length", OnePassCheck.same(a, picture { x, y, c -> scene((x + y * 7) % w, y, c) }))
        assertFalse("half a stop brighter", OnePassCheck.same(a, picture { x, y, c -> scene(x, y, c) * 5 / 4 }))
    }

    @Test fun aDarkOrFlatViewProvesNothing() {
        assertFalse(OnePassCheck.telling(picture { _, _, _ -> 3 }))
        assertFalse(OnePassCheck.telling(picture { _, _, _ -> 128 }))
    }
}
