// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.stages

import org.junit.Assert.assertEquals
import org.junit.Test

class Fp16Test {
    /** Every float32 bit pattern against the JDK's IEEE conversion (NaN payloads aside). */
    @Test
    fun matchesJdkOnEveryFloat() {
        var bits = 0L
        while (bits <= 0xffffffffL) {
            val f = java.lang.Float.intBitsToFloat(bits.toInt())
            val want = java.lang.Float.floatToFloat16(f)
            val got = Fp16.fromFloat(f)
            if (f.isNaN()) assertEquals(0x7c00, got.toInt() and 0x7c00) else
                assertEquals("bits %08x".format(bits), want, got)
            bits += 1
        }
    }
}
