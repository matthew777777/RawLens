// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.stages

/** IEEE binary16 conversion on the CPU (Android before API 35 has no Float.floatToFloat16). */
internal object Fp16 {
    /** Bits of the nearest fp16 (round to nearest even; overflow -> inf, NaN kept, subnormals exact). */
    fun fromFloat(f: Float): Short {
        val x = java.lang.Float.floatToRawIntBits(f)
        val sign = (x ushr 16) and 0x8000
        val e = (x ushr 23) and 0xff
        val m = x and 0x7fffff
        if (e == 0xff) return (sign or 0x7c00 or (if (m != 0) 0x200 else 0)).toShort()
        val he = e - 127 + 15
        if (he >= 0x1f) return (sign or 0x7c00).toShort()
        if (he <= 0) {
            if (he < -10) return sign.toShort()
            val mm = m or 0x800000
            val shift = 14 - he
            var h = mm ushr shift
            val rem = mm and ((1 shl shift) - 1)
            val halfway = 1 shl (shift - 1)
            if (rem > halfway || (rem == halfway && (h and 1) != 0)) h++
            return (sign or h).toShort()
        }
        // A carry out of the mantissa rolls into the exponent, which is the right result (up to inf).
        var h = (he shl 10) or (m ushr 13)
        val rem = m and 0x1fff
        if (rem > 0x1000 || (rem == 0x1000 && (h and 1) != 0)) h++
        return (sign or h).toShort()
    }
}
