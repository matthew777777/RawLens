package com.matthew.rawlens

/**
 * LOG colour signalling for APV (RFC 9924) from a platform/hardware encoder,
 * after utalpt/rawr's ApvLogMetadata.h. The encoder writes BT.709 primaries
 * and transfer into every frame header and its APVDecoderConfigurationRecord
 * (csd-0, muxed as 'apvC'); LOG footage says "unspecified" (2) for both and
 * keeps the BT.709 matrix (1), so NLEs do not apply a BT.709 display transform.
 * Fixed-width fields: rewritten in place. Callers must patch a COPY: encoder
 * output buffers can be mapped read-only (vivo X300 Ultra SIGSEGV in rawr).
 */
object ApvColourPatch {
    const val UNSPECIFIED = 2
    const val BT709_MATRIX = 1

    private fun be32(d: ByteArray, p: Int): Long =
        ((d[p].toLong() and 0xff) shl 24) or ((d[p + 1].toLong() and 0xff) shl 16) or
            ((d[p + 2].toLong() and 0xff) shl 8) or (d[p + 3].toLong() and 0xff)

    /** Writes [count] bits of [value] starting [bit] bits after d[at], MSB first. */
    private fun putBits(d: ByteArray, at: Int, bit0: Int, value: Int, count: Int) {
        var bit = bit0
        for (i in 0 until count) {
            val idx = at + bit / 8
            val mask = 0x80 ushr (bit % 8)
            val v = d[idx].toInt() and 0xff
            d[idx] = (if ((value shr (count - 1 - i)) and 1 != 0) v or mask else v and mask.inv()).toByte()
            bit++
        }
    }

    /**
     * Access unit: optional u32 au_size, 'aPv1', then PBUs (u32 pbu_size,
     * u8 pbu_type, u16 group_id, u8 reserved). Frame PBUs (type 1-2, 25-27):
     * frame_info (12 B), reserved u8, then color_description_present_flag u1,
     * primaries u8, transfer u8, matrix u8. Returns frame headers rewritten.
     */
    fun patchAccessUnit(d: ByteArray, size: Int, primaries: Int = UNSPECIFIED,
                        transfer: Int = UNSPECIFIED, matrix: Int = BT709_MATRIX): Int {
        fun sig(p: Int) = d[p] == 'a'.code.toByte() && d[p + 1] == 'P'.code.toByte() &&
            d[p + 2] == 'v'.code.toByte() && d[p + 3] == '1'.code.toByte()
        var pos = when {
            size >= 8 && sig(4) -> 8
            size >= 4 && sig(0) -> 4
            else -> return 0
        }
        var rewritten = 0
        while (pos + 8 <= size) {
            val pbuSize = be32(d, pos)
            val pbu = pos + 4
            if (pbuSize < 4 || pbuSize > size - pbu) break
            val type = d[pbu].toInt() and 0xff
            val frame = type in 1..2 || type in 25..27
            val flags = pbu + 4 + 12 + 1
            if (frame && flags + 4 <= pbu + pbuSize && (d[flags].toInt() and 0x80) != 0) {
                putBits(d, flags, 1, primaries, 8)
                putBits(d, flags, 9, transfer, 8)
                putBits(d, flags, 17, matrix, 8)
                rewritten++
            }
            pos = pbu + pbuSize.toInt()
        }
        return rewritten
    }

    /**
     * APVDecoderConfigurationRecord: version u8 (=1), entry count u8, per entry
     * pbu_type u8 + frame-info count u8, per frame info 14 bytes (flags with
     * bit 1 = colour present, profile, level, band, w u32, h u32, chroma,
     * bitdepth, capture_time_distance) then, if present, primaries, transfer,
     * matrix, full_range (u8 each). Layout as read by rawr from the 17 Ultra.
     */
    fun patchConfigRecord(d: ByteArray, primaries: Int = UNSPECIFIED,
                          transfer: Int = UNSPECIFIED, matrix: Int = BT709_MATRIX): Int {
        val size = d.size
        if (size < 2 || d[0].toInt() != 1) return 0
        var pos = 2
        var rewritten = 0
        for (entry in 0 until (d[1].toInt() and 0xff)) {
            if (pos + 2 > size) break
            val frames = d[pos + 1].toInt() and 0xff
            pos += 2
            for (f in 0 until frames) {
                if (pos + 14 > size) return rewritten
                val colour = (d[pos].toInt() and 0x02) != 0
                pos += 14
                if (colour) {
                    if (pos + 4 > size) return rewritten
                    d[pos] = primaries.toByte()
                    d[pos + 1] = transfer.toByte()
                    d[pos + 2] = matrix.toByte()
                    pos += 4
                    rewritten++
                }
            }
        }
        return rewritten
    }
}
