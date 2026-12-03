// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.rawlens.srpipeline.stages.MobileCpuMatcher
import java.nio.ByteBuffer

internal object HalideAlignmentProbe {
    private external fun create(raw: ByteBuffer, width: Int, height: Int): Long
    private external fun estimate(handle: Long, raw: ByteBuffer, columns: Int, rows: Int, tile: Int): FloatArray?
    private external fun destroy(handle: Long)

    fun open(raw: ByteBuffer, width: Int, height: Int): MobileCpuMatcher? {
        System.loadLibrary("rawlens_halide_probe")
        val handle = create(raw, width, height)
        check(handle != 0L) { "Could not initialize Halide reference pyramid" }
        return object : MobileCpuMatcher {
            override fun estimate(raw: ByteBuffer, columns: Int, rows: Int, tile: Int): FloatArray? =
                HalideAlignmentProbe.estimate(handle, raw, columns, rows, tile)
            override fun close() = destroy(handle)
        }
    }
}
