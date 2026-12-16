// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.stages

import java.nio.ByteBuffer

/**
 * CPU tile aligner for [MobileMerge]: PhotonCamera's Halide burst aligner plus phase recovery
 * (tools/gpu/halide/burst_alignment_probe.cpp, GPL-3.0 native library loaded at run time). It aligns
 * frame k on the CPU while the GPU merges frame k-1. Frames it cannot align (dark or flat
 * references, failed phase recovery) return null, and MobileMerge aligns those on the GPU.
 *
 * Opt-in (`-Dsrpipeline.halide=1` or `SRP_HALIDE=1`): on 2026-12-03 it lost to the GPU aligner
 * (0543 edges 15-19 % softer; synthetic tile outliers 2-3x on blur/person/vehicle/repeat), so the
 * GPU aligner stays the default until that is fixed.
 */
object HalideAligner {
    const val LIBRARY = "rawlens_halide_align"

    @JvmStatic private external fun create(raw: ByteBuffer, width: Int, height: Int): Long
    @JvmStatic private external fun estimate(handle: Long, raw: ByteBuffer, columns: Int, rows: Int, tile: Int): FloatArray?
    @JvmStatic private external fun destroy(handle: Long)

    @Volatile private var loaded: Boolean? = null

    val enabled: Boolean
        get() = (System.getProperty("srpipeline.halide") ?: System.getenv("SRP_HALIDE")) == "1"

    /** Loads the native library once: [path] (desktop) or by name (Android). False if unavailable. */
    @Synchronized
    fun load(path: String? = null): Boolean = loaded ?: try {
        if (path != null) System.load(path) else System.loadLibrary(LIBRARY)
        true
    } catch (e: UnsatisfiedLinkError) {
        println("sr-pipeline Halide aligner unavailable (${e.message}); GPU alignment")
        false
    }.also { loaded = it }

    /** The [PipelineConfig.mobileCpuMatcher] factory, or null when disabled or not loadable. */
    fun factoryOrNull(path: String? = null): ((ByteBuffer, Int, Int) -> MobileCpuMatcher?)? =
        if (enabled && load(path)) ::open else null

    fun open(raw: ByteBuffer, width: Int, height: Int): MobileCpuMatcher? {
        val handle = create(raw, width, height)
        if (handle == 0L) {
            println("sr-pipeline Halide reference pyramid failed; GPU alignment")
            return null
        }
        return object : MobileCpuMatcher {
            override fun estimate(raw: ByteBuffer, columns: Int, rows: Int, tile: Int): FloatArray? =
                HalideAligner.estimate(handle, raw, columns, rows, tile)
            override fun close() = destroy(handle)
        }
    }
}
