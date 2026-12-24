// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.res.AssetManager
import java.nio.ByteBuffer

/**
 * HDR+ burst-merge Vulkan host: context init (creates all 28 SPIR-V
 * modules on the real driver) and the full spatial/frequency merge
 * (1:1 port of the upstream merge_hdrplus recorder; see
 * assets spirv/hdrplus/UPSTREAM.md). Native failures throw
 * [RuntimeException] with the core's message.
 */
object HdrPlusVulkan {
    init {
        System.loadLibrary("hdrplus")
    }

    /**
     * Creates instance + device + compute queue and loads every manifest
     * SPIR-V module. Returns an opaque handle for [release]. [cacheFile]
     * persists the pipeline cache across runs (null keeps it in-memory).
     */
    fun init(assetManager: AssetManager, cacheFile: java.io.File? = null): Long {
        val handle = nativeInit(assetManager, cacheFile?.absolutePath)
        require(handle != 0L) { "hdrplus init returned a null handle" }
        MemoryLeakDiagnostics.vulkanHandleAllocated()
        return handle
    }

    fun release(handle: Long) {
        nativeRelease(handle)
        MemoryLeakDiagnostics.vulkanHandleReleased()
    }

    fun loadedShaderCount(handle: Long): Int = nativeLoadedShaderCount(handle)

    /** Manifest size; [loadedShaderCount] must equal this after [init]. */
    fun expectedShaderCount(): Int = nativeExpectedShaderCount()

    /** Timestamp-derived GPU time (ms) of the last [merge] run. */
    fun lastGpuMs(handle: Long): Double = nativeLastGpuMs(handle)

    /**
     * malloc-backed direct buffer of [bytes] for packed HDR+ frames and
     * the merge output. Unlike [ByteBuffer.allocateDirect] this memory is
     * NOT charged to the 512MB Java heap (largeHeap is already on):
     * packing a 12MP burst as ART direct buffers OOMs past ~12 frames
     * (logcat 2026-10-11, HdrPlusMerge.packFrame), while the same bytes
     * in native memory merge fine. Every buffer must be released with
     * [freeBuffer] (try/finally); the native registry makes double-free
     * a no-op and refuses buffers it did not allocate. Throws
     * [OutOfMemoryError] when malloc fails.
     */
    fun allocBuffer(bytes: Long): ByteBuffer {
        val buffer = nativeAllocBuffer(bytes) ?: throw OutOfMemoryError("hdrplus alloc returned null")
        MemoryLeakDiagnostics.nativeBufferAllocated(buffer.capacity().toLong())
        return buffer
    }

    /** Releases a buffer from [allocBuffer]; foreign buffers are ignored. */
    fun freeBuffer(buffer: ByteBuffer) {
        nativeFreeBuffer(buffer)
        MemoryLeakDiagnostics.nativeBufferReleased(buffer.capacity().toLong())
    }

    /**
     * Full burst merge. Each frame buffer must be direct with at least
     * W*H uint16 samples (row-major RAW codes, even W/H, 2..64 frames);
     * [blacks] holds 4 floats per frame in (y&1)*2+(x&1) phase order with
     * phase 0 at the frame's (0,0); [whites] one float per frame;
     * [isoTime] = ISO x exposure seconds per frame and [colorFactors] = as-shot neutral RGB per frame feed upstream's
     * hot-pixel strength and colour-normalised alignment (null = unknown). [brackets] = frames of different [isoTime]
     * merge as an exposure bracket onto the darkest one, which must be [refIndex]; false = one exposure.
     * [noiseSlope] / [noiseOffset] (raw codes: variance = slope * (code - black) + offset) switch the merge of one
     * exposure to the motion gate: measured noise decides what merges and every strength is ignored; 0, 0 = off.
     * [frameStrengths] is
     * an optional per-frame strength array (one float per frame, null
     * merges every companion at [strength]; the reference entry is
     * ignored). [strengthMaps] is an optional flat array of N row-major
     * mw*mh strength maps (mw/mh cover W/H in 32px blocks, reference
     * slice ignored); null keeps the frame/global path. Both paths
     * consume maps (Fast: robustness; HQ: Wiener triples). [output]
     * must be direct with at least W*H floats; it receives the merged
     * normalized CFA. Returns the GPU time in ms.
     */
    fun merge(
        handle: Long,
        frames: Array<ByteBuffer>,
        blacks: FloatArray,
        whites: FloatArray,
        refIndex: Int,
        isoTime: FloatArray?,
        colorFactors: FloatArray?,
        brackets: Boolean,
        noiseSlope: Float,
        noiseOffset: Float,
        strength: Float,
        frameStrengths: FloatArray?,
        strengthMaps: FloatArray?,
        tileSize: Int,
        searchDistance: Int,
        highQuality: Boolean,
        width: Int,
        height: Int,
        output: ByteBuffer
    ): Double = nativeMerge(
        handle, frames, blacks, whites, refIndex, isoTime, colorFactors, brackets, noiseSlope, noiseOffset, strength,
        frameStrengths, strengthMaps, tileSize, searchDistance, highQuality,
        width, height, output
    )

    /**
     * [merge] returning the merged normalized CFA as a new W*H float array, created natively only after the
     * merge's GPU images and scratch are freed: no output buffer is alive at the GPU peak (4 B/px less than
     * [merge] plus its caller's copy). GPU time via [lastGpuMs].
     */
    fun mergeToArray(
        handle: Long, frames: Array<ByteBuffer>, blacks: FloatArray, whites: FloatArray, refIndex: Int,
        isoTime: FloatArray?, colorFactors: FloatArray?, brackets: Boolean,
        noiseSlope: Float, noiseOffset: Float, strength: Float, frameStrengths: FloatArray?, strengthMaps: FloatArray?,
        tileSize: Int, searchDistance: Int, highQuality: Boolean, width: Int, height: Int
    ): FloatArray = requireNotNull(nativeMergeToArray(
        handle, frames, blacks, whites, refIndex, isoTime, colorFactors, brackets, noiseSlope, noiseOffset, strength,
        frameStrengths, strengthMaps, tileSize, searchDistance, highQuality, width, height
    )) { "HDR+ merge returned no output" }

    private external fun nativeInit(assetManager: AssetManager, cachePath: String?): Long
    private external fun nativeAllocBuffer(bytes: Long): ByteBuffer?
    private external fun nativeFreeBuffer(buffer: ByteBuffer)
    private external fun nativeRelease(handle: Long)
    private external fun nativeLoadedShaderCount(handle: Long): Int
    private external fun nativeExpectedShaderCount(): Int
    private external fun nativeLastGpuMs(handle: Long): Double
    private external fun nativeMerge(
        handle: Long, frames: Array<ByteBuffer>, blacks: FloatArray, whites: FloatArray,
        refIndex: Int, isoTime: FloatArray?, colorFactors: FloatArray?, brackets: Boolean,
        noiseSlope: Float, noiseOffset: Float, strength: Float, frameStrengths: FloatArray?,
        strengthMaps: FloatArray?, tileSize: Int, searchDistance: Int,
        highQuality: Boolean,
        width: Int, height: Int, output: ByteBuffer
    ): Double
    private external fun nativeMergeToArray(
        handle: Long, frames: Array<ByteBuffer>, blacks: FloatArray, whites: FloatArray,
        refIndex: Int, isoTime: FloatArray?, colorFactors: FloatArray?, brackets: Boolean,
        noiseSlope: Float, noiseOffset: Float, strength: Float, frameStrengths: FloatArray?,
        strengthMaps: FloatArray?, tileSize: Int, searchDistance: Int,
        highQuality: Boolean, width: Int, height: Int
    ): FloatArray?
}
