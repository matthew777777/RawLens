// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Rect
import android.media.Image
import android.os.SystemClock
import com.rawlens.srpipeline.SrpBridge
import java.nio.ByteBuffer
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Future
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * The single RAW plane plus the Image fields the merge path reads. Built
 * either from a live camera [Image] or from a native copy made by
 * [MergeInputStaging], so merges can run after the camera buffer is back
 * in the reader.
 */
internal data class RawImageView(
    val width: Int,
    val height: Int,
    val format: Int,
    val timestamp: Long,
    val cropRect: Rect?,
    /** The RAW plane; null when the image does not have exactly one plane. */
    val buffer: ByteBuffer?,
    val rowStride: Int,
    val pixelStride: Int,
    val planeCount: Int,
    /** Photo-binned copy ([PhotoBinning]): this frame is the whole (half-size) sensor array. */
    val binned: Boolean = false,
    /**
     * Quad-Bayer still ([FullSizeRaw], block 2): [buffer] is the sensor's own 2x2-block mosaic, not
     * remosaiced. Develops on the Quad-Bayer demosaic and saves a 4x4-CFA DNG, one interpolation
     * only (remosaic + demosaic was soft, X200 Ultra 85 mm).
     */
    val quadBayer: Boolean = false,
    /**
     * LK-R block-CFA merge: tight RAW16 copy of the sensor's own block samples ([cfaBlock] 2 Quad,
     * 4 = 4x4) of which [buffer] is the Bayer view; app-owned, freed with this view. Null = none.
     */
    val original: ByteBuffer? = null,
    val cfaBlock: Int = 1,
) {
    fun sampleReader(): (Int, Int) -> Int {
        val pixels = requireNotNull(buffer)
        val packed = PackedRawFormat.ofInt(format)
        if (packed != null) {
            return RawPackedUnpacker.PackedSampleReader(pixels, width, height, rowStride, format = packed)::codeAt
        }
        require(pixelStride >= Short.SIZE_BYTES)
        val input = pixels.duplicate().order(java.nio.ByteOrder.nativeOrder())
        val origin = input.position()
        return { x, y -> input.getShort(origin + y * rowStride + x * pixelStride).toInt() and 0xffff }
    }

    /** Whole-row reader (native codes into the given array): no per-sample call, no boxing. */
    fun rowReader(): (Int, ShortArray) -> Unit {
        val pixels = requireNotNull(buffer)
        val packed = PackedRawFormat.ofInt(format)
        if (packed != null) {
            return RawPackedUnpacker.PackedSampleReader(pixels, width, height, rowStride, format = packed)::readRow
        }
        require(pixelStride >= Short.SIZE_BYTES)
        val input = pixels.duplicate().order(java.nio.ByteOrder.nativeOrder())
        val origin = input.position()
        return { y, out ->
            val base = origin + y * rowStride
            for (x in 0 until width) out[x] = input.getShort(base + x * pixelStride)
        }
    }

    /** Like [sampleReader] for scattered point reads: no row cache, safe across threads. */
    fun pointReader(): (Int, Int) -> Int {
        val pixels = requireNotNull(buffer)
        val packed = PackedRawFormat.ofInt(format)
        if (packed != null) {
            return RawPackedUnpacker.PackedSampleReader(pixels, width, height, rowStride, format = packed)::pointCodeAt
        }
        return sampleReader()
    }

    fun unpackPackedForMerge(packed: PackedRawFormat): ByteBuffer {
        val pixels = requireNotNull(buffer)
        SrpBridge.loadLibrary()
        val decoded = SrpBridge.nativeAllocDirect(width.toLong() * height * Short.SIZE_BYTES)
            ?: throw OutOfMemoryError("Could not allocate unpacked RAW merge input")
        try {
            RawPackedUnpacker.unpackNativeCodes(pixels, width, height, rowStride, packed, decoded)
            return decoded
        } catch (failure: Throwable) {
            SrpBridge.nativeFreeDirect(decoded)
            throw failure
        }
    }

    companion object {
        fun of(image: Image): RawImageView {
            val planes = image.planes
            val plane = planes.singleOrNull()
            return RawImageView(
                image.width, image.height, image.format, image.timestamp,
                image.cropRect?.let(::Rect), plane?.buffer,
                plane?.rowStride ?: 0, plane?.pixelStride ?: 0, planes.size
            )
        }
    }
}

/**
 * Copies a merge burst out of the camera's ImageReader so the next shot
 * does not wait for this one's merge (queued merges used to hold their
 * RAW buffers until their own merge ran, which kept the ZSL ring empty
 * and the shutter locked). The copy is tight RAW16 in native memory (not
 * the Java heap the merges allocate from).
 */
internal object MergeInputStaging {
    private const val LOG_TAG = "RawLensCamera"

    /**
     * Staged frames, or null when the burst must stay in camera buffers:
     * not plain RAW16, staging failed, or the copy would eat into the
     * memory the merges themselves need. The returned frames' [Image]s are
     * NOT released here.
     */
    fun stage(
        context: Context,
        frames: List<BufferedRawFrame>,
        outputScale: Int = 1,
        /** Photo binning ([PhotoBinning.bin]); null = plain copy. */
        binning: ((RawImageView) -> RawImageView?)? = null,
        /**
         * Headroom to gate against; defaults to today's measured headroom.
         * The controller passes the projected value (today's headroom plus
         * the in-flight merge's working set, freed before this merge runs)
         * so a queued burst stages copies instead of pinning camera buffers
         * for the whole wait behind a running merge.
         */
        headroomBytes: Long? = null,
    ): List<BufferedRawFrame>? {
        if (frames.isEmpty()) return null
        val views = frames.map { RawImageView.of(it.image) }
        if (binning != null) stageBinned(frames, views, binning)?.let { return it }
        if (views.any { it.planeCount != 1 || it.buffer == null || it.pixelStride != 2 || it.rowStride % 2 != 0 }) {
            return null
        }
        val bytes = views.sumOf { it.width.toLong() * it.height * 2 }
        val headroom = headroomBytes ?: MergeMemoryBudget.systemHeadroomBytes(context)
        // The copy is extra memory (reader buffers stay allocated for reuse).
        // After it, free memory must still hold one merge's full working set
        // (same rule as the queue limit); otherwise keep the camera buffers
        // as before and let the merge's own gate decide.
        val px = views[0].width.toLong() * views[0].height
        if (headroom != null && headroom - bytes < MergeMemoryBudget.mergeWorkingSetBytes(px, frames.size, outputScale)) {
            Log.i(LOG_TAG, "merge inputs kept in camera buffers: copy ${MergeMemoryBudget.mb(bytes.toDouble())}MB, " +
                "headroom ${MergeMemoryBudget.mb(headroom.toDouble())}MB")
            return null
        }
        val t0 = SystemClock.elapsedRealtime()
        val copies = ArrayList<ByteBuffer>(views.size)
        try {
            for (view in views) {
                val src = view.buffer!!.duplicate().also { it.rewind() }
                // NewDirectByteBuffer is BIG_ENDIAN; RAW16 is little-endian like the camera plane.
                // Without this every getShort reader (levels, MFSR, HDR+ unpack) sees swapped bytes.
                copies += (LkrBridge.nativeStage(src, view.width, view.height, view.rowStride / 2, 16)
                    ?: throw IllegalStateException("native staging returned null"))
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN)
            }
        } catch (failure: Throwable) {
            copies.forEach(SrpBridge::nativeFreeDirect)
            Log.w(LOG_TAG, "merge input staging failed; keeping camera buffers", failure)
            return null
        }
        Log.i(LOG_TAG, "merge inputs staged: ${frames.size} frames, ${MergeMemoryBudget.mb(bytes.toDouble())}MB in " +
            "${SystemClock.elapsedRealtime() - t0} ms; camera buffers released")
        return frames.mapIndexed { i, frame ->
            frame.copy(staged = views[i].copy(buffer = copies[i], rowStride = views[i].width * 2, pixelStride = 2))
        }
    }

    /**
     * Bins every frame straight out of the camera buffer (a quarter of the
     * plain copy, so no headroom gate). All or nothing: a burst never mixes
     * binned and full-size frames; null falls back to the plain copy.
     */
    private fun stageBinned(
        frames: List<BufferedRawFrame>,
        views: List<RawImageView>,
        binning: (RawImageView) -> RawImageView?,
    ): List<BufferedRawFrame>? {
        val t0 = SystemClock.elapsedRealtime()
        val binned = ArrayList<RawImageView>(views.size)
        for (view in views) {
            val b = try { binning(view) } catch (failure: Throwable) { null }
            if (b == null) {
                binned.forEach(PhotoBinning::free)
                Log.w(LOG_TAG, "photo binning unavailable for this burst; staging full size")
                return null
            }
            binned += b
        }
        Log.i(LOG_TAG, "merge inputs binned 2x: ${frames.size} frames ${views[0].width}x${views[0].height} -> " +
            "${binned[0].width}x${binned[0].height} in ${SystemClock.elapsedRealtime() - t0} ms; camera buffers released")
        return frames.mapIndexed { i, frame -> frame.copy(staged = binned[i]) }
    }
}

/**
 * Owns one queued merge's inputs. Staging runs on [stager] right after the
 * shutter; once it succeeds the camera Images are released
 * ([onCameraBuffersReturned]) and the merge reads the native copies.
 * [release] is idempotent and frees whichever form the inputs ended in.
 */
/** Route of one merge burst for [HotPixelMap]: map key and same-colour step per frame shape. */
internal class HotPixelBurst(
    val key: (RawImageView) -> String,
    val period: (RawImageView) -> Int,
    /** Gyro saw hand shake: burst-learned pixels may join the saved map. */
    val handheld: Boolean,
)

internal class MergeInputs(
    context: Context,
    private val selected: List<BufferedRawFrame>,
    stager: ExecutorService?,
    outputScale: Int = 1,
    binning: ((RawImageView) -> RawImageView?)? = null,
    /** Hot-pixel route of this burst ([HotPixelMap]); null = leave the frames as they arrived. */
    private val hotPixels: HotPixelBurst? = null,
    /** Projected headroom for the staging gate (see [MergeInputStaging.stage]); null = measured. */
    private val projectedHeadroomBytes: Long? = null,
    private val onCameraBuffersReturned: () -> Unit,
) {
    private var hotPixelsPrepared = false
    private val released = AtomicBoolean(false)
    private val cameraReturned = AtomicBoolean(false)
    private val staging: Future<List<BufferedRawFrame>>? = stager?.let {
        try {
            it.submit(Callable {
                val staged = MergeInputStaging.stage(context, selected, outputScale, binning, projectedHeadroomBytes) ?: return@Callable selected
                returnCameraBuffers()
                staged
            })
        } catch (_: RejectedExecutionException) {
            null
        }
    }

    private fun returnCameraBuffers() {
        if (!cameraReturned.compareAndSet(false, true)) return
        selected.forEach { RawImageOwnership.release(it.image) }
        onCameraBuffersReturned()
    }

    /** The frames to merge (staged when staging worked); waits for staging. */
    fun frames(): List<BufferedRawFrame> {
        val frames = staging?.let { runCatching { it.get() }.getOrNull() } ?: selected
        synchronized(this) {
            if (!hotPixelsPrepared && !released.get()) {
                hotPixelsPrepared = true
                hotPixels?.let { route -> runCatching { prepareHotPixels(frames, route) }
                    .onFailure { android.util.Log.w("RawLensHotPixels", "burst hot-pixel pass failed", it) } }
            }
        }
        return frames
    }

    /**
     * Switch on: patch the saved map into the app-owned staged copies, then the burst pass finds
     * the rest. Camera buffers are never written: an unstaged burst (low memory) stays as is.
     */
    private fun prepareHotPixels(frames: List<BufferedRawFrame>, route: HotPixelBurst) {
        if (!HotPixelMap.mergeFix) return
        if (frames.any { it.staged == null }) {
            android.util.Log.i("RawLensHotPixels", "burst kept in camera buffers: hot-pixel pass skipped")
            return
        }
        val views = frames.map { it.view() }
        val first = views.first()
        val key = route.key(first)
        HotPixelMap.lookup(key)?.let { entry -> views.forEach { HotPixelMap.patch(it, entry) } }
        HotPixelMap.learnFromBurst(views, key, route.period(first), route.handheld)
    }

    fun release() {
        if (!released.compareAndSet(false, true)) return
        frames().forEach { frame ->
            val staged = frame.staged ?: return@forEach
            if (staged.binned) PhotoBinning.free(staged) else {
                staged.buffer?.let(SrpBridge::nativeFreeDirect)
                // QuadCrop frames keep binned = false (metadata) but carry their Quad samples for the LK-R
                // block merge: ~25 MB per frame stayed allocated after every crop-lens shot (X9U, 2026-12-09).
                staged.original?.let(PhotoBinning::freeBuffer)
            }
        }
        returnCameraBuffers()
    }
}
