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
    /** One-step HGF-U: the network's RGB of [buffer] (GpuRawAmazeInput.networkRgb); app-owned, freed with this view. */
    val networkRgb: ByteBuffer? = null,
    /** [buffer] is on disk ([MergeSpool]): unmap it, never free it as native memory. */
    val spooled: Boolean = false,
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
 * and the shutter locked). The copy is native memory (not the Java heap the
 * merges allocate from): tight RAW16 rows, or a packed RAW10/RAW12/RAW14
 * camera's own bytes without the row padding.
 */
internal object MergeInputStaging {
    private const val LOG_TAG = "RawLensCamera"

    /**
     * Staged frames, or null when the burst must stay in camera buffers:
     * neither plain RAW16 nor packed RAW, staging failed, or the copy would eat into the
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
         * what the running merge holds and frees before this one runs)
         * so a queued burst stages copies instead of pinning camera buffers
         * for the whole wait behind a running merge.
         */
        headroomBytes: Long? = null,
        /** Memory that must stay free after the copy; null = one merge of this burst. */
        workingSetBytes: Long? = null,
        /**
         * The merge reads packed copies one frame at a time (HDR+, MFSR), so a burst that does not fit
         * as RAW16 may stage packed (RAW10/RAW12 at the burst's real bit depth) instead of pinning the
         * camera buffers. False for LK-R (unpacks the whole burst at once, not in the working set). A packed
         * camera's frames are copied as they are either way.
         */
        allowPacked: Boolean = false,
        /** Another merge is still ahead: with no memory left the copies may wait on disk ([MergeSpool]). */
        allowSpool: Boolean = false,
        /** Called (any thread) once frame i is copied: its camera Image may go back to the reader. */
        onFrameStaged: ((Int) -> Unit)? = null,
    ): List<BufferedRawFrame>? {
        if (frames.isEmpty()) return null
        val views = frames.map { RawImageView.of(it.image) }
        if (binning != null) stageBinned(frames, views, binning)?.let { return it }
        val cameraPacked = PackedRawFormat.ofInt(views[0].format)
        if (views.any { v ->
            v.planeCount != 1 || v.buffer == null || if (cameraPacked != null)
                v.format != views[0].format || v.width % 4 != 0 || v.rowStride < cameraPacked.packedRowBytes(v.width)
            else v.pixelStride != 2 || v.rowStride % 2 != 0
        }) return null
        if (cameraPacked != null && !VfCpuNeon.available) return null
        val cameraBits = cameraPacked?.bitsPerPixel ?: 16
        val plainBytes = views.sumOf { it.width.toLong() * cameraBits / 8 * it.height }
        val headroom = headroomBytes ?: MergeMemoryBudget.systemHeadroomBytes(context)
        // The copy is extra memory (reader buffers stay allocated for reuse).
        // After it, free memory must still hold one merge's full working set
        // (same rule as the queue limit); otherwise keep the camera buffers
        // as before and let the merge's own gate decide.
        val px = views[0].width.toLong() * views[0].height
        val workingSet = workingSetBytes ?: MergeMemoryBudget.mergeWorkingSetBytes(px, frames.size, outputScale)
        var bits = cameraBits
        var spool = false
        if (headroom != null && headroom - plainBytes < workingSet) {
            // Packing only here: HDR+ reads RAW16 copies in place, a packed one costs an unpack.
            val packedBits = if (allowPacked && cameraPacked == null) packedBitsFor(views) else null
            val packedBytes = packedBits?.let { b -> views.sumOf { it.width.toLong() * b / 8 * it.height } }
            if (packedBits == null || packedBytes == null || headroom - packedBytes < workingSet) {
                Log.i(LOG_TAG, "no memory to stage merge inputs: copy ${MergeMemoryBudget.mb(plainBytes.toDouble())}MB" +
                    (packedBytes?.let { " (RAW$packedBits ${MergeMemoryBudget.mb(it.toDouble())}MB)" } ?: "") +
                    ", headroom ${MergeMemoryBudget.mb(headroom.toDouble())}MB")
                if (!allowSpool || !VfCpuNeon.available || !MergeSpool.fits(context, plainBytes)) return null
                spool = true
            } else bits = packedBits
        }
        if (!VfCpuNeon.available) return stageSequential(frames, views, plainBytes)
        val t0 = SystemClock.elapsedRealtime()
        // Allocate everything first: allocation is the only step that can fail, so a failure keeps
        // every camera buffer and a burst never ends up half staged (LK-R refuses mixed layouts).
        val copies = ArrayList<ByteBuffer>(views.size)
        val freeCopy: (ByteBuffer) -> Unit = if (spool) MergeSpool::free else SrpBridge::nativeFreeDirect
        for (view in views) {
            val bytes = view.width.toLong() * bits / 8 * view.height
            val copy = runCatching { if (spool) MergeSpool.allocate(context, bytes) else VfCpuNeon.stageAlloc(bytes) }.getOrNull()
            if (copy == null) {
                copies.forEach(freeCopy)
                Log.w(LOG_TAG, "merge input staging: no memory for ${MergeMemoryBudget.mb(bytes.toDouble())}MB; keeping camera buffers")
                return null
            }
            copies += copy.order(java.nio.ByteOrder.LITTLE_ENDIAN)
        }
        // Frames copy in parallel; each camera Image goes back as soon as its own copy is done.
        val tasks = views.mapIndexed { i, view ->
            Callable {
                val src = view.buffer!!
                if (cameraPacked != null) {
                    copyRows(src, view.rowStride, cameraPacked.packedRowBytes(view.width), view.height, copies[i])
                } else {
                    val code = VfCpuNeon.stageCopy(src, src.position(), view.rowStride / 2, view.width, view.height,
                        bits, copies[i])
                    // Geometry was checked above; a failure here is a bug, and released frames cannot be read again.
                    check(code == VfCpuNeon.OK) { "merge input staging copy failed: ${VfCpuNeon.describe(code)}" }
                }
                onFrameStaged?.invoke(i)
            }
        }
        try {
            copyPool.invokeAll(tasks).forEach { it.get() }
        } catch (failure: Throwable) {
            copies.forEach(freeCopy)
            throw IllegalStateException("merge input staging failed after camera buffers were returned", failure)
        }
        val format = if (cameraPacked != null) views[0].format else when (bits) {
            10 -> android.graphics.ImageFormat.RAW10
            12 -> android.graphics.ImageFormat.RAW12
            else -> null
        }
        Log.i(LOG_TAG, "merge inputs staged${format?.let { " RAW$bits" } ?: ""}${if (spool) " on disk" else ""}: ${frames.size} frames, " +
            "${MergeMemoryBudget.mb(copies.sumOf { it.capacity().toLong() }.toDouble())}MB in " +
            "${SystemClock.elapsedRealtime() - t0} ms; camera buffers released")
        return frames.mapIndexed { i, frame ->
            val v = views[i]
            frame.copy(staged = if (format == null) v.copy(buffer = copies[i], rowStride = v.width * 2, pixelStride = 2, spooled = spool)
                else v.copy(buffer = copies[i], format = format, rowStride = v.width * bits / 8, pixelStride = 0, spooled = spool))
        }
    }

    /** [rows] rows of [rowBytes] from the plane at [source]'s position, without the padding of [stride], to the start of [destination]. */
    internal fun copyRows(source: ByteBuffer, stride: Int, rowBytes: Int, rows: Int, destination: ByteBuffer) {
        val src = source.duplicate()
        val dst = destination.duplicate().also { it.clear() }
        val start = source.position()
        val chunk = if (stride == rowBytes) rowBytes * rows else rowBytes   // no padding: one copy
        for (y in 0 until if (stride == rowBytes) 1 else rows) {
            val from = start + y * stride
            src.limit(from + chunk).position(from)
            dst.put(src)
        }
    }

    /** Copy threads: frames are independent, each one memcpy-bound. */
    private val copyPool: ExecutorService by lazy {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        java.util.concurrent.Executors.newFixedThreadPool(threads) { r ->
            Thread(r, "RawLensStageCopy").apply { isDaemon = true }
        }
    }

    /**
     * Lossless packed depth for the burst: 10 or 12 when every sample fits (scanned, not taken from the
     * white level, which some HALs report wrong), else null. MIPI RAW10/RAW12 need width % 4 == 0.
     */
    private fun packedBitsFor(views: List<RawImageView>): Int? {
        if (!VfCpuNeon.available || views.any { it.width % 4 != 0 }) return null
        val maxima = try {
            copyPool.invokeAll(views.map { v ->
                Callable { val src = v.buffer!!; VfCpuNeon.stageMax(src, src.position(), v.rowStride / 2, v.width, v.height) }
            }).map { it.get() }
        } catch (failure: Throwable) {
            Log.w(LOG_TAG, "merge input staging: max scan failed", failure)
            return null
        }
        val max = maxima.maxOrNull() ?: return null
        return when {
            maxima.any { it < 0 } -> null
            max <= 1023 -> 10
            max <= 4095 -> 12
            else -> null
        }
    }

    /** Old one-thread RAW16 copy, kept for when the native staging library is missing. */
    private fun stageSequential(frames: List<BufferedRawFrame>, views: List<RawImageView>, bytes: Long): List<BufferedRawFrame>? {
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
        Log.i(LOG_TAG, "merge inputs staged (sequential): ${frames.size} frames, ${MergeMemoryBudget.mb(bytes.toDouble())}MB in " +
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
    /** Projected headroom for the staging gate (see [MergeInputStaging.stage]), read when the copy starts; null = measured. */
    private val projectedHeadroomBytes: () -> Long? = { null },
    /** See [MergeInputStaging.stage]. */
    private val workingSetBytes: Long? = null,
    /** See [MergeInputStaging.stage]: HDR+ / MFSR only, never LK-R. */
    private val allowPacked: Boolean = false,
    private val allowSpool: Boolean = false,
    private val onCameraBuffersReturned: () -> Unit,
) {
    private var hotPixelsPrepared = false
    private val released = AtomicBoolean(false)
    private val cameraReturned = AtomicBoolean(false)
    /** RAM of the staged copies, as told to [MergeMemoryInUse]. */
    @Volatile private var stagedRamBytes = 0L
    private val staging: Future<List<BufferedRawFrame>>? = stager?.let {
        try {
            it.submit(Callable {
                val staged = MergeInputStaging.stage(context, selected, outputScale, binning, projectedHeadroomBytes(),
                    workingSetBytes = workingSetBytes,
                    allowPacked = allowPacked, allowSpool = allowSpool,
                    // Early per-frame return; returnCameraBuffers() below is then a no-op per Image.
                    onFrameStaged = { i -> RawImageOwnership.release(selected[i].image) })
                    ?: return@Callable selected
                stagedRamBytes = staged.sumOf { frame ->
                    frame.staged?.takeIf { !it.spooled }?.let { v ->
                        (v.buffer?.capacity() ?: 0).toLong() + (v.original?.capacity() ?: 0)
                    } ?: 0L
                }
                MergeMemoryInUse.addStaged(stagedRamBytes)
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
            if (staged.spooled) staged.buffer?.let(MergeSpool::free) else if (staged.binned) PhotoBinning.free(staged) else {
                staged.buffer?.let(SrpBridge::nativeFreeDirect)
                // QuadCrop frames keep binned = false (metadata) but carry their Quad samples for the LK-R
                // block merge: ~25 MB per frame stayed allocated after every crop-lens shot (X9U, 2026-12-09).
                staged.original?.let(PhotoBinning::freeBuffer)
            }
        }
        MergeMemoryInUse.addStaged(-stagedRamBytes)
        returnCameraBuffers()
    }
}
