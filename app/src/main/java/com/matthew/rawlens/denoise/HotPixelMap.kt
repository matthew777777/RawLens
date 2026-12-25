// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.media.Image
import android.util.Log
import com.rawlens.srpipeline.SrpBridge
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max

/**
 * User-calibrated hot-pixel maps, one per physical camera + RAW mode (format and buffer size).
 *
 * Points are stored in RAW *buffer* coordinates (the same mode always has the same sensor
 * origin), so the patch needs no metadata. Camera-owned memory is NEVER written: merges patch
 * their own staged copies (merged DNGs clean, switchable), single-frame develop patches one
 * native copy ([cleanCopy]), and the single-frame DNG reads the untouched camera plane.
 */
object HotPixelMap {
    private const val LOG_TAG = "RawLensHotPixels"
    private const val MAGIC = 0x48504D31 // "HPM1"

    class Entry(
        val width: Int,
        val height: Int,
        /** Same-colour step: 2 for Bayer, 4 for Quad-Bayer full-resolution planes. */
        val period: Int,
        /** Sorted y * width + x buffer indices. */
        val indices: IntArray,
    ) {
        fun isDefect(index: Int): Boolean = indices.binarySearch(index) >= 0
    }

    @Volatile private var dir: File? = null
    private val cache = ConcurrentHashMap<String, Entry>()
    private val missing = ConcurrentHashMap.newKeySet<String>()

    fun init(context: Context) {
        if (dir != null) return
        dir = File(context.applicationContext.filesDir, "hotpixels").also { it.mkdirs() }
    }

    fun key(cameraId: String, physicalId: String?, format: Int, width: Int, height: Int): String =
        "${cameraId}_${physicalId ?: "-"}_${format}_${width}x$height".replace(Regex("[^A-Za-z0-9_x-]"), "_")

    private fun file(key: String): File? = dir?.let { File(it, "$key.bin") }

    fun lookup(key: String): Entry? {
        cache[key]?.let { return it }
        if (key in missing) return null
        val f = file(key) ?: return null
        val entry = if (!f.isFile) null else runCatching {
            DataInputStream(f.inputStream().buffered()).use { s ->
                require(s.readInt() == MAGIC)
                val w = s.readInt(); val h = s.readInt(); val p = s.readInt(); val n = s.readInt()
                require(n in 0..(w.toLong() * h).coerceAtMost(4_000_000).toInt() && (p == 2 || p == 4))
                Entry(w, h, p, IntArray(n) { s.readInt() }.also { it.sort() })
            }
        }.onFailure { Log.w(LOG_TAG, "unreadable map $key", it) }.getOrNull()
        if (entry == null) missing += key else cache[key] = entry
        return entry
    }

    fun save(key: String, entry: Entry) {
        val f = file(key) ?: return
        DataOutputStream(f.outputStream().buffered()).use { s ->
            s.writeInt(MAGIC); s.writeInt(entry.width); s.writeInt(entry.height)
            s.writeInt(entry.period); s.writeInt(entry.indices.size)
            entry.indices.forEach(s::writeInt)
        }
        missing -= key
        cache[key] = entry
    }

    /** Deletes every saved map (Settings > Clear). Returns how many were removed. */
    fun clearAll(): Int {
        val files = dir?.listFiles { f -> f.name.endsWith(".bin") }.orEmpty()  // maps and pending lists
        files.forEach { it.delete() }
        cache.clear(); missing.clear()
        return files.size
    }

    fun savedCount(): Int = dir?.listFiles { f -> f.name.endsWith(".bin") && !f.name.contains("_pending") }?.size ?: 0

    /**
     * Original values of one patched frame. [restore] puts them back (single-frame DNG stays
     * untouched), [reapply] patches again (JPEG develop after the DNG). Both can target another
     * buffer with the same pixels, e.g. a staged merge copy.
     */
    class Undo internal constructor(
        private val buffer: ByteBuffer, private val format: Int, private val rowStride: Int,
        private val pixelStride: Int, val entry: Entry, private val values: IntArray,
    ) {
        fun restore(target: ByteBuffer = buffer, targetFormat: Int = format,
                    targetRowStride: Int = rowStride, targetPixelStride: Int = pixelStride) {
            val a = SampleAccess.of(target, targetFormat, targetRowStride, targetPixelStride) ?: return
            val w = entry.width
            for (i in entry.indices.indices) a.set(entry.indices[i] % w, entry.indices[i] / w, values[i])
        }

        fun reapply(target: ByteBuffer = buffer, targetFormat: Int = format,
                    targetRowStride: Int = rowStride, targetPixelStride: Int = pixelStride) {
            patch(target, targetFormat, entry.width, entry.height, targetRowStride, targetPixelStride, entry)
        }
    }

    /** Route of recent live frames by sensor timestamp ([register]); bounded. Nothing is written to camera memory. */
    private val routes = object : LinkedHashMap<Long, String>() {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, String>?) = size > MAX_TRACKED
    }

    /** Remembers which map a live frame belongs to (camera thread, at arrival). */
    fun register(timestampNanos: Long, key: String) {
        synchronized(routes) { routes[timestampNanos] = key }
    }

    fun keyFor(timestampNanos: Long): String? = synchronized(routes) { routes[timestampNanos] }

    /** A patched native copy of a single-frame plane; [close] frees it. */
    class CleanPlane internal constructor(val buffer: ByteBuffer, val patched: Int, val indices: IntArray) : java.io.Closeable {
        override fun close() = SrpBridge.nativeFreeDirect(buffer)
    }

    /**
     * Single-frame develop: copies the camera plane once (a memcpy, a few ms at 12 MP) into
     * native memory and patches the copy with the saved map plus the HAL list. The camera
     * buffer, and so the single-frame DNG, is never written. Null = nothing to fix.
     */
    fun cleanCopy(
        plane: ByteBuffer, format: Int, width: Int, height: Int, rowStride: Int, pixelStride: Int,
        timestampNanos: Long, halPoints: List<IntPointSnapshot>, originX: Int, originY: Int, period: Int,
    ): CleanPlane? {
        val saved = keyFor(timestampNanos)?.let(::lookup)?.takeIf { it.width == width && it.height == height }
        val hal = halPoints.mapNotNull { pt ->
            val x = pt.x - originX; val y = pt.y - originY
            if (x in 0 until width && y in 0 until height) y * width + x else null
        }
        if (saved == null && hal.isEmpty()) return null
        val indices = ((saved?.indices?.asSequence() ?: emptySequence()) + hal.asSequence()).toSortedSet().toIntArray()
        val entry = Entry(width, height, saved?.period ?: period, indices)
        val src = plane.duplicate().also { it.rewind() }
        SrpBridge.loadLibrary()
        val copy = SrpBridge.nativeAllocDirect(src.remaining().toLong()) ?: return null
        return try {
            copy.order(plane.order()).put(src).rewind()
            CleanPlane(copy, patch(copy, format, width, height, rowStride, pixelStride, entry), indices)
        } catch (failure: Throwable) {
            SrpBridge.nativeFreeDirect(copy)
            Log.w(LOG_TAG, "single-frame hot-pixel copy failed", failure)
            null
        }
    }

    fun patchTemporarily(
        buffer: ByteBuffer, format: Int, width: Int, height: Int, rowStride: Int, pixelStride: Int, entry: Entry
    ): Undo? {
        if (buffer.isReadOnly || entry.indices.isEmpty()) return null
        val access = SampleAccess.of(buffer, format, rowStride, pixelStride) ?: return null
        val values = IntArray(entry.indices.size) { access.get(entry.indices[it] % width, entry.indices[it] / width) }
        patch(buffer, format, width, height, rowStride, pixelStride, entry)
        return Undo(buffer, format, rowStride, pixelStride, entry, values)
    }

    /** Switch: merged outputs (JPEG and merged DNG) free of hot pixels. On by default. */
    const val MERGE_PREFERENCE_KEY = "hot_pixel_fix_merges"
    const val MERGE_DEFAULT = true
    @Volatile var mergeFix: Boolean = MERGE_DEFAULT
    private const val MAX_TRACKED = 96

    /**
     * The same defects in the one-step network RGB (GpuRawAmazeInput.networkRgb), which was made before the map was
     * applied: the network spread each one over its neighbours, so 3 x 3 pixels take the median of the ring around them.
     */
    fun patchNetworkRgb(rgb: ByteBuffer, width: Int, height: Int, indices: IntArray) {
        val words = rgb.duplicate().order(ByteOrder.nativeOrder()).also { it.rewind() }.asIntBuffer()
        val ring = IntArray(16)
        val channel = IntArray(16)
        for (index in indices) {
            val x = index % width
            val y = index / width
            var n = 0
            for (dy in -2..2) for (dx in -2..2) {
                if (maxOf(kotlin.math.abs(dx), kotlin.math.abs(dy)) != 2) continue
                if (x + dx in 0 until width && y + dy in 0 until height) ring[n++] = words[(y + dy) * width + x + dx]
            }
            if (n == 0) continue
            var word = 0
            for ((shift, mask) in RGB_FIELDS) {
                for (i in 0 until n) channel[i] = (ring[i] ushr shift) and mask
                channel.sort(0, n)
                word = word or (channel[n / 2] shl shift)
            }
            for (dy in -1..1) for (dx in -1..1)
                if (x + dx in 0 until width && y + dy in 0 until height) words.put((y + dy) * width + x + dx, word)
        }
    }

    /** Bit fields of one network RGB word (cpp/hgfu/hgfu.h). */
    private val RGB_FIELDS = listOf(0 to 2047, 11 to 2047, 22 to 1023)

    /** In-place median patch of RAW16 (pixel stride 2) or packed RAW10/RAW12/RAW14 planes. */
    fun patch(
        buffer: ByteBuffer, format: Int, width: Int, height: Int, rowStride: Int, pixelStride: Int, entry: Entry
    ): Int {
        if (buffer.isReadOnly || entry.indices.isEmpty()) return 0
        val access = SampleAccess.of(buffer, format, rowStride, pixelStride) ?: return 0
        val p = entry.period
        val neighbours = IntArray(8)
        var patched = 0
        for (index in entry.indices) {
            val x = index % width
            val y = index / width
            var n = 0
            for (dy in -1..1) for (dx in -1..1) {
                if (dx == 0 && dy == 0) continue
                val nx = x + dx * p
                val ny = y + dy * p
                if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue
                if (entry.isDefect(ny * width + nx)) continue
                neighbours[n++] = access.get(nx, ny)
            }
            if (n < 2) continue
            neighbours.sort(0, n)
            val median = if (n % 2 == 1) neighbours[n / 2] else (neighbours[n / 2 - 1] + neighbours[n / 2] + 1) / 2
            access.set(x, y, median)
            patched++
        }
        return patched
    }

    /** Sample read/write over one RAW plane layout. */
    private abstract class SampleAccess {
        abstract fun get(x: Int, y: Int): Int
        abstract fun set(x: Int, y: Int, v: Int)

        companion object {
            fun of(buffer: ByteBuffer, format: Int, rowStride: Int, pixelStride: Int): SampleAccess? {
                val b = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                val o = b.position()
                return when {
                    format == ImageFormat.RAW10 -> object : SampleAccess() {
                        // 4 pixels in 5 bytes: 4 high bytes, then the 2 low bits of each.
                        override fun get(x: Int, y: Int): Int {
                            val base = o + y * rowStride + (x shr 2) * 5
                            val s = (x and 3) * 2
                            return ((b.get(base + (x and 3)).toInt() and 0xff) shl 2) or
                                ((b.get(base + 4).toInt() shr s) and 3)
                        }
                        override fun set(x: Int, y: Int, v: Int) {
                            val base = o + y * rowStride + (x shr 2) * 5
                            val s = (x and 3) * 2
                            b.put(base + (x and 3), (v shr 2).toByte())
                            val low = b.get(base + 4).toInt() and (3 shl s).inv()
                            b.put(base + 4, (low or ((v and 3) shl s)).toByte())
                        }
                    }
                    format == ImageFormat.RAW12 -> object : SampleAccess() {
                        // 2 pixels in 3 bytes: 2 high bytes, then low nibbles (pixel 0 in bits 0-3).
                        override fun get(x: Int, y: Int): Int {
                            val base = o + y * rowStride + (x shr 1) * 3
                            val s = (x and 1) * 4
                            return ((b.get(base + (x and 1)).toInt() and 0xff) shl 4) or
                                ((b.get(base + 2).toInt() shr s) and 15)
                        }
                        override fun set(x: Int, y: Int, v: Int) {
                            val base = o + y * rowStride + (x shr 1) * 3
                            val s = (x and 1) * 4
                            b.put(base + (x and 1), (v shr 4).toByte())
                            val low = b.get(base + 2).toInt() and (15 shl s).inv()
                            b.put(base + 2, (low or ((v and 15) shl s)).toByte())
                        }
                    }
                    format == IMAGE_FORMAT_RAW14 -> object : SampleAccess() {
                        // 4 pixels in 7 bytes: 4 high bytes, then a little-endian 24-bit word of 6-bit tails.
                        private fun tails(base: Int): Int = (b.get(base + 4).toInt() and 0xff) or
                            ((b.get(base + 5).toInt() and 0xff) shl 8) or ((b.get(base + 6).toInt() and 0xff) shl 16)
                        override fun get(x: Int, y: Int): Int {
                            val base = o + y * rowStride + (x shr 2) * 7
                            return ((b.get(base + (x and 3)).toInt() and 0xff) shl 6) or
                                ((tails(base) shr ((x and 3) * 6)) and 63)
                        }
                        override fun set(x: Int, y: Int, v: Int) {
                            val base = o + y * rowStride + (x shr 2) * 7
                            val s = (x and 3) * 6
                            b.put(base + (x and 3), (v shr 6).toByte())
                            val low = (tails(base) and (63 shl s).inv()) or ((v and 63) shl s)
                            for (i in 0..2) b.put(base + 4 + i, (low shr (8 * i)).toByte())
                        }
                    }
                    pixelStride == 2 -> object : SampleAccess() {
                        override fun get(x: Int, y: Int): Int = b.getShort(o + y * rowStride + x * 2).toInt() and 0xffff
                        override fun set(x: Int, y: Int, v: Int) { b.putShort(o + y * rowStride + x * 2, v.toShort()) }
                    }
                    else -> null
                }
            }
        }
    }

    /**
     * Temporarily patches sparse pixel-array points (Camera2 STATISTICS_HOT_PIXEL_MAP) plus the
     * saved map [extra] into a RAW16 plane, so the zero-copy GPU develop runs instead of the CPU
     * defect fallback. Restore after the upload: the single-frame DNG keeps its original pixels.
     */
    fun patchSensorPoints(
        buffer: ByteBuffer, width: Int, height: Int, rowStride: Int, originX: Int, originY: Int,
        points: List<IntPointSnapshot>, period: Int, extra: Entry? = null
    ): Undo? {
        val indices = points.mapNotNull { pt ->
            val x = pt.x - originX; val y = pt.y - originY
            if (x in 0 until width && y in 0 until height) y * width + x else null
        }.toIntArray()
        val all = (indices.asSequence() + (extra?.takeIf { it.width == width && it.height == height }?.indices
            ?.asSequence().orEmpty())).toSortedSet().toIntArray()
        if (all.isEmpty()) return null
        return patchTemporarily(buffer, ImageFormat.RAW_SENSOR, width, height, rowStride, 2, Entry(width, height, period, all))
    }

    /**
     * Dark-frame accumulator. Each frame (unpacked to tight 16-bit codes) votes for pixels that
     * exceed the brightest of their four same-colour neighbours by [SIGMAS] x the frame's own
     * measured noise (robust MAD of the same-colour difference). A pixel voted in at least
     * [VOTE_FRACTION] of the frames is a defect: random noise and cosmic hits never repeat.
     */
    class Calibrator(val width: Int, val height: Int, val period: Int, private val black: Float, private val white: Float) {
        private val votes = ByteArray(width * height)
        var frames = 0
            private set

        /**
         * Returns null when accepted, or why the frame was rejected. [dark] = calibration frame:
         * the lens must be covered. Burst frames ([dark] false) only vote.
         */
        fun add(codes: ShortArray, dark: Boolean = true): String? {
            val p = period
            // Robust noise and level from a sparse grid (every 7th same-colour site).
            val diffs = ArrayList<Float>(width * height / 49 + 16)
            val levels = ArrayList<Float>(width * height / 49 + 16)
            var y = 2 * p
            while (y < height - 2 * p) {
                var x = 2 * p
                while (x < width - 2 * p) {
                    val c = codes[y * width + x].toInt() and 0xffff
                    val mean = ((codes[y * width + x - p].toInt() and 0xffff) + (codes[y * width + x + p].toInt() and 0xffff) +
                        (codes[(y - p) * width + x].toInt() and 0xffff) + (codes[(y + p) * width + x].toInt() and 0xffff)) / 4f
                    diffs += abs(c - mean); levels += c.toFloat()
                    x += 7 * p
                }
                y += 7 * p
            }
            if (diffs.size < 64) return "frame too small"
            diffs.sort(); levels.sort()
            val sigma = max(1.4826f * diffs[diffs.size / 2] / 1.118f, 0.5f) // c - mean(4) has 1.118 sigma
            val level = levels[levels.size / 2]
            val range = white - black
            // Covered: median at black within a few noise sigmas, and almost no bright structure.
            if (dark && level - black > max(6f * sigma, 0.01f * range)) return "lens not covered"
            if (dark && levels[levels.size * 99 / 100] - black > 0.05f * range) return "light leak"
            val threshold = SIGMAS * sigma
            for (yy in p until height - p) {
                val row = yy * width
                for (xx in p until width - p) {
                    val c = codes[row + xx].toInt() and 0xffff
                    var m = codes[row + xx - p].toInt() and 0xffff
                    val r = codes[row + xx + p].toInt() and 0xffff; if (r > m) m = r
                    val u = codes[row - p * width + xx].toInt() and 0xffff; if (u > m) m = u
                    val d = codes[row + p * width + xx].toInt() and 0xffff; if (d > m) m = d
                    if (c - m > threshold && votes[row + xx] < 120) votes[row + xx]++
                }
            }
            frames++
            return null
        }

        fun result(): IntArray {
            if (frames == 0) return IntArray(0)
            val need = ceil(frames * VOTE_FRACTION).toInt().coerceAtLeast(2)
            var n = 0
            for (v in votes) if (v >= need) n++
            val out = IntArray(n)
            var i = 0
            for (index in votes.indices) if (votes[index] >= need) out[i++] = index
            return out
        }
    }

    /** Copies one RAW plane (live or staged) into tight 16-bit codes for [Calibrator]. */
    internal fun unpack(view: RawImageView, into: ShortArray? = null): ShortArray? {
        val buffer = view.buffer ?: return null
        if (view.planeCount != 1) return null
        val w = view.width; val h = view.height
        val out = into?.takeIf { it.size == w * h } ?: ShortArray(w * h)
        val packed = PackedRawFormat.ofInt(view.format)
        if (packed != null) {
            val dest = ByteBuffer.allocateDirect(w * h * 2).order(ByteOrder.nativeOrder())
            RawPackedUnpacker.unpackNativeCodes(buffer.duplicate(), w, h, view.rowStride, packed, dest)
            dest.rewind(); dest.asShortBuffer().get(out)
            return out
        }
        if (view.pixelStride != 2) return null
        val b = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val o = b.position()
        for (y in 0 until h) {
            b.position(o + y * view.rowStride)
            b.asShortBuffer().get(out, y * w, w)
        }
        return out
    }

    /** Patches a staged merge input (app-owned copy) in place with [entry]. */
    internal fun patch(view: RawImageView, entry: Entry): Int {
        val buffer = view.buffer ?: return 0
        if (view.width != entry.width || view.height != entry.height) return 0
        return runCatching {
            patch(buffer, view.format, view.width, view.height, view.rowStride, view.pixelStride, entry)
        }.getOrDefault(0)
    }

    /** Adds [indices] to the saved map for [key] (calibration redo merges with burst-learned points). */
    fun merge(key: String, width: Int, height: Int, period: Int, indices: IntArray, replace: Boolean = false) {
        val old = if (replace) null else lookup(key)?.takeIf { it.width == width && it.height == height }
        val all = (old?.indices?.asSequence().orEmpty() + indices.asSequence()).toSortedSet().toIntArray()
        save(key, Entry(width, height, period, all))
    }

    /**
     * Layer 2: automatic per-burst detection, no user action. A pixel that beats all four
     * same-colour neighbours by [SIGMAS] x noise at the same SENSOR position in most frames is a
     * defect: under hand shake real scene points move between frames, a hot pixel does not.
     * The current burst is always patched; a pixel joins the saved map (single frames and the
     * viewfinder) only after two separate handheld bursts, so a tripod shot of a tiny light
     * never becomes a permanent defect.
     */
    internal fun learnFromBurst(views: List<RawImageView>, key: String, period: Int, handheld: Boolean): Int {
        if (views.size < 3) return 0
        val first = views[0]
        if (views.any { it.width != first.width || it.height != first.height || it.format != first.format }) return 0
        val t0 = android.os.SystemClock.elapsedRealtime()
        val use = views.take(MAX_LEARN_FRAMES)
        val calibrator = Calibrator(first.width, first.height, period, 0f, 65535f)
        var codes: ShortArray? = null
        for (view in use) {
            codes = unpack(view, codes) ?: return 0
            calibrator.add(codes, dark = false)
        }
        val found = calibrator.result()
        val known = lookup(key)
        val fresh = if (known == null) found else found.filter { !known.isDefect(it) }.toIntArray()
        if (fresh.isEmpty()) return 0
        val burstEntry = Entry(first.width, first.height, period, fresh)
        views.forEach { patch(it, burstEntry) }
        if (handheld) synchronized(this) {
            val pendingKey = "${key}_pending"
            val pending = lookup(pendingKey)?.takeIf { it.width == first.width && it.height == first.height }
            val promoted = if (pending == null) IntArray(0) else fresh.filter { pending.isDefect(it) }.toIntArray()
            save(pendingKey, Entry(first.width, first.height, period, nextPending(pending, fresh, promoted)))
            if (promoted.isNotEmpty()) merge(key, first.width, first.height, period, promoted)
            Log.i(LOG_TAG, "burst $key: ${fresh.size} new, ${promoted.size} saved to map")
        }
        Log.i(LOG_TAG, "burst hot pixels $key: ${fresh.size} patched from ${use.size} frames in " +
            "${android.os.SystemClock.elapsedRealtime() - t0} ms")
        return fresh.size
    }

    /** Seen once so far: the old list without the [promoted] points, plus the new ones. Sorted. */
    internal fun nextPending(pending: Entry?, fresh: IntArray, promoted: IntArray): IntArray {
        val done = promoted.toHashSet() // built once: up to MAX_PENDING points are looked up in it
        return (pending?.indices?.filter { it !in done }.orEmpty() +
            fresh.filter { pending?.isDefect(it) != true }).distinct().sorted().takeLast(MAX_PENDING).toIntArray()
    }

    private const val MAX_LEARN_FRAMES = 4
    private const val MAX_PENDING = 20000

    const val SIGMAS = 6f
    const val VOTE_FRACTION = 0.75f
}
