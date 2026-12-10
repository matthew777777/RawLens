// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.system.Os
import android.system.OsConstants
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.util.concurrent.Executors
import java.util.concurrent.Future

/**
 * Memory plan for a full-size LK-R burst taken while earlier ones still merge. Merges run one at a time, so the
 * new burst's own merge only has to fit once the running one is gone; until then its stills sit in cache files
 * ([FullSizeFrame.spill]) and only [Plan.residentFrames] copies are in memory at once. Pure, unit-tested.
 */
internal object FullSizeBurstQueue {
    /** Running + waiting full-size merges. */
    const val MAX_IN_FLIGHT = 4
    const val MIN_FREE_STORAGE = 1L shl 30

    data class Plan(val frames: Int, val residentFrames: Int)

    /** One still's RAW16 copy. */
    fun copyBytes(px: Long): Long = px * 2

    /** Per frame: the copy, plus a Bayer view for Quad stills. */
    fun frameBytes(px: Long, quad: Boolean): Long = px * 2 * (if (quad) 2 else 1)

    /** The 12 B/px output and LK-R's own budget. */
    fun fixedBytes(px: Long): Long = px * 12 + (768L shl 20)

    fun mergeBytes(px: Long, quad: Boolean, frames: Int): Long = frameBytes(px, quad) * frames + fixedBytes(px)

    /** Stills one merge can take with [headroom] bytes free. */
    fun frames(headroom: Long, px: Long, quad: Boolean): Int =
        ((headroom - fixedBytes(px)) / frameBytes(px, quad)).toInt()

    /** Free bytes left once the running merge ([runningBytes] in all, [footprint] of it allocated) has the rest. */
    fun freeBeside(runHeadroom: Long, runningBytes: Long, footprint: Long): Long =
        runHeadroom - (runningBytes - footprint).coerceAtLeast(0)

    /** Null = the queue is full for now. [footprint]: process memory above its idle level. */
    fun plan(inFlight: Int, headroom: Long, runHeadroom: Long, runningBytes: Long, footprint: Long,
             px: Long, quad: Boolean, wanted: Int): Plan? {
        if (inFlight >= MAX_IN_FLIGHT) return null
        val frames = minOf(wanted, frames(headroom + footprint.coerceAtLeast(0), px, quad))
        val resident = (freeBeside(runHeadroom, runningBytes, footprint) / copyBytes(px)).coerceIn(0, 2).toInt()
        return if (frames < 2 || resident < 1) null else Plan(frames, resident)
    }

    /** Resident memory of this process; 0 when unreadable (the plan then assumes nothing is allocated yet). */
    fun residentBytes(): Long = try {
        File("/proc/self/statm").readText().split(' ')[1].toLong() * Os.sysconf(OsConstants._SC_PAGESIZE)
    } catch (_: Exception) { 0L }
}

/** One still of a full-size burst: in native memory, or ([spill]) in an unlinked cache file until its merge. */
internal class FullSizeFrame(view: RawImageView) {
    /** Geometry only: [RawImageView.buffer] is null. */
    val info: RawImageView = view.copy(buffer = null)
    private var view: RawImageView? = view
    private var file: RandomAccessFile? = null
    private var write: Future<*>? = null
    @Volatile var spilling = false
        private set

    /** Moves the samples to storage in the background. On a write error the still stays in memory. */
    fun spill(directory: File) {
        spilling = true
        write = io.submit {
            try { writeOut(directory) } catch (failure: Exception) {
                Log.w("RawLensCamera", "Full-size still stays in memory: cache write failed", failure)
            } finally { spilling = false }
        }
    }

    private fun writeOut(directory: File) {
        val held = view ?: return
        val source = requireNotNull(held.buffer).duplicate().also { it.clear() }
        val t0 = android.os.SystemClock.elapsedRealtime()
        val path = File.createTempFile("lkr-still", ".raw", directory)
        val out = try { RandomAccessFile(path, "rw") } finally {
            // Unlinked while open: the space comes back when it is closed or the process dies.
            path.delete()
        }
        try {
            while (source.hasRemaining()) out.channel.write(source)
        } catch (failure: Exception) {
            out.close()
            throw failure
        }
        file = out
        view = null
        FullSizeRaw.free(held)
        Log.i("RawLensCamera", "Full-size still to storage: ${source.capacity() shr 20} MB in " +
            "${android.os.SystemClock.elapsedRealtime() - t0} ms")
    }

    /** The still in native memory (merge thread); read back when it was spilled. */
    @Throws(IOException::class)
    fun load(): RawImageView {
        write?.get()
        view?.let { return it }
        val source = file ?: throw IOException("Full-size still is gone")
        val bytes = FullSizeRaw.allocate(source.length())
        val loaded = info.copy(buffer = bytes)
        try {
            val target = bytes.duplicate()
            var position = 0L
            while (target.hasRemaining()) {
                val n = source.channel.read(target, position)
                if (n < 0) throw IOException("Full-size still truncated")
                position += n
            }
        } catch (failure: Exception) {
            FullSizeRaw.free(loaded)
            throw failure
        }
        view = loaded
        source.close()
        file = null
        return loaded
    }

    /** Any thread, any number of times; waits behind a write that is still running without blocking. */
    fun free() {
        if (write?.isDone == false) io.execute(::release) else release()
    }

    @Synchronized private fun release() {
        view?.let(FullSizeRaw::free)
        view = null
        file?.close()
        file = null
    }

    private companion object {
        val io = Executors.newSingleThreadExecutor { Thread(it, "RawLensBurstSpill").apply { isDaemon = true } }
    }
}
