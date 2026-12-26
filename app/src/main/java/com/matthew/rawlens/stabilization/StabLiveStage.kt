// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.hardware.HardwareBuffer
import android.os.ParcelFileDescriptor
import android.util.Log
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * Stabilization while recording, Android side: the ring of developed frames
 * waiting for their future, the picture tracker thread, the gyro feed and the
 * warp submit. [StabLive] plans, [VfStabLive] draws.
 *
 * Camera thread per frame: develop into [target], [submitted], then [warp]
 * for the frame that is due. Buffer reuse is safe without extra fences: a
 * ring buffer is written again [RING_SPARE] frames after its warp was
 * submitted, and the recorder joins its three slots before every submit.
 */
internal class StabLiveStage private constructor(
    private val context: Context,
    private val lensKey: String,
    private val planner: StabLive,
    private val motion: MotionRecorder?,
    private val ring: List<Entry>,
    private val width: Int,
    private val yStrideB: Int,
    private val uvStrideB: Int,
    private val tracker: Long,
) : AutoCloseable {
    private class Entry(val ref: HardwareBufferRef) {
        var ptsUs = 0L
        var ts = 0L
        @Volatile var tracked = CountDownLatch(0)
    }
    private class Look(val seq: Long, val entry: Entry, val fd: Int)

    /** One finished warp: its frame's own times and the GPU completion fd (or a negative code). */
    class Due(val fd: Int, val ptsUs: Long, val sensorTsNs: Long)

    private var next = 0L
    @Volatile private var closed = false
    private val looks = ArrayBlockingQueue<Look>(2)
    private val gyroLock = Any()
    private var planMs = 0.0
    private var planMaxMs = 0.0
    private var planned = 0
    private var pulled = 0
    @Volatile private var trackMs = 0.0
    @Volatile private var trackedPairs = 0
    @Volatile private var lostPairs = 0
    @Volatile private var skippedPairs = 0
    private val points = if (tracker != 0L) VfStabLive.trackerPoints(tracker) else FloatArray(0)
    private val thread = if (tracker == 0L) null else Thread(::trackLoop, "StabLiveTrack").apply { start() }

    /** Where the next frame is developed. */
    fun target(): HardwareBuffer {
        val e = ring[(next % ring.size).toInt()]
        // Normally long done: the tracker holds at most three frames, the ring many more.
        if (!e.tracked.await(1, TimeUnit.SECONDS)) error("stabilization tracker stuck")
        return e.ref.buffer
    }

    /** The frame in [target] was submitted; [fd] = its GPU completion (stays the caller's). */
    fun submitted(ts: Long, exposureNs: Long, skewNs: Long, ptsUs: Long, fd: Int) {
        val e = ring[(next % ring.size).toInt()]
        e.ts = ts
        e.ptsUs = ptsUs
        planner.addFrame(next, ts, exposureNs, skewNs)
        if (thread != null) {
            val dup = try { ParcelFileDescriptor.fromFd(fd).detachFd() } catch (_: Exception) { -1 }
            if (dup >= 0) {
                e.tracked = CountDownLatch(1)
                // Tracker behind: skip this picture, the next pair spans the gap.
                if (!looks.offer(Look(next, e, dup))) {
                    e.tracked.countDown()
                    VfEglImport.closeSyncFd(dup)
                    skippedPairs++
                }
            }
        }
        next++
    }

    /** Plans and submits the warp that is due into [dst] (picture and its layout, null = our own; asked for only then); null while the look-ahead fills, or when nothing is left ([flush]). */
    fun warp(dst: () -> Pair<HardwareBuffer, IntArray?>, slot: Int, flush: Boolean = false): Due? {
        feedGyro()
        val t0 = System.nanoTime()
        val out = planner.next(flush) ?: return null
        val ms = (System.nanoTime() - t0) / 1e6
        planMs += ms
        planMaxMs = maxOf(planMaxMs, ms)
        planned++
        if (out.pulled) pulled++
        val e = ring[(out.seq % ring.size).toInt()]
        val (buffer, layout) = dst()
        val fd = VfStabLive.submitNative(e.ref.buffer, buffer, yStrideB, uvStrideB, layout, out.mesh, slot)
        if (planned % 150 == 0) logStats("live stab")
        return Due(fd, e.ptsUs, e.ts)
    }

    private fun feedGyro() {
        val m = motion ?: return
        synchronized(gyroLock) {
            while (true) {
                val c = m.drainGyro(512) ?: break
                for (i in 0 until c.count) planner.addGyro(c.timestampsNs[i], c.axes[3 * i], c.axes[3 * i + 1], c.axes[3 * i + 2])
            }
        }
    }

    private fun trackLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
        var ref = -1L
        while (true) {
            val l = try { looks.poll(50, TimeUnit.MILLISECONDS) } catch (_: InterruptedException) { null }
            if (l == null) { if (closed) return else continue }
            try {
                val ready = VfEglImport.awaitSyncFd(l.fd, 1_000)
                val t0 = System.nanoTime()
                if (!ready || !VfStabLive.trackerLoad(tracker, l.entry.ref.buffer, yStrideB)) { ref = -1L; continue }
                l.entry.tracked.countDown() // pixels are copied; the ring may move on
                val from = ref
                ref = l.seq
                if (from < 0) continue
                feedGyro()
                val r = planner.predict(from, l.seq, points)?.let { VfStabLive.trackerMatch(tracker, it) }
                if (r == null) lostPairs++ else {
                    if (planner.addVision(from, l.seq, r[0].toDouble(), r[1].toDouble(), r[2].toDouble(), r[3].toDouble())) trackedPairs++
                    else lostPairs++
                }
                val ms = (System.nanoTime() - t0) / 1e6
                trackMs = if (trackMs == 0.0) ms else 0.9 * trackMs + 0.1 * ms
            } catch (e: Exception) {
                Log.w(TAG, "live stab tracker: ${e.message}")
                ref = -1L
            } finally {
                l.entry.tracked.countDown()
                VfEglImport.closeSyncFd(l.fd)
            }
        }
    }

    private fun logStats(head: String) = Log.i(TAG, "$head frames=$planned pulled=$pulled " +
        "plan=${"%.2f".format(planMs / maxOf(1, planned))}/${"%.2f".format(planMaxMs)}ms " +
        "track=${"%.2f".format(trackMs)}ms pairs=$trackedPairs lost=$lostPairs skipped=$skippedPairs " +
        "gyroOffset=${"%.2f".format(planner.offsetNs / 1e6)}ms sync=${planner.syncText()}")

    /** GPU work on the ring must be complete. Idempotent. */
    override fun close() {
        if (closed) return
        closed = true
        try { thread?.join(3_000) } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        logStats("live stab done")
        planner.syncedOffsetNs()?.let {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putLong(lensKey, it).apply()
        }
        if (thread?.isAlive == true) { Log.w(TAG, "live stab tracker stuck; ring kept"); return }
        if (tracker != 0L) VfStabLive.trackerDestroy(tracker)
        for (e in ring) try { e.ref.close() } catch (_: Exception) {}
    }

    companion object {
        private const val TAG = "StabLive"
        private const val PREFS = "stab_live_sync"
        /** Ring buffers beyond the look-ahead: the frame being written + the three slots' warps still reading. */
        private const val RING_SPARE = 4
        private const val MIN_LOOKAHEAD = 6
        private const val MAX_RING_BYTES = 640L shl 20

        /**
         * Look-ahead for a take: one second, less when memory is short.
         * 0 = not enough memory to stabilize at all.
         */
        internal fun lookahead(fps: Int, frameBytes: Long, spareBytes: Long): Int {
            val room = (minOf(spareBytes * 2 / 5, MAX_RING_BYTES) / frameBytes.coerceAtLeast(1)).toInt() - RING_SPARE
            return minOf(fps, room).takeIf { it >= MIN_LOOKAHEAD } ?: 0
        }

        private fun frameBytes(w: Int, h: Int, full422: Boolean) = w.toLong() * h * (if (full422) 4 else 3)

        /** Null (logged) when this take cannot be stabilized live; the take then records unstabilized. */
        fun create(
            context: Context, take: StabSidecar.Take, lensKey: String, motion: MotionRecorder?,
            full422: Boolean, yStrideB: Int, uvStrideB: Int, spareBytes: Long, prepared: Ring?,
            eightBit: Boolean = false,
        ): StabLiveStage? {
            val h = take.header
            val ring = ArrayList<Entry>()
            var tracker = 0L
            var fresh: Ring? = null
            try {
                val lens = StabPlanner.lensFor(take) ?: error("no lens geometry")
                val bytes = frameBytes(h.encodeW, h.encodeH, full422)
                // The encoder may have settled on another size than the one prepared for.
                val ready = prepared?.takeIf { it.fits(h.encodeW, h.encodeH, h.fps, full422) }
                    ?: Ring(h.encodeW, h.encodeH, h.fps, full422, spareBytes).also { fresh = it }
                val look = ready.look
                check(look > 0) { "not enough memory (${spareBytes shr 20} MB spare)" }
                val rc = VfStabLive.initNative(
                    context.assets.open(VfVideoGrade.recordAsset("shaders/vf/vf_stablive.spv", false, eightBit)).use { it.readBytes() },
                    h.encodeW, h.encodeH, full422, eightBit)
                check(rc == VfVulkan.OK) { "GPU stage failed ($rc)" }
                tracker = VfStabLive.trackerCreate(h.encodeW, h.encodeH)
                check(motion != null || tracker != 0L) { "no gyro and no picture tracking" }
                for (b in ready.take()) ring.add(Entry(b))
                check(ring.size == look + RING_SPARE) { "ring allocation failed" }
                val offset = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getLong(lensKey, 0L)
                val planner = StabLive(StabLive.Config(
                    h.encodeW, h.encodeH, h.sensorH,
                    h.cropLeft.toDouble(), h.cropTop.toDouble(), h.cropW.toDouble(), h.cropH.toDouble(),
                    lens, look, gyroOffsetNs = offset, frameNs = 1e9 / h.fps))
                Log.i(TAG, "live stab on: ${h.encodeW}x${h.encodeH}@${h.fps} lookahead=$look ring=${ring.size} " +
                    "(${bytes * ring.size shr 20} MB) gyro=${motion != null} tracker=${tracker != 0L} " +
                    "lens=${if (lens.calibrated) "calibrated" else "pinhole"} offset=${offset / 1e6}ms")
                return StabLiveStage(context, lensKey, planner, motion, ring, h.encodeW, yStrideB, uvStrideB, tracker)
            } catch (e: Exception) {
                Log.w(TAG, "live stabilization unavailable: ${e.message}")
                for (r in ring) try { r.ref.close() } catch (_: Exception) {}
                if (tracker != 0L) VfStabLive.trackerDestroy(tracker)
                return null
            } finally {
                prepared?.close() // whatever was not taken
                fresh?.close()
            }
        }
    }

    /**
     * The ring's buffers, allocated on a thread of their own: ~130 ms for
     * 200 MB, which the take start spends on creating the encoder anyway.
     */
    class Ring(private val w: Int, private val h: Int, private val fps: Int, private val full422: Boolean, spareBytes: Long) : AutoCloseable {
        /** Frames of look-ahead this ring is for; 0 = not enough memory. */
        val look = lookahead(fps, frameBytes(w, h, full422), spareBytes)
        private val buffers = ArrayList<HardwareBufferRef>()
        @Volatile private var closed = false
        private val worker = Thread({
            try {
                for (i in 0 until if (look > 0) look + RING_SPARE else 0) {
                    if (closed) break
                    val b = (if (full422) VfEglImport.createLinearP210(w, h) else VfEglImport.createLinearP010(w, h)) ?: break
                    buffers.add(HardwareBufferRef(b))
                }
            } catch (e: Exception) {
                Log.w(TAG, "ring allocation: ${e.message}")
            }
        }, "StabLiveRing").apply { start() }

        fun fits(w: Int, h: Int, fps: Int, full422: Boolean) =
            w == this.w && h == this.h && fps == this.fps && full422 == this.full422

        /** Waits for the allocation and hands the buffers over (fewer than asked for = it failed). */
        fun take(): List<HardwareBufferRef> {
            worker.join()
            return ArrayList(buffers).also { buffers.clear() }
        }

        override fun close() {
            closed = true
            for (b in take()) try { b.close() } catch (_: Exception) {}
        }
    }
}
