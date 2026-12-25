// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.Image
import java.io.File
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/** The entry points of RawLens's own CRAW encoder (`rawLensCraw`) that this app needs; the names are fixed by its JNI. */
internal object CrawWriter {
    const val CODEC_LIVE = 3
    val available: Boolean by lazy { runCatching { System.loadLibrary("rawLensCraw") }.isSuccess }

    external fun payloadMap(bytes: Int): ByteBuffer?
    external fun payloadUnmap(buffer: ByteBuffer)
    external fun containerOpen(path: String, metadataJson: String): Long
    external fun containerEncodeFrame(src: ByteBuffer, srcOffset: Int, size: Int, w: Int, h: Int, stride: Int, cropTop: Int, cropHeight: Int,
        bin: Boolean, binRgb: Boolean, cfa: Int, bitDepth: Int, codec: Int, dst: ByteBuffer, dstOffset: Int, dstCapacity: Int, noise: DoubleArray?): Int
    external fun containerWriteFrame(handle: Long, payload: ByteBuffer, payloadOffset: Int, payloadBytes: Int, timestampNs: Long, frameJson: String): Int
    external fun containerClose(handle: Long): Int
}

/**
 * Records camera frames the way RawLens does: three threads compress them without loss (CRAW Live), one writes them to
 * storage in order. A frame is given back to the camera once it is compressed. When the phone is too slow the camera runs out
 * of buffers and loses frames, which the sensor's clock shows. [offer] on one thread only.
 */
internal class ModeRecord(private val file: File, private val width: Int, private val height: Int, private val stride: Int, private val cfa: Int,
                          private val bits: Int, /** Frames that may wait or be compressed at once. */ private val hold: Int) {
    class Report(val saved: Int, val bytes: Long, val encodeMs: Double, val writeMs: Double, val longestWriteMs: Double, /** Times the camera had to wait. */ val waits: Int,
                 val closeMs: Long, /** The finished file lists every saved frame. */ val whole: Boolean, val error: String?) {
        fun text(frames: Int): String = "%d of %d frames saved, %.1f GB, %.0f MB per frame, compressing %.0f ms, writing %.0f ms (longest %.0f ms), camera kept waiting %d times, closing the file %d ms".format(
            Locale.US, saved, frames, bytes / 1e9, bytes / 1e6 / saved.coerceAtLeast(1), encodeMs, writeMs, longestWriteMs, waits, closeMs) +
            (if (whole) "" else ", FILE NOT WHOLE") + (error?.let { "; $it" } ?: "")
    }

    private class Job(val seq: Int, val image: Image?)
    private class Done(val seq: Int, val payload: ByteBuffer?, val bytes: Int, val at: Long)

    private val bound = CrawFormat.payloadBound(width, height)
    private val free = Semaphore(hold)
    private val jobs = LinkedBlockingQueue<Job>()
    private val done = LinkedBlockingQueue<Done>()
    private val payloads = LinkedBlockingQueue<ByteBuffer>()
    private val failure = AtomicReference<String>()
    private val encoded = AtomicInteger(); private val encodeNs = AtomicLong()
    private val handle: Long
    private var saved = 0; private var bytes = 0L; private var writeNs = 0L; private var longestNs = 0L
    private var next = 0; private var waits = 0
    private var report: Report? = null

    init {
        check(CrawWriter.available) { "the encoder did not load" }
        file.delete()
        handle = CrawWriter.containerOpen(file.path, "{}")
        check(handle != 0L) { "the test file could not be opened" }
        repeat(WORKERS + 3) { CrawWriter.payloadMap(bound)?.let(payloads::put) }
        if (payloads.size <= WORKERS) failure.set("not enough memory for the encoder")
    }

    private val workers = List(WORKERS) { n -> Thread({ encodeLoop() }, "mode-record-$n").apply { start() } }
    private val writer = Thread({ writeLoop() }, "mode-record-write").apply { start() }

    /** Takes over [image], then waits until there is room for one more. False = recording broke. */
    fun offer(image: Image, stopped: () -> Boolean): Boolean {
        // Room was made by the call before this one, or by the start.
        if (!free.tryAcquire()) { image.close(); failure.compareAndSet(null, "no room for a frame"); return false }
        jobs.put(Job(next++, image))
        if (free.availablePermits() == 0) {
            waits++
            while (free.availablePermits() == 0 && !stopped()) Thread.sleep(1)
        }
        return failure.get() == null
    }

    private fun encodeLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        while (true) {
            // The payload first: the oldest frame always has one, so the writer never waits for a frame that cannot start.
            val payload = if (failure.get() == null) payloads.poll(100, TimeUnit.MILLISECONDS) ?: continue else null
            val job = jobs.take()
            val image = job.image
            if (image == null) { jobs.put(job); payload?.let(payloads::put); return }
            var n = -1; val at = image.timestamp
            try {
                if (payload != null && failure.get() == null) {
                    val from = System.nanoTime()
                    val src = image.planes[0].buffer
                    n = CrawWriter.containerEncodeFrame(src, 0, src.capacity(), width, height, stride, 0, height, false, false, cfa, bits,
                        CrawWriter.CODEC_LIVE, payload, 0, payload.capacity(), null)
                    if (n > 0) { encodeNs.addAndGet(System.nanoTime() - from); encoded.incrementAndGet() } else failure.compareAndSet(null, "the encoder failed, code $n")
                }
            } catch (e: RuntimeException) {
                failure.compareAndSet(null, "the encoder failed: $e")
            } finally {
                image.close(); free.release()
                done.put(Done(job.seq, payload, n, at))
            }
        }
    }

    private fun writeLoop() {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY)
        val waiting = InOrder<Done>()
        while (true) {
            val one = done.take()
            if (one.seq < 0) return
            for (d in waiting.add(one.seq, one)) {
                if (d.bytes > 0 && d.payload != null && failure.get() == null) {
                    val from = System.nanoTime()
                    val code = CrawWriter.containerWriteFrame(handle, d.payload, 0, d.bytes, d.at, "{}")
                    val took = System.nanoTime() - from
                    if (code > 0) { saved++; bytes += d.bytes; writeNs += took; longestNs = maxOf(longestNs, took) } else failure.compareAndSet(null, "writing failed, code $code")
                }
                d.payload?.let(payloads::put)
            }
        }
    }

    /** Waits for the frames still inside. Must come before the camera's reader is closed. Safe to call twice. */
    @Synchronized fun finish(): Report = report ?: run {
        jobs.put(Job(-1, null))
        workers.forEach { it.join() }
        done.put(Done(-1, null, 0, 0))
        writer.join()
        val from = System.nanoTime()
        if (CrawWriter.containerClose(handle) != 0) failure.compareAndSet(null, "the file could not be closed")
        val closeMs = (System.nanoTime() - from) / 1_000_000
        while (true) CrawWriter.payloadUnmap(payloads.poll() ?: break)
        val n = encoded.get().coerceAtLeast(1)
        Report(saved, bytes, encodeNs.get() / 1e6 / n, writeNs / 1e6 / saved.coerceAtLeast(1), longestNs / 1e6, waits, closeMs,
            saved > 0 && CrawFormat.closedFrameCount(file) == saved, failure.get()).also { report = it }
    }

    /** Pure: hands things out in the order of their numbers, from 0, whatever order they come in. */
    class InOrder<T> {
        private val early = HashMap<Int, T>(); private var next = 0
        fun add(seq: Int, item: T): List<T> { early[seq] = item; return generateSequence { early.remove(next)?.also { next++ } }.toList() }
    }

    companion object {
        const val WORKERS = 3
        const val SECONDS = 20
        private const val SPARE = 2_000_000_000L

        /** Pure: how long [free] bytes last when nothing can be compressed; 0 = too short to say anything. */
        fun seconds(free: Long, width: Int, height: Int, fps: Int): Int =
            ((free - SPARE) / (width * 2L * height * fps)).coerceIn(0, SECONDS.toLong()).toInt().takeIf { it >= 5 } ?: 0

        /** Pure: the slowest [part] seconds of a recording: storage and heat slow a phone down later on. */
        fun slowest(stamps: List<Long>, target: Int, part: Int = 5): ModeVideo.Rate? =
            stamps.distinct().sorted().chunked(target * part).filter { it.size == target * part }.map { ModeVideo.rate(it, target) }.minByOrNull { it.fps }
    }
}
