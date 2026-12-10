// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer

/**
 * Output buffers for encoded RAW frames, deep enough to ride out a stall of one
 * encode worker or of the storage, without keeping that memory.
 *
 * Slots live outside the Java heap and are sized for an incompressible frame, but
 * only pages a frame really wrote take memory (about 6-8 MB of 28 for CRAW Dense at
 * 12 MP). The most recently used slot is reused first, so a healthy take keeps
 * touching the same few. [floor] slots are always allowed, more only while all slots
 * together stay within the budget ([setBudget], from the phone's free memory), never
 * over [ceiling]. [trim] gives slots back that were not needed since the last call.
 *
 * The frame the committer waits for always gets a slot, one over the ceiling if need
 * be: the others are pinned behind it and cannot come back before it is written.
 */
internal class PayloadPool(
    private val floor: Int,
    private val ceiling: Int,
    private val create: () -> ByteBuffer?,
    private val destroy: (ByteBuffer) -> Unit,
) {
    private class Slot(val buffer: ByteBuffer) { var touched = 0L }

    private val lock = Object()
    private val all = ArrayList<Slot>()
    private val free = ArrayDeque<Slot>()
    private var budget = Long.MAX_VALUE
    private var frameBytes = 0L
    private var leastFree = 0
    private var closed = false

    /** Most slots in use at once, for the log. */
    @Volatile var peak = 0
        private set

    /** A cleared buffer, or null after [waitMs]. [isHead]: the committer is waiting for this very frame. */
    @Throws(InterruptedException::class)
    fun acquire(waitMs: Long, isHead: () -> Boolean): ByteBuffer? = synchronized(lock) {
        val deadline = System.nanoTime() + waitMs * 1_000_000L
        while (!closed) {
            val slot = free.removeLastOrNull() ?: grow(isHead())
            if (slot != null) {
                leastFree = minOf(leastFree, free.size)
                peak = maxOf(peak, all.size - free.size)
                slot.buffer.clear()
                return slot.buffer
            }
            val left = (deadline - System.nanoTime()) / 1_000_000L
            if (left <= 0) return null
            // Wake on a return; poll because the commit head moves on without one.
            lock.wait(minOf(left, HEAD_POLL_MS))
        }
        null
    }

    private fun grow(head: Boolean): Slot? {
        val allowed = when {
            all.size < floor -> true
            head -> all.size <= ceiling
            else -> all.size < ceiling && all.sumOf { it.touched } + frameBytes <= budget
        }
        if (!allowed) return null
        return create()?.let { Slot(it).also(all::add) }
    }

    /** [written]: bytes the encoder put into [buffer]; 0 when unknown (failed encode). */
    fun wrote(buffer: ByteBuffer, written: Int) = synchronized(lock) {
        val slot = all.firstOrNull { it.buffer === buffer } ?: return@synchronized
        slot.touched = maxOf(slot.touched, written.toLong())
        frameBytes = written.toLong()
    }

    fun release(buffer: ByteBuffer) = synchronized(lock) {
        val slot = all.firstOrNull { it.buffer === buffer } ?: return@synchronized
        if (slot in free) return@synchronized
        if (closed) drop(slot) else {
            free.addLast(slot)
            lock.notifyAll()
        }
    }

    /** Limit for the memory of all slots beyond [floor]; a lower one frees idle slots at once. */
    fun setBudget(bytes: Long) = synchronized(lock) {
        budget = bytes
        while (all.size > floor && all.sumOf { it.touched } > budget) drop(free.removeFirstOrNull() ?: break)
        leastFree = minOf(leastFree, free.size)
    }

    /** Frees slots that stayed idle since the previous call. */
    fun trim() = synchronized(lock) {
        repeat(minOf(leastFree, all.size - floor)) { drop(free.removeFirst()) }
        leastFree = free.size
    }

    /**
     * Frees every idle slot; one still in use is freed when it comes back. [abandon]
     * also frees those: only when no thread can touch a buffer any more.
     */
    fun close(abandon: Boolean) = synchronized(lock) {
        closed = true
        while (free.isNotEmpty()) drop(free.removeFirst())
        if (abandon) while (all.isNotEmpty()) drop(all.last())
        lock.notifyAll()
    }

    val slots: Int get() = synchronized(lock) { all.size }
    val memoryBytes: Long get() = synchronized(lock) { all.sumOf { it.touched } }

    private fun drop(slot: Slot) {
        all.remove(slot)
        destroy(slot.buffer)
    }

    companion object {
        private const val HEAD_POLL_MS = 20L
        private const val MAX_BUDGET = 256L shl 20

        /**
         * Memory for a stall: a third of what is free above twice Android's low-memory
         * mark, at most 256 MB (about a second of 12 MP 30 fps), none when memory is low.
         */
        fun budgetFor(available: Long, threshold: Long, low: Boolean): Long =
            if (low) 0L else ((available - 2 * threshold) / 3).coerceIn(0L, MAX_BUDGET)

        /** Slots are address space first: a 32-bit process has little, a 64-bit one plenty. */
        fun ceilingFor(workers: Int, is64Bit: Boolean): Int = if (is64Bit) workers + 24 else workers + 3
    }
}
