// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.util.concurrent.atomic.AtomicInteger

/**
 * Cancels the camera's queued and running merges, after RawLUX R2.0's queue cancel (koboltzz/RawLUX,
 * GPL-3.0-or-later). A waiting merge never starts; a running LK-R merge stops between two tiles, so the
 * GPU finishes the work it has. A merge that is already being saved is finished: no half photo is left.
 */
internal object MergeCancel {
    class Cancelled : RuntimeException("merge cancelled")

    private val round = AtomicInteger()
    private val open = AtomicInteger()
    private val running = AtomicInteger()
    private val mine = ThreadLocal<Int>()

    /** Merges queued or running now. */
    val count: Int get() = open.get()

    /** Job for a merge queued now; [make] gets the owner and the work to run in its place. */
    fun <T> job(owner: AutoCloseable, work: () -> Unit, make: (AutoCloseable, () -> Unit) -> T): T {
        val ticket = round.get()
        open.incrementAndGet()
        return make(AutoCloseable { try { owner.close() } finally { open.decrementAndGet() } }) {
            mine.set(ticket)
            running.incrementAndGet()
            try { work() } finally { running.decrementAndGet(); mine.remove() }
        }
    }

    /** Throws [Cancelled] on a job's thread when its merge was cancelled; elsewhere it does nothing. */
    fun check() {
        val ticket = mine.get() ?: return
        if (ticket != round.get()) throw Cancelled()
    }

    /** [stopRunning] is called when a merge may be at work right now. */
    fun cancelAll(stopRunning: () -> Unit) {
        round.incrementAndGet()
        if (running.get() > 0) stopRunning()
    }
}
