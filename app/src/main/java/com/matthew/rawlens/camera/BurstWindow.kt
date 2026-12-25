// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Sends the frames of one forward merge burst a few at a time, so that a second tap can end the burst
 * early: frames not sent yet are left out, frames already sent are waited for, nothing is aborted.
 * The idea and the numbers are RawLUX's `LuxBurstWindow` (koboltzz/RawLUX R2.0, GPL-3.0-or-later).
 * Camera thread only.
 *
 * [pipelined] false = this phone takes one still at a time.
 */
internal class BurstWindow(val planned: Int, private val pipelined: Boolean) {
    private var submitted = 0
    private var started = 0
    private var resolved = 0
    private var arrived = 0
    var interrupted = false
        private set

    /** Every frame sent is in or lost, and the burst is complete or was ended with enough frames to merge. */
    val canFinish: Boolean
        get() = resolved == submitted && (submitted == planned || (interrupted && arrived >= MIN_FRAMES))

    fun interrupt() { interrupted = true }

    /** The sensor began frame [number], counted from 1. */
    fun onStarted(number: Int) { if (number in 1..submitted) started = maxOf(started, number) }

    /** One sent frame is paired ([ok]) or will never come. */
    fun onResolved(ok: Boolean) {
        if (resolved >= submitted) return
        resolved++
        if (ok) arrived++
    }

    /** Frames to send now (0-based), already counted as sent; empty = wait. */
    fun next(): IntRange {
        val idle = resolved == submitted
        val count = when {
            canFinish || submitted >= planned -> 0
            submitted == 0 -> if (!pipelined) 1 else if (interrupted) MIN_FRAMES else LEAD
            !pipelined || interrupted -> if (idle) 1 else 0
            submitted - resolved >= MAX_OUTSTANDING -> 0
            // A frame can be paired before its start is reported.
            submitted - maxOf(started, resolved) < LEAD -> 1
            else -> 0
        }
        if (count == 0) return IntRange.EMPTY
        val first = submitted
        submitted = minOf(planned, first + count)
        return first until submitted
    }

    companion object {
        /** Frames sent ahead of the sensor, so that it never runs dry. */
        const val LEAD = 5
        const val MAX_OUTSTANDING = 2 * LEAD
        const val MIN_FRAMES = 2
        /** Longer exposures are taken from a tripod, where every frame is wanted. */
        const val MAX_EXPOSURE_NANOS = 62_500_000L
    }
}
