// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Decides which camera frame becomes the first one of the file. Right after the
 * record tap the phone is busy (screen change, encoder, first use of every GPU
 * buffer) and the camera itself skips frames, so the opening of a take used to
 * stutter. The first frames run through the recorder without being kept, and the
 * file starts with the first frame after [STEADY] even gaps, or after [MAX_WAIT_NS]
 * in any case. Camera thread only.
 */
internal class RecordWarmStart(fps: Int) {
    private val frameNs = 1_000_000_000L / fps.coerceAtLeast(1)
    private var firstTs = NONE
    private var lastTs = NONE
    private var steady = 0

    var done = false
        private set
    /** Frames used up before the file started. */
    var skipped = 0
        private set

    /** True when the frame captured at [ts] must not enter the file. [durationNs] = its own frame time (0 = unknown). */
    fun hold(ts: Long, durationNs: Long): Boolean {
        if (done) return false
        if (firstTs == NONE) firstTs = ts
        else {
            // In low light the camera may run slower than asked: even is even at its own pace.
            val period = maxOf(frameNs, durationNs)
            steady = if (ts - lastTs <= period * 3 / 2) steady + 1 else 0
        }
        lastTs = ts
        done = steady >= STEADY || ts - firstTs >= MAX_WAIT_NS
        if (!done) skipped++
        return !done
    }

    companion object {
        const val STEADY = 5
        const val MAX_WAIT_NS = 700_000_000L
        private const val NONE = Long.MIN_VALUE
    }
}
