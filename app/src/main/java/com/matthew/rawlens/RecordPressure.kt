// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Take back-pressure (camera thread only): how many camera frames wait for the recorder decides
 * how often the monitor and the focus/exposure overlays may use the GPU and CPU. A notification
 * banner or another app's GPU work then costs preview smoothness before it costs recorded frames.
 *
 * The monitor never stops: [Level.HEAVY] still shows every sixth frame, and it ends after
 * [HEAVY_MAX_MS] when the recorder never catches up (a take that is too slow on its own,
 * where a starved preview would not save the file anyway).
 */
internal class RecordPressure {
    enum class Level(val showEvery: Int) { NORMAL(1), LIGHT(2), HEAVY(6) }

    var level = Level.NORMAL
        private set
    /** Times the take left [Level.NORMAL]. */
    var episodes = 0
        private set
    private var calmSinceMs = NONE
    private var heavySinceMs = NONE
    /** HEAVY timed out: not again until the queue has been calm. */
    private var heavySpent = false

    /** [waiting] frames found in the reader at one camera callback (1 = keeping up). */
    fun onBacklog(waiting: Int, nowMs: Long) {
        if (level == Level.HEAVY && nowMs - heavySinceMs >= HEAVY_MAX_MS) {
            heavySpent = true
            level = Level.LIGHT
        }
        val wanted = when {
            waiting >= HEAVY_AT && !heavySpent -> Level.HEAVY
            waiting >= LIGHT_AT -> Level.LIGHT
            else -> Level.NORMAL
        }
        if (waiting >= CALM_BELOW) calmSinceMs = NONE
        else if (calmSinceMs == NONE) calmSinceMs = nowMs
        if (wanted > level) {
            if (level == Level.NORMAL) episodes++
            if (wanted == Level.HEAVY) heavySinceMs = nowMs
            level = wanted
        } else if (level != Level.NORMAL && calmSinceMs != NONE && nowMs - calmSinceMs >= CALM_MS) {
            // One step at a time, so the returning preview cannot refill the queue at once.
            level = if (level == Level.HEAVY) Level.LIGHT else Level.NORMAL
            calmSinceMs = nowMs
            if (level == Level.NORMAL) heavySpent = false
        }
    }

    fun reset() {
        level = Level.NORMAL
        episodes = 0
        calmSinceMs = NONE
        heavySinceMs = NONE
        heavySpent = false
    }

    companion object {
        const val LIGHT_AT = 3
        const val HEAVY_AT = 5
        private const val CALM_BELOW = 2
        const val CALM_MS = 1_000L
        const val HEAVY_MAX_MS = 7_000L
        private const val NONE = Long.MIN_VALUE

        const val READER_BASE = 8
        const val READER_DEEP = 12

        /**
         * Camera buffers for a take. Above 30 fps always [READER_DEEP] (the result lag spans more
         * frames). At 30 and below the four extra buffers only cover short stalls, so they are
         * taken only when they use at most a quarter of the memory the system can spare.
         */
        fun readerImages(fps: Int, frameBytes: Long, spareBytes: Long, lowRam: Boolean): Int = when {
            fps > 30 -> READER_DEEP
            lowRam -> READER_BASE
            (READER_DEEP - READER_BASE) * frameBytes * 4 <= spareBytes -> READER_DEEP
            else -> READER_BASE
        }

        /** Frames recorded in order after a stall; older ones are dropped. Two buffers stay free for the camera. */
        fun queueDepth(readerImages: Int): Int = readerImages - 2
    }
}
