// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Live preview under long shutters. A repeating request at a multi-second exposure queues several such
 * frames in the HAL, and they drain one exposure at a time even after the request changed. Field log
 * Pixel 8 Pro 2026-12-17: the shutter-priority dial reached the sensor maximum, the preview then
 * delivered one frame per ~12 s, and the RAW watchdog (which looked at the last 40 us result) restarted
 * the slow stream over and over; leaving the mode did not help until the app was reopened.
 */
internal object LongPreviewExposure {
    /** Longest shutter a shutter-priority preview runs at; the still keeps the full one. */
    const val CAP_NANOS = 100_000_000L
    /** Queued frames at least this long are worth discarding when the exposure gets shorter. */
    const val FLUSH_MIN_NANOS = 500_000_000L
    private const val STALE_MIN_MS = 3_000L
    private const val STALE_MARGIN_MS = 2_000L

    /** Time without a RAW image that means "stalled"; [exposures] = every exposure still possibly in flight. */
    fun staleAfterMs(vararg exposures: Long): Long =
        maxOf(STALE_MIN_MS, (exposures.maxOrNull() ?: 0L) / 1_000_000L + STALE_MARGIN_MS)

    /** True when frames of [pendingNanos] in the HAL would hold back a preview that now runs at [nextNanos]. */
    fun mustFlush(pendingNanos: Long, nextNanos: Long): Boolean =
        pendingNanos >= FLUSH_MIN_NANOS && nextNanos <= pendingNanos / 4
}
