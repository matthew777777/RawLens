// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Encoded Video stabilization: off, while recording, or as a pass after the take.
 *
 * For the [afterTake] modes the gyro sidecar is recorded with the take; the
 * Vulkan warp pass runs on the stop path and the staged original is kept
 * or deleted per the mode. Persisted by name (see `KEY_VIDEO_STAB_OUTPUT`);
 * unknown/blank heals to [OG_ONLY] so an upgrade never deletes originals.
 */
enum class StabOutputMode(
    /** Short settings label. */
    val label: String,
) {
    /** No stabilization: original file only, no gyro recorded. */
    OG_ONLY("Off"),

    /** Stabilized while recording: one file, ready at stop, any codec ([StabLive]). */
    LIVE("Live"),

    /** Stabilized MP4 only: the staged original is deleted after a verified warp. */
    STABILIZED_ONLY("After the take, stabilized only"),

    /** Both MP4s: original plus the stabilized re-encode. */
    BOTH("After the take, both files");

    /** Next mode in settings cycle order. */
    fun next(): StabOutputMode {
        val entries = entries
        return entries[(entries.indexOf(this) + 1) % entries.size]
    }

    /** A second pass over the finished file. */
    val afterTake: Boolean get() = this == STABILIZED_ONLY || this == BOTH

    companion object {
        /** Parses a persisted mode name; unknown/blank heals to [OG_ONLY]. */
        fun fromName(name: String?): StabOutputMode =
            try {
                if (name.isNullOrBlank()) OG_ONLY else valueOf(name)
            } catch (_: IllegalArgumentException) {
                OG_ONLY
            }
    }
}
