// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs

/**
 * The vertical flick that pulls the look panel up from the capture controls and pushes it back.
 * In screen coordinates: the panel always slides over the edge where those controls sit.
 */
internal object LookPanelSwipe {
    const val DISTANCE_DP = 40
    const val MAX_DURATION_MS = 450L

    /** [dy] is positive downwards. True once the finger has clearly flicked [up] (or down). */
    fun matches(dx: Float, dy: Float, distance: Float, durationMs: Long, up: Boolean): Boolean {
        val travel = if (up) -dy else dy
        return durationMs <= MAX_DURATION_MS && travel >= distance && travel >= abs(dx) * 2f
    }
}

/** Finger drag on the picture to a tone value, upright for however the phone is held. */
internal object ToneDrag {
    /** Finger travel for the whole range from 0 to +1 or -1. */
    const val FULL_RANGE_DP = 200

    fun up(dx: Float, dy: Float, orientationDegrees: Int): Float = when (orientationDegrees) {
        90 -> -dx
        180 -> dy
        270 -> dx
        else -> -dy
    }

    /** New value in slider steps of 1 %, so the number under the finger and the slider agree. */
    fun value(start: Float, up: Float, fullRange: Float): Float =
        Math.round((start + up / fullRange).coerceIn(-1f, 1f) * 100f) / 100f
}
