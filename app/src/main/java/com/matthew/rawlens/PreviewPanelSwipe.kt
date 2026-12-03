// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs

/** Deliberate vertical gestures, interpreted in the orientation the user is holding. */
internal object PreviewPanelSwipe {
    enum class Action { QUICK_CONTROLS, SETTINGS }

    /** Travel a panel swipe needs. Small drifts while aiming or using a ruler must not open a panel. */
    const val MIN_DISTANCE_DP = 96

    /** A panel swipe is a quick flick; a slow drag is someone adjusting something, not asking for a panel. */
    const val MAX_DURATION_MS = 450L

    /** Starts this close to a floating control (ruler, histogram) never count as a panel swipe. */
    const val CONTROL_MARGIN_DP = 32

    fun classify(
        dx: Float, dy: Float, minimumDistance: Float, orientationDegrees: Int = 0, durationMs: Long = 0L
    ): Action? {
        if (durationMs > MAX_DURATION_MS) return null
        val (horizontal, vertical) = when ((orientationDegrees % 360 + 360) % 360) {
            90 -> -dy to dx
            180 -> -dx to -dy
            270 -> dy to -dx
            else -> dx to dy
        }
        if (abs(vertical) < minimumDistance || abs(vertical) < abs(horizontal) * 2f) return null
        return if (vertical < 0f) Action.QUICK_CONTROLS else Action.SETTINGS
    }
}
