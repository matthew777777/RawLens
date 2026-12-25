// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Decides when to say "hold steady" on a long lens. The gyroscope shows that the phone shakes, not that a photo is
 * blurred, so it takes three readings in a row, and after a hint the hand must calm down first. After RawLUX R2.0.
 */
internal class ShakeHint {
    private var hits = 0
    private var calm = 0
    private var ready = true
    private var nextMs = 0L
    private var lastMs = -1L

    fun reset() { hits = 0; calm = 0; lastMs = -1L }

    fun due(nowMs: Long) = lastMs < 0 || nowMs - lastMs >= EVERY_MS

    /** One reading; true: show the hint now. */
    fun show(nowMs: Long, risk: Boolean): Boolean {
        if (lastMs >= 0 && nowMs - lastMs > 4 * EVERY_MS) { hits = 0; calm = 0 }
        lastMs = nowMs
        if (!risk) {
            hits = 0
            if (++calm >= 3) ready = true
            return false
        }
        calm = 0
        if (++hits < 3 || !ready || nowMs < nextMs) return false
        ready = false
        nextMs = nowMs + PAUSE_MS
        return true
    }

    companion object {
        const val PREF = "tele_shake_hint"
        const val EVERY_MS = 160L
        const val PAUSE_MS = 7_000L

        /**
         * Would the shake smear this photo? [focalMm] full-frame focal length with digital zoom, [jitter] in rad/s
         * without the steady part of a pan. The limit is 0.7 % of the picture's width while the lens is stabilized, which
         * takes out most of it, and half of that without.
         */
        fun risk(focalMm: Float, exposureNanos: Long, jitter: Float, stabilized: Boolean): Boolean {
            if (!focalMm.isFinite() || focalMm < SteadyView.MIN_FOCAL_MM || !jitter.isFinite() || jitter < 0.05f) return false
            val seconds = exposureNanos * 1e-9
            if (seconds < 1 / 60.0 || seconds * focalMm < 1.5) return false
            return seconds * focalMm / 36 * jitter >= if (stabilized) 0.0072 else 0.0036
        }
    }
}
