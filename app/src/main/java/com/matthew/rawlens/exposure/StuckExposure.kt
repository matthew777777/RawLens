// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Finds a phone whose own exposure says it is ready but never moves: on a vivo X100 Ultra every photo beside RAW alone came out
 * white at one fixed value (RawLens Probe, 2026-12-26). Judged by the picture: almost white or almost black in several looks in a
 * row while the exposure has kept one value and clearly had room to go. A change ends the watch once the phone also says it is done:
 * a vivo X300 with the 50 MP permission went to 66 us at ISO 50 in a dim room and searched there for good (2026-12-26).
 * Camera thread only.
 */
internal class StuckExposure {
    private var watching = false
    private var moved = false
    private var pair: SensorExposure? = null
    private var sinceMs = 0L
    private var lookedMs = 0L
    private var bad = 0

    fun start(on: Boolean) { watching = on; moved = false; again() }

    /** The exposure is held or set by someone else for now: that says nothing. */
    fun again() { pair = null; bad = 0 }

    /** [searching]: the phone says its exposure is not settled yet. */
    fun onResult(iso: Int, nanos: Long, nowMs: Long, searching: Boolean = false) {
        if (!watching || iso <= 0 || nanos <= 0L) return
        val now = SensorExposure(iso, nanos)
        if (pair != null && pair != now) { moved = true; again() }
        if (moved && !searching) { watching = false; return }
        if (pair == null) { pair = now; sinceMs = nowMs; lookedMs = nowMs }
    }

    /** Time for a look at the picture? Seldom while it looks normal. */
    fun due(nowMs: Long): Boolean = watching && pair != null && nowMs - sinceMs >= SETTLE_MS &&
        nowMs - lookedMs >= (if (bad > 0) AGAIN_MS else CALM_MS)

    fun looking(nowMs: Long) { lookedMs = nowMs }

    /** One look: [clipped] share of the picture at white, [mean] level 0..1, taken at [iso] / [nanos]. True: the exposure is stuck. */
    fun onLook(clipped: Float, mean: Float, iso: Int, nanos: Long, lowestIso: Int): Boolean {
        if (!watching || pair != SensorExposure(iso, nanos)) return false
        bad = if (extreme(clipped, mean, iso, nanos, lowestIso)) bad + 1 else 0
        if (bad < LOOKS) return false
        watching = false
        return true
    }

    companion object {
        const val SETTLE_MS = 1000L
        const val AGAIN_MS = 300L
        const val CALM_MS = 1000L
        const val LOOKS = 3

        /** Pure: a picture no working exposure would leave like this. */
        fun extreme(clipped: Float, mean: Float, iso: Int, nanos: Long, lowestIso: Int): Boolean {
            val gain = iso.toDouble() / lowestIso.coerceAtLeast(1)
            // The sun itself can be white at the shortest exposure; a room or a lamp from close by is not.
            val canDarken = nanos * gain >= 1_000_000.0
            // In the dark or under a finger a working exposure goes long; only a short one can be stuck.
            val canBrighten = nanos * gain <= 10_000_000.0
            return clipped >= 0.9f && canDarken || mean < 0.01f && canBrighten
        }
    }
}
