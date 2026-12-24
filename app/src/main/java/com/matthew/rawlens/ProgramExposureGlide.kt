// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

/**
 * Moves the PROGRAM / shutter-priority / night total exposure to its target
 * without visible steps: a critically damped spring in EV, so brightness starts
 * and stops gently and equal EV distances look equal. The meter delivers a new
 * target only ~4 times a second; the spring keeps its speed across targets, so
 * the picture does not move in stairs.
 *
 * At rest it holds: a small error must be seen twice in a row on the same side
 * before the exposure moves, so noise, lamp flicker and a passing highlight do
 * not pump the brightness. Same idea as rawr's ExposureFilter (hysteresis,
 * critically damped); the constants are ours and not tuned on a phone yet.
 */
internal class ProgramExposureGlide {
    companion object {
        /** At rest, errors below this are ignored. */
        const val START_EV = 0.12
        /** At rest, errors from here on move at once, without a second reading. */
        const val IMMEDIATE_EV = 0.5
        /** Real light changes: the quick spring. */
        const val FAST_EV = 1.5
        const val STOP_EV = 0.02
        private const val STOP_EV_PER_SECOND = 0.1
        /** Spring rates (1/s): 90 % of the way in ~0.8 s / ~0.4 s. */
        private const val RATE = 5.0
        private const val FAST_RATE = 10.0
        private const val MAX_STEP_SECONDS = 0.1
        private val LN2 = ln(2.0)

        fun ev(ratio: Double): Double = ln(ratio) / LN2
    }

    /** False while the exposure rests. */
    var moving = false
        private set
    /** At rest, but the last reading asked for a change: read again soon. */
    val waiting: Boolean get() = !moving && pendingSide != 0
    private var fast = false
    private var evPerSecond = 0.0
    private var pendingSide = 0

    fun reset() {
        moving = false
        fast = false
        evPerSecond = 0.0
        pendingSide = 0
    }

    /** New meter reading. [force]: move even for a small error (the user changed a setting). */
    fun onTarget(current: Double, target: Double, urgent: Boolean, force: Boolean) {
        val error = ev(target / current)
        val size = abs(error)
        if (!moving) {
            val side = if (size < START_EV) 0 else if (error > 0.0) 1 else -1
            val confirmed = side != 0 && side == pendingSide
            pendingSide = side
            if (!(force || size >= IMMEDIATE_EV || confirmed)) return
            moving = true
            pendingSide = 0
        }
        // Latched until rest: slowing the spring in mid-flight would overshoot.
        if (urgent || size >= FAST_EV) fast = true
    }

    /** One step of [seconds]; returns the new exposure, never past [target]. */
    fun step(current: Double, target: Double, seconds: Double): Double {
        if (!moving) return current
        val dt = seconds.coerceIn(0.0, MAX_STEP_SECONDS)
        val rate = if (fast) FAST_RATE else RATE
        val offset = ev(current / target)
        val push = evPerSecond + rate * offset
        val decay = exp(-rate * dt)
        val next = (offset + push * dt) * decay
        evPerSecond = (evPerSecond - rate * push * dt) * decay
        if (next * offset <= 0.0) {
            reset()
            return target
        }
        if (abs(next) < STOP_EV && abs(evPerSecond) < STOP_EV_PER_SECOND) reset()
        return target * exp(next * LN2)
    }
}
