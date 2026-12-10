// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

/**
 * Live develop brightness for the watch-ready Encoded Video profiles.
 *
 * The camera's own AE exposes for highlights: a shop with ceiling lamps came
 * out 2.4 EV under middle grey (2026-12-10). The photo viewfinder hides that
 * with the scene meter ([AdaptiveDevelopmentExposure]); the take did not, so
 * the file was far darker than the framing. This runs the same meter during a
 * take.
 *
 * The state is the SCENE's target, not the frame's gain: `scene = develop EV -
 * capture EV100`. Each frame then gets `scene + its own EV100`, so a step of
 * the camera's AE cancels out in the frame it happens and only real scene
 * changes move the picture, eased over [EASE_MS]. Camera thread only.
 */
internal class VideoAutoBrightness {
    private var target = Double.NaN
    private var scene = Double.NaN
    private var lastEv100 = 0.0
    private var gate = Double.NaN
    private var lastFrameNs = Long.MIN_VALUE
    private var lastMeterNs = Long.MIN_VALUE

    /** True when the frame at [tsNs] should be metered ([METER_INTERVAL_NS] cadence; a [frozen] take meters once). */
    fun meterDue(tsNs: Long, frozen: Boolean): Boolean =
        target.isNaN() || (!frozen && tsNs - lastMeterNs >= METER_INTERVAL_NS)

    /** One reading: the develop EV the scene meter wants for a frame captured at [ev100]. */
    fun onReading(tsNs: Long, developEv: Double, ev100: Double?) {
        if (!developEv.isFinite()) return
        lastMeterNs = tsNs
        val reading = developEv - (ev100 ?: lastEv100)
        target = if (target.isNaN() || abs(reading - target) > DEADBAND_EV) reading else target
        if (scene.isNaN()) scene = target
    }

    /** Develop EV for the frame at [tsNs]. [active] false (manual exposure) eases to 0 = as shot. */
    fun step(tsNs: Long, ev100: Double?, active: Boolean, minEv: Double, maxEv: Double): Float {
        if (ev100 != null && ev100.isFinite()) lastEv100 = ev100
        val dtMs = if (lastFrameNs == Long.MIN_VALUE) 0.0 else ((tsNs - lastFrameNs) / 1e6).coerceIn(0.0, 1000.0)
        lastFrameNs = tsNs
        val alpha = 1.0 - exp(-dtMs / EASE_MS)
        val goal = if (active) 1.0 else 0.0
        gate = if (gate.isNaN()) goal else gate + (goal - gate) * alpha
        if (scene.isNaN()) return 0f
        scene += (target - scene) * alpha
        return ((scene + lastEv100).coerceIn(minEv, maxEv) * gate).toFloat()
    }

    companion object {
        /** Adaptation time of the picture; close to the pace of a camera's own video AE. */
        const val EASE_MS = 600.0
        const val METER_INTERVAL_NS = 250_000_000L
        /** Meter noise on an unchanged scene; smaller moves keep the current target. */
        const val DEADBAND_EV = 0.1
        /** A take's shutter is bound to its frame rate, so it may be lifted like shutter priority stills. */
        val MAX_LIFT_EV = ln(DigitalGain.MAX_FACTOR.toDouble()) / ln(2.0)
    }
}
