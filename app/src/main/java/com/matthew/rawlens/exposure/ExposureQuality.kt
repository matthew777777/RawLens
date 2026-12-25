// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Picks the PROGRAM shutter / ISO (and up to one stop less light) that keeps the
 * most picture information. One score covers noise, motion blur, clipping and
 * the number of merged frames, so there are no weights between them to tune:
 *
 *   information = mean over pixels of 1/2 log2(1 + SNR^2)      (clipped pixel = 0)
 *   SNR^2       = (blur x)^2 / ((a x + b) / frames + (x / [VISIBLE_SNR])^2)
 *
 *  - a, b: OUR noise fit of the live RAW ([RawSceneNoise]) at one ISO; a follows
 *    the ISO, b follows ISO^2 + [NOISE_KNEE_ISO]^2 (read noise plus a constant
 *    converter part). The same curve is used up and down, so the answer does not
 *    depend on the ISO the fit was made at.
 *  - a clipped pixel hides how far over it is; less light is taken to recover the
 *    share an exponential tail of mean [CLIPPED_TAIL_EV] has within it. The
 *    offset is counted from the grey target, not from the metered frame: judged
 *    from the frame, a sky that stays white after darkening made the choice jump
 *    back and forth.
 *  - the last offset is kept until another is better by [SWITCH_GAIN] bits.
 *    A closed-loop simulation (Python, 180 cases, 10 % noise-fit jitter) hunted
 *    without these three rules and did not with them.
 *  - blur: contrast a box blur of the smear length leaves in the finest detail
 *    we want to hold, sin(pi u) / (pi u) with u = v t / (2 B); B is the blur
 *    budget the night mode uses. Limited by read noise alone the best shutter
 *    is then exactly Night Sight's t = B / v (Liba 2019, Eq. 6); limited by
 *    shot noise it is 0.74 of that.
 *  - hand shake is part of the measured motion, so the longest shutter is the lens's own
 *    limit ([ExposureBalanceLimits.darkShutterNanos]), not the one shake already shortened:
 *    counting shake twice cost up to 1.5 EV of light per frame (log 2026-12-25).
 *  - under a 50 / 60 Hz lamp only whole lamp periods are compared. Rounding afterwards turned
 *    a 19 ms answer into 10 ms at twice the ISO.
 *  - [VISIBLE_SNR]: past ISO 12232's "excellent" ratio more light stops
 *    helping. That is what lets a burst (or bright light) buy a faster shutter.
 *
 * Half of the score is the frame, half the metered subject, as the night motion
 * meter weighs faces. Our own formulation, not a port; phone untested.
 */
internal object ExposureQuality {
    const val VISIBLE_SNR = 40.0
    /** Most light given up for highlights (rawr's headroom limit); the develop meter puts the brightness back. */
    const val MAX_PROTECTION_EV = 1.0
    private const val PROTECTION_STEPS = 6
    /** Mean overshoot of clipped pixels (EV); an assumption, not measured. */
    private const val CLIPPED_TAIL_EV = 2.0
    /** ISO where converter noise equals read noise; an assumption, not measured per sensor. */
    private const val NOISE_KNEE_ISO = 400.0
    private const val SWITCH_GAIN = 0.05
    private const val SHUTTER_STEP_EV = 0.25
    private const val LEVELS = 32
    /** Within the meter's top bin of 256. */
    private const val CLIPPED = 1.0 - 1.0 / 256
    private val LN2 = ln(2.0)

    /** variance = a x + b of normalised RAW at [iso]. */
    class Noise(val a: Double, val b: Double, val iso: Int)

    data class Conditions(
        val noise: Noise,
        /** Expected motion (rad/s); null = not measured, the shutter stays on the handheld curve. */
        val radPerSec: Double?,
        /** Blur budget B of this lens (rad). */
        val blurBudget: Double,
        /** Frames the next press merges (1 = single). */
        val frames: Int,
        /** The develop meter sets the photo's brightness, so the sensor may take less light. */
        val mayProtect: Boolean,
        val flickerPeriodNanos: Long = 0L,
    )

    class Plan(
        /** 0..-[MAX_PROTECTION_EV]: offset to the metered total exposure. */
        val offsetEv: Double,
        /** Longest shutter worth using; null = no opinion. */
        val shutterNanos: Long?,
    )

    /** Histogram condensed to a few levels (value 0..1, share of the pixels). */
    private class Levels(val x: DoubleArray, val share: DoubleArray, val count: Int)

    private fun condense(bins: Array<IntArray>?): Levels? {
        if (bins == null || bins.size < 3) return null
        val n = min(bins[1].size, bins[2].size)
        val sum = DoubleArray(LEVELS)
        val weight = DoubleArray(LEVELS)
        var total = 0.0
        for (b in 0 until n) {
            val c = (bins[1][b] + bins[2][b]).toDouble()
            if (c <= 0.0) continue
            val x = (b + 0.5) / n
            // Even steps in EV below white; the top bin (clipped) stays on its own.
            val k = if (b == n - 1) LEVELS - 1
                else (LEVELS - 2 + ln(x) / LN2 * (LEVELS - 2) / 9.0).toInt().coerceIn(0, LEVELS - 2)
            sum[k] += x * c
            weight[k] += c
            total += c
        }
        if (total <= 0.0) return null
        val x = DoubleArray(LEVELS)
        val share = DoubleArray(LEVELS)
        var count = 0
        for (k in 0 until LEVELS) if (weight[k] > 0.0) {
            x[count] = sum[k] / weight[k]
            share[count++] = weight[k] / total
        }
        return Levels(x, share, count)
    }

    /** Contrast left in detail of the wanted size after moving [radPerSec] x [seconds]. */
    fun blurContrast(radPerSec: Double, seconds: Double, blurBudget: Double): Double {
        val u = radPerSec * seconds / (2.0 * blurBudget)
        if (u < 1e-6) return 1.0
        if (u >= 1.0) return 0.0
        return sin(PI * u) / (PI * u)
    }

    private fun information(
        l: Levels, scale: Double, offsetEv: Double, iso: Double, contrast: Double, c: Conditions
    ): Double {
        val metered = c.noise.iso.toDouble()
        val knee = NOISE_KNEE_ISO * NOISE_KNEE_ISO
        val a = c.noise.a * iso / metered / c.frames
        val b = c.noise.b * (iso * iso + knee) / (metered * metered + knee) / c.frames
        var sum = 0.0
        for (i in 0 until l.count) {
            var x = l.x[i] * scale
            var share = l.share[i]
            if (l.x[i] >= CLIPPED) {
                if (offsetEv >= 0.0) continue
                share *= 1.0 - exp(offsetEv / CLIPPED_TAIL_EV)
                x = 1.0
            } else if (x >= CLIPPED) continue
            val floor = x / VISIBLE_SNR
            val variance = a * x + b + floor * floor
            if (variance <= 0.0) continue
            val signal = contrast * x
            sum += share * 0.5 * ln(1.0 + signal * signal / variance) / LN2
        }
        return sum
    }

    /**
     * [frame] / [subject]: canonical R/Gr/Gb/B histograms of a RAW frame taken at
     * [frameTotal] (ISO x ns). [targetTotal]: what the grey meter wants.
     * [fixedShutterNanos] > 0: the shutter is the user's, only the light may change.
     * Null without usable data.
     */
    fun plan(
        frame: Array<IntArray>, subject: Array<IntArray>?, frameTotal: Double, targetTotal: Double,
        limits: ExposureBalanceLimits, conditions: Conditions, fixedShutterNanos: Long = 0L,
        /** Offset of the previous plan; kept unless another is clearly better. */
        heldOffsetEv: Double? = null,
    ): Plan? {
        if (!(frameTotal > 0.0) || !(targetTotal > 0.0) || conditions.frames < 1 || conditions.noise.iso <= 0 ||
            !(conditions.noise.a + conditions.noise.b > 0.0) || !(conditions.blurBudget > 0.0)) return null
        val whole = condense(frame) ?: return null
        val part = condense(subject) ?: whole
        val speed = conditions.radPerSec
        // Measured motion already holds the hand shake; without it the shake limit is all we have.
        val ceiling = if (speed == null) limits.shutterMaxNanos else maxOf(limits.shutterMaxNanos, limits.darkShutterNanos)
        var best = Double.NEGATIVE_INFINITY
        var bestOffset = 0.0
        var bestShutter: Long? = null
        var held: Plan? = null
        var heldScore = Double.NEGATIVE_INFINITY
        val steps = if (conditions.mayProtect) PROTECTION_STEPS else 0
        for (s in 0..steps) {
            val offset = -MAX_PROTECTION_EV * s / PROTECTION_STEPS
            val total = targetTotal * 2.0.pow(offset)
            val scale = total / frameTotal
            // Longest shutter this light allows: ISO at its minimum, or the handheld limit.
            val longest = if (fixedShutterNanos > 0L) fixedShutterNanos.toDouble()
                else (total / limits.isoMin).coerceIn(limits.shutterMinNanos.toDouble(), ceiling.toDouble())
            val shortest = if (fixedShutterNanos > 0L || speed == null) longest
                else maxOf(limits.shutterMinNanos.toDouble(), total / limits.isoMax,
                    conditions.flickerPeriodNanos.toDouble()).coerceAtMost(longest)
            var shutter = longest
            var stepScore = Double.NEGATIVE_INFINITY
            var stepShutter: Long? = null
            while (true) {
                // The split rounds the same way, so the score is that of the pair the sensor really gets.
                val lit = if (fixedShutterNanos > 0L) shutter else
                    ProgramAgc.roundForFlicker(shutter.toLong(), conditions.flickerPeriodNanos).first.toDouble()
                        .takeIf { total / it <= limits.isoMax } ?: shutter
                val iso = (total / lit).coerceAtLeast(limits.isoMin.toDouble())
                val contrast = if (speed == null) 1.0 else blurContrast(speed, lit / 1e9, conditions.blurBudget)
                val score = 0.5 * information(whole, scale, offset, iso, contrast, conditions) +
                    0.5 * information(part, scale, offset, iso, contrast, conditions)
                // Ties go to more light and the longer shutter, which are tried first.
                if (score > stepScore + 1e-9) {
                    stepScore = score
                    stepShutter = when {
                        fixedShutterNanos > 0L || speed == null -> null
                        shutter == longest -> ceiling
                        else -> lit.toLong()
                    }
                }
                if (shutter <= shortest) break
                shutter = max(shortest, shutter / 2.0.pow(SHUTTER_STEP_EV))
            }
            if (stepScore > best + 1e-9) {
                best = stepScore
                bestOffset = offset
                bestShutter = stepShutter
            }
            if (heldOffsetEv != null && abs(heldOffsetEv - offset) < 1e-6) {
                held = Plan(offset, stepShutter)
                heldScore = stepScore
            }
        }
        val keep = held
        return if (keep != null && best < heldScore + SWITCH_GAIN) keep else Plan(bestOffset, bestShutter)
    }

    /** EV between two shutters. */
    fun shutterEv(a: Long, b: Long): Double = abs(ln(a.toDouble() / b) / LN2)
}
