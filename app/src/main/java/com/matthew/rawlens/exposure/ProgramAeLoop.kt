// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.abs
import kotlin.math.ln

/**
 * PROGRAM custom-AE live state: RAW brightness drives sensor ISO + shutter
 * directly (AE_OFF repeating + still). ETTR is AUTO-only and never touches
 * this pair. Camera thread only.
 *
 * The control law is libcamera's RPi AGC ([ProgramAgc]): each metering sample
 * sets a target total exposure; the controller runs one [ProgramExposureGlide]
 * step per preview-frame interval and splits the filtered exposure into
 * ISO + shutter (PhotonCamera handheld curve, profile balance/locks, flicker
 * rounding). Replaces the earlier EMA + capped steps + glide + 0.9 highlight
 * guard, which had no reference (docs/refactor/exposure-audit.md).
 */
internal class ProgramAeLoop {
    companion object {
        /** rawr kRequestDeadbandEv. */
        const val REQUEST_DEADBAND_EV = 1.0 / 48.0
        /** Same light, other split: re-submitted from this shutter difference on. */
        private const val SHUTTER_DEADBAND_EV = 0.3
        private const val PROTECTION_SMOOTHING = 0.3
        /** Largest shutter-for-ISO swap per frame: a one-frame mismatch of it is not visible. */
        internal const val SHUTTER_SLEW_EV = 0.06
        private const val CAP_HOLD_EV = 0.5
        private const val SHORTER_READINGS = 2
        private const val LONGER_READINGS = 5
        private const val FLICKER_READINGS = 6
        private val LN2 = ln(2.0)
    }

    /** Applied (live) pair; also seeded from hardware AE before the RAW loop runs. */
    var iso: Int? = null
    var shutterNanos: Long? = null
    var isoLimited = false
    var shutterLimited = false
    /** Digital gain on top of [iso] x [shutterNanos] once both are maxed ([DigitalGain]). */
    var digitalGain = 1f
    private var maxDigitalGain = 1.0
    var lastUpdateMs = Long.MIN_VALUE
    /** Metered mean of the last sample (debug readout). */
    var brightness = Float.NaN
    /** The exposure rests (it may sit up to the glide's hold band off the target). */
    var converged = false
    /** Target pair (split of the target exposure), for the readout and the glide test. */
    var targetIso: Int? = null
    var targetShutterNanos: Long? = null
    var targetLimits: ExposureBalanceLimits? = null
    /** Target and filtered total exposure (ISO x ns); readable for tests. */
    var targetTotal = 0.0
        private set
    var filteredTotal = 0.0
        private set
    private val glide = ProgramExposureGlide()
    /** The first step after a (re)start goes straight to the target. */
    private var snap = false
    /** [ExposureQuality]: smoothed offset to the grey target, and the longest useful shutter (null = handheld curve). */
    var protectionEv = 0.0
        private set
    var shutterCapNanos: Long? = null
        private set
    private var plannedOffsetEv: Double? = null
    /** Which way new shutter caps point (1 = shorter), and for how many readings in a row. */
    private var capSide = 0
    private var capReadings = 0
    /** The live shutter is still on its way to the wanted one. */
    private var slewing = false
    /** Readings in a row that saw another lamp period than [flickerPeriodNanos]. */
    private var flickerReadings = 0
    /** The quality cap is what keeps the shutter short (motion, or light to spare): a still must not stretch it. */
    val shutterShortened: Boolean
        get() {
            val cap = shutterCapNanos ?: return false
            return cap < (targetLimits?.darkShutterNanos ?: return false)
        }
    /** Settings changed: the next sample moves even for a small difference. */
    private var retuned = false
    private var balance = 0.5f
    private var lockMode = ProgramLockMode.NONE
    private var lockedIso = 0
    private var lockedShutterNanos = 0L
    private var flickerPeriodNanos = 0L
    /** [targetLimits] with ISO capped at the sensor's analog max (rawr). */
    private var analogLimits: ExposureBalanceLimits? = null
    /** Digital factor a locked ISO above the analog max carries (request runs at the analog max). */
    private var isoLockDigital = 1.0

    /**
     * Exposure a still taken now gets: live pair x [digitalGain]. The viewfinder
     * scales each frame by this over that frame's own exposure (rawr residual
     * gain), so request latency, integer ISO and flicker steps never show.
     */
    val stillTotal: Double
        get() {
            val i = iso ?: return 0.0
            val t = shutterNanos ?: return 0.0
            return i.toDouble() * t * digitalGain
        }

    /** At rest with nothing to confirm: the meter may slow down. */
    val settled: Boolean get() = filteredTotal > 0.0 && !snap && !glide.moving && !glide.waiting && !slewing

    enum class Step { START, GLIDE }

    /** Drops the applied pair and its limit flags. */
    fun clearLivePair() {
        iso = null
        shutterNanos = null
        isoLimited = false
        shutterLimited = false
    }

    /** Forgets targets and filter state; the next sample restarts the AGC. */
    fun resetLoop() {
        targetIso = null
        targetShutterNanos = null
        targetLimits = null
        analogLimits = null
        isoLockDigital = 1.0
        converged = false
        brightness = Float.NaN
        targetTotal = 0.0
        filteredTotal = 0.0
        digitalGain = 1f
        glide.reset()
        snap = false
        retuned = false
        protectionEv = 0.0
        plannedOffsetEv = null
        shutterCapNanos = null
        capSide = 0
        capReadings = 0
        slewing = false
        flickerPeriodNanos = 0L
        flickerReadings = 0
        lastUpdateMs = Long.MIN_VALUE
    }

    /**
     * One metering sample: AGC gain against the exposure the sampled frame
     * was taken with ([currentIso] x [currentShutterNanos]), target clamped to
     * the profile's largest total exposure. Null without a usable exposure.
     * [Step.START] means the loop just (re)started: apply [tick] at once.
     */
    fun onSample(
        sample: EttrRawSample,
        profile: ProgramAeProfile,
        limits: ExposureBalanceLimits,
        currentIso: Int,
        currentShutterNanos: Long,
        flickerPeriodNanos: Long,
        mode: ProgramAgc.ConstraintMode = ProgramAgc.ConstraintMode.NORMAL,
        lighting: ActiveDLighting = ActiveDLighting.OFF,
        /** SENSOR_MAX_ANALOG_SENSITIVITY; requests never go above it (0 = no cap). */
        analogIsoMax: Int = 0,
        /** Measured noise, motion and merge length; null = grey target and handheld curve alone. */
        quality: ExposureQuality.Conditions? = null,
    ): Step? {
        if (currentIso <= 0 || currentShutterNanos <= 0L) return null
        val metered = RawProgramMeter.meteredBrightness(sample, profile.metering).toDouble()
        brightness = metered.toFloat()
        val histogram = ProgramAgc.Histogram(RawProgramMeter.frameGreenBins(sample))
        // H1 uses average for subject placement and a separate brightness/area ceiling.
        // Feeding the highlight statistic to the grey-target AGC would darken it to 16%.
        val subject = if (profile.metering == ProgramMetering.HIGHLIGHT_WEIGHTED)
            RawProgramMeter.meanBrightness(sample).toDouble() else metered
        val tuning = ProgramBrightnessCurve.evaluate(
            profile.brightnessTuning, subject, currentIso, currentShutterNanos, profile
        )
        val constraintMode = if (profile.brightnessTuning == ProgramBrightnessTuning.HIGHLIGHTS)
            ProgramAgc.ConstraintMode.HIGHLIGHT else mode
        val gain = ProgramAgc.computeGain(
            subject, histogram, Math.pow(2.0, profile.evBias.toDouble()), constraintMode,
            tuning.target, tuning.constraintScale
        )
        val protectedGain = if (profile.metering == ProgramMetering.HIGHLIGHT_WEIGHTED || lighting != ActiveDLighting.OFF)
            RawProgramMeter.protectedGain(sample, gain.gain, lighting) else gain.gain
        val current = currentIso.toDouble() * currentShutterNanos
        val maxTotal = configure(profile, limits, currentIso, currentShutterNanos, analogIsoMax)
        targetTotal = (current * protectedGain).coerceIn(1.0, maxTotal)
        holdFlicker(flickerPeriodNanos)
        choose(sample, current, limits, quality?.copy(flickerPeriodNanos = this.flickerPeriodNanos))
        targetTotal = (targetTotal * Math.pow(2.0, protectionEv)).coerceIn(1.0, maxTotal)
        val target = split(targetTotal, analogLimits ?: limits)
        targetIso = target.iso
        targetShutterNanos = target.shutterNanos
        val starting = filteredTotal <= 0.0
        if (starting) {
            filteredTotal = current
            snap = true
        } else {
            // Blown frames understate how far down the target is: go there quickly, but
            // never below it (libcamera's x0.4 step did, a dark flash on every such sample).
            glide.onTarget(filteredTotal, targetTotal, urgent = ProgramAgc.desaturate(gain), force = retuned)
        }
        retuned = false
        converged = !snap && !glide.moving
        return if (starting) Step.START else Step.GLIDE
    }

    /** Feeds [ExposureQuality] the grey target; its answer is smoothed, a shorter shutter applies at once. */
    private fun choose(sample: EttrRawSample, current: Double, limits: ExposureBalanceLimits,
                       quality: ExposureQuality.Conditions?) {
        val plan = if (quality == null || lockMode == ProgramLockMode.ISO_LOCK) null else ExposureQuality.plan(
            sample.frameBins ?: sample.bins, sample.subjectBins ?: sample.bins, current, targetTotal, limits, quality,
            fixedShutterNanos = if (lockMode == ProgramLockMode.SHUTTER_LOCK) lockedShutterNanos else 0L,
            heldOffsetEv = plannedOffsetEv
        )
        plannedOffsetEv = plan?.offsetEv
        val offset = plan?.offsetEv ?: 0.0
        protectionEv = if (filteredTotal <= 0.0) offset else protectionEv + PROTECTION_SMOOTHING * (offset - protectionEv)
        holdCap(plan?.shutterNanos)
    }

    /**
     * Hand shake and noise move the motion reading all the time. A new cap needs [CAP_HOLD_EV] and
     * several readings that agree, so the shutter does not trade places with ISO on each of them.
     */
    private fun holdCap(wanted: Long?) {
        val live = shutterCapNanos
        if (filteredTotal <= 0.0) { shutterCapNanos = wanted; capReadings = 0; return }
        val same = if (wanted == null || live == null) wanted == live
            else ExposureQuality.shutterEv(wanted, live) < CAP_HOLD_EV
        if (same) { capReadings = 0; return }
        val side = if (wanted != null && (live == null || wanted < live)) 1 else -1
        capReadings = if (side == capSide) capReadings + 1 else 1
        capSide = side
        if ((if (side > 0) SHORTER_READINGS else LONGER_READINGS) > capReadings) return
        shutterCapNanos = wanted
        capReadings = 0
    }

    /** The HAL's lamp reading drops in and out; each change moves the shutter by up to a period. */
    private fun holdFlicker(seen: Long) {
        if (filteredTotal <= 0.0) flickerPeriodNanos = seen
        if (seen == flickerPeriodNanos) { flickerReadings = 0; return }
        if (++flickerReadings < FLICKER_READINGS) return
        flickerPeriodNanos = seen
        flickerReadings = 0
    }

    /**
     * Shutter and gain can reach the sensor on different frames (DCG14 sets them through two
     * properties), so a large swap between them shows as a flash. Moves the shutter at most
     * [SHUTTER_SLEW_EV] per frame; ISO makes up the rest, so the total stays [filteredTotal].
     */
    private fun slew(wanted: ExposureBalanceResult, live: Long, frames: Int, limits: ExposureBalanceLimits): ExposureBalanceResult {
        val step = Math.pow(2.0, SHUTTER_SLEW_EV * frames)
        // Never leave the range in which the sensor alone can still give the total.
        val shortest = needed(filteredTotal, limits)
        val longest = filteredTotal / limits.isoMin
        val shutter = wanted.shutterNanos.toDouble().coerceIn(live / step, live * step)
            .coerceAtLeast(shortest).coerceAtMost(longest).toLong()
            // Not at shutterMaxNanos: it follows hand shake, and clamping to it was a jump of its own.
            .coerceIn(limits.shutterMinNanos, maxOf(limits.shutterMaxNanos, limits.darkShutterNanos))
        slewing = ExposureQuality.shutterEv(shutter, wanted.shutterNanos) > 0.01
        if (!slewing) return wanted
        val iso = Math.round(filteredTotal / shutter).coerceIn(limits.isoMin.toLong(), limits.isoMax.toLong()).toInt()
        return wanted.copy(iso = iso, shutterNanos = shutter, isoLimited = iso == limits.isoMax)
    }

    /**
     * Shutter [total] needs at the highest ISO of [limits]. Motion and hand shake may shorten the shutter
     * down to here only: below it the sensor gets less light. The picture would turn darker, or with
     * digital gain brighter, as the develop meter reads the plain RAW and the gain goes on top.
     */
    private fun needed(total: Double, limits: ExposureBalanceLimits): Double =
        (total / limits.isoMax).coerceAtMost(limits.darkShutterNanos.toDouble())

    /**
     * New dial, limits or lock while the loop runs: splits the exposure it already
     * has under the new settings at once, so the picture keeps its brightness and
     * glides to the new target from the next sample. False when the loop has not
     * started (the caller restarts it).
     */
    fun retune(profile: ProgramAeProfile, limits: ExposureBalanceLimits, analogIsoMax: Int = 0): Boolean {
        val liveIso = iso ?: return false
        val liveShutter = shutterNanos ?: return false
        if (filteredTotal <= 0.0 || targetTotal <= 0.0 || liveIso <= 0 || liveShutter <= 0L) return false
        val maxTotal = configure(profile, limits, liveIso, liveShutter, analogIsoMax)
        targetTotal = targetTotal.coerceIn(1.0, maxTotal)
        filteredTotal = filteredTotal.coerceIn(1.0, maxTotal)
        val analog = analogLimits ?: limits
        val target = split(targetTotal, analog)
        targetIso = target.iso
        targetShutterNanos = target.shutterNanos
        val pair = split(filteredTotal, analog)
        apply(if (lockMode == ProgramLockMode.NONE) slew(pair, liveShutter, 1, analog) else pair)
        onUserChange()
        return true
    }

    /** The user moved a brightness control: meter now, and follow even a small difference. */
    fun onUserChange() {
        retuned = true
        lastUpdateMs = Long.MIN_VALUE
    }

    /** Takes over the profile's split settings; returns the largest total exposure it allows. */
    private fun configure(
        profile: ProgramAeProfile, handheld: ExposureBalanceLimits,
        currentIso: Int, currentShutterNanos: Long, analogIsoMax: Int,
    ): Double {
        // With one axis locked nothing can make up for a limit that moves with the hand.
        val limits = if (profile.lockMode == ProgramLockMode.NONE) handheld
            else handheld.copy(shutterMaxNanos = handheld.darkShutterNanos)
        // Past the highest ISO and shutter the rest becomes digital gain (rawr-style),
        // capped per lens. The metered raw never includes that gain, so the AGC
        // keeps measuring against the physical exposure and stays stable.
        // ISO above the analog max is HAL integer gain (clips, coarse steps):
        // requests stop at the analog max and the same reach comes from float
        // digital gain instead, so the cap never makes a scene darker.
        val analogMax = if (analogIsoMax > 0) analogIsoMax.coerceIn(limits.isoMin, limits.isoMax) else limits.isoMax
        val analog = limits.copy(isoMax = analogMax)
        val profileDigital = Math.pow(2.0, profile.digitalGainEv.toDouble())
        maxDigitalGain = profileDigital * limits.isoMax / analogMax
        val (lIso, lShutter) = ProgramAeSolver.resolveLockedValues(
            profile, limits, iso ?: currentIso, shutterNanos ?: currentShutterNanos,
            currentIso, currentShutterNanos
        )
        balance = profile.balance
        lockMode = profile.lockMode
        lockedIso = lIso
        lockedShutterNanos = lShutter
        targetLimits = limits
        analogLimits = analog
        isoLockDigital = if (lockMode == ProgramLockMode.ISO_LOCK && lIso > analogMax)
            lIso.toDouble() / analogMax else 1.0
        // Counted with the fixed shutter: with the handheld one every tremor moved the brightness.
        return limits.isoMax.toDouble() * limits.darkShutterNanos * profileDigital
    }

    /**
     * Glides for [frames] sensor frames of [frameSeconds] each and splits the result.
     * Null without a target; else (pair changed, at rest).
     */
    fun tick(frames: Int, frameSeconds: Double = 1.0 / 30.0): Pair<Boolean, Boolean>? {
        val limits = analogLimits ?: targetLimits ?: return null
        if (targetTotal <= 0.0) return null
        val snapped = snap
        slewing = false
        if (snap) {
            snap = false
            glide.reset()
            filteredTotal = targetTotal
        } else repeat(frames.coerceAtLeast(1)) {
            filteredTotal = glide.step(filteredTotal, targetTotal, frameSeconds)
        }
        var pair = split(filteredTotal, limits)
        val liveIso = iso
        val liveShutter = shutterNanos
        // rawr request deadband: a pair within 1/48 EV of the live one is not
        // re-submitted (the viewfinder residual gain covers the difference),
        // so the filter's tail does not rebuild the repeating request each frame.
        if (liveIso != null && liveShutter != null && liveIso > 0 && liveShutter > 0L &&
            (pair.iso != liveIso || pair.shutterNanos != liveShutter) &&
            pair.isoLimited == isoLimited && pair.shutterLimited == shutterLimited &&
            abs(ln(pair.iso.toDouble() * pair.shutterNanos / (liveIso.toDouble() * liveShutter))) <
            REQUEST_DEADBAND_EV * LN2 &&
            ExposureQuality.shutterEv(pair.shutterNanos, liveShutter) < SHUTTER_DEADBAND_EV
        ) pair = pair.copy(iso = liveIso, shutterNanos = liveShutter)
        else if (!snapped && lockMode == ProgramLockMode.NONE && liveShutter != null && liveShutter > 0L)
            pair = slew(pair, liveShutter, frames.coerceAtLeast(1), limits)
        val changed = apply(pair)
        converged = !glide.moving && !slewing
        return changed to converged
    }

    /** Makes [pair] live, with the digital gain it still needs; true when the pair changed. */
    private fun apply(pair: ExposureBalanceResult): Boolean {
        isoLimited = pair.isoLimited
        shutterLimited = pair.shutterLimited
        val physical = pair.iso.toDouble() * pair.shutterNanos
        val extra = if ((pair.isoLimited || isoLockDigital > 1.0) && physical > 0.0) filteredTotal / physical else 1.0
        digitalGain = if (extra > 1.02) extra.coerceAtMost(maxDigitalGain).toFloat() else 1f
        val changed = iso != pair.iso || shutterNanos != pair.shutterNanos
        iso = pair.iso
        shutterNanos = pair.shutterNanos
        return changed
    }

    /** Total exposure -> ISO + shutter: PhotonCamera curve, then flicker rounding. */
    private fun split(total: Double, limits: ExposureBalanceLimits): ExposureBalanceResult {
        // A locked ISO past the analog max: the shutter is set for the user's ISO,
        // the request runs at the analog max and tick() adds the rest digitally.
        // The quality cap replaces the handheld ramp, but never below what [total] needs:
        // while a bright target is still being approached the picture must not dip.
        // Digital gain comes last, once ISO and shutter are both used up.
        val least = Math.ceil(needed(total, limits)).toLong()
        val longest = maxOf(limits.shutterMaxNanos, least)
        val cap = shutterCapNanos.takeIf { lockMode == ProgramLockMode.NONE }?.let {
            // It comes from measured motion, hand shake included: the shake limit must not cut it again.
            maxOf(it, least).coerceIn(limits.shutterMinNanos, maxOf(longest, limits.darkShutterNanos))
        }
        val curve = when {
            lockMode != ProgramLockMode.NONE -> limits
            cap == null -> limits.copy(shutterMaxNanos = longest, shutterStartNanos = maxOf(limits.shutterStartNanos, least))
            else -> limits.copy(shutterMaxNanos = cap, shutterStartNanos = cap)
        }
        val r = AutoExposureBalance.applyProgramEnergy(
            (total / isoLockDigital).coerceAtLeast(1.0), balance, curve, lockMode,
            lockedIso.coerceAtMost(limits.isoMax), lockedShutterNanos
        )
        if (lockMode != ProgramLockMode.NONE) return r
        val (shutter, isoScale) = ProgramAgc.roundForFlicker(r.shutterNanos, flickerPeriodNanos)
        // At the highest ISO the rounding would cost light, in steps of a whole lamp period.
        if (shutter == r.shutterNanos || r.iso * isoScale > limits.isoMax) return r
        val iso = (r.iso * isoScale).toInt().coerceIn(limits.isoMin, limits.isoMax)
        return r.copy(iso = iso, shutterNanos = shutter, isoLimited = r.isoLimited || iso == limits.isoMax)
    }
}
