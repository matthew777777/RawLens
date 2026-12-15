// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Noise model of one take for CRAW Live VL (codec 6), whose rounding follows
 * the sensor noise: variance(x) = readVar + gain * (x - black).
 *
 * The encoder measures the samples it stores (after binning and denoise) about
 * once a second; between measurements the model follows each frame's ISO. It
 * only ever scales down on its own: when the ISO rises, the finer rounding
 * stays until the next measurement. Texture can pass for noise, so a clean
 * sensor's noise at the frame's ISO is the upper limit. Scenes without flat
 * areas cannot be measured: they use half that limit, or stay lossless when
 * the frame was [denoised] or has no ISO. Thread-safe; workers share one instance.
 *
 * [binning] is the share of the sensor's noise variance left in the encoded samples.
 */
internal class CrawNoiseTracker(
    private val black: Double, private val white: Int,
    private val binning: Double = FULL, private val denoised: Boolean = false,
) {
    private class Model(val gain: Double, val readVar: Double, val gainRef: Double, val readRef: Double)

    private var model: Model? = null
    private var measuring = false
    private var lastTryNs = 0L
    private var tried = false
    private var failures = 0

    /** One frame's request to the native encoder and, when [measure], its answer. */
    inner class Frame internal constructor(
        private val gainRef: Double, private val readRef: Double, capGain: Double, capReadVar: Double,
        gain: Double, readVar: Double, val measure: Boolean,
        /** [gain] and [readVar] follow a model measured earlier in this take. */
        private val fromMeasurement: Boolean = false,
    ) {
        /**
         * black, white, gain, readVar, capGain, capReadVar, measure; then out: ok, gain, readVar;
         * then out: applied, gain, readVar of the step table's model. Negative = unknown.
         */
        val native = doubleArrayOf(
            black, white.toDouble(), gain, readVar, capGain, capReadVar, if (measure) 1.0 else 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0)

        /** Call once after encoding, also when encoding failed. */
        fun finish() {
            if (measure) measured(native[7] > 0, native[8], native[9], gainRef, readRef)
        }

        /**
         * CRAW SPEC 2.1 `noise_model` of the step table the encoder used, in stored codes;
         * null when the frame was coded lossless. Valid after encoding.
         */
        fun modelJson(): String? {
            val gain = native[11]
            val readVar = native[12]
            if (native[10] <= 0 || !(gain >= 0 && gain.isFinite()) || !(readVar >= 0 && readVar.isFinite())) return null
            val source = if (fromMeasurement || (measure && native[7] > 0)) "estimated" else "platform"
            return String.format(java.util.Locale.US, "{\"read_var\":%.6g,\"gain\":%.6g,\"black\":%.6g,\"source\":\"%s\"}",
                readVar, gain, black, source)
        }
    }

    /**
     * [iso] and [profile] (Camera2 SENSOR_NOISE_PROFILE S, O pairs; samples
     * scaled to 0..1) belong to the frame about to be encoded. The profile is
     * an upper limit only: phones often overstate it.
     */
    @Synchronized fun next(nowNs: Long, iso: Int?, profile: DoubleArray?): Frame {
        val range = white - black
        val pairs = profile?.takeIf { p -> p.size >= 2 && p.size % 2 == 0 && p.all { it.isFinite() && it >= 0 } }
        val s = pairs?.let { p -> p.indices.step(2).minOf { p[it] } }?.takeIf { it > 0 }
        val sensitivity = iso?.toDouble() ?: 0.0
        val cleanGain = CLEAN_GAIN * sensitivity * range * binning
        val cleanRead = (CLEAN_READ * sensitivity * range).let { it * it } * binning
        var capGain = s?.let { it * range } ?: -1.0
        var capRead = s?.let { maxOf(pairs.indices.step(2).minOf { i -> pairs[i + 1] } * range * range, ADC_VAR) } ?: -1.0
        // ISO drives the scaling; the profile stands in when a HAL reports none.
        val gainRef = if (sensitivity > 0) sensitivity else maxOf(capGain, 0.0)
        val readRef = if (sensitivity > 0) sensitivity * sensitivity else maxOf(capRead, 0.0)

        if (sensitivity > 0) {
            capGain = if (capGain < 0) cleanGain else minOf(capGain, cleanGain)
            capRead = if (capRead < 0) cleanRead + ADC_VAR else minOf(capRead, cleanRead + ADC_VAR)
        }

        val m = model
        val guess = sensitivity > 0 && !denoised
        // A frame that cannot be compared with the measured one stays lossless.
        val known = m != null && gainRef > 0 && m.gainRef > 0
        val changed = known && (gainRef > m!!.gainRef * ISO_CHANGE || gainRef * ISO_CHANGE < m.gainRef)
        // Back off while the scene cannot be measured: a try costs about half an encode.
        val wait = if (m == null || changed) RETRY_NS shl minOf(failures, 4) else PERIOD_NS
        val measure = !measuring && (!tried || nowNs - lastTryNs >= wait)
        if (measure) { measuring = true; tried = true; lastTryNs = nowNs }
        return Frame(
            gainRef, readRef, capGain, capRead,
            if (known) m!!.gain * minOf(1.0, gainRef / m.gainRef) else if (guess) cleanGain / 2 else -1.0,
            if (known) m!!.readVar * minOf(1.0, if (m.readRef > 0) readRef / m.readRef else 1.0) else if (guess) cleanRead / 2 + ADC_VAR else -1.0,
            measure, known)
    }

    @Synchronized private fun measured(ok: Boolean, gain: Double, readVar: Double, gainRef: Double, readRef: Double) {
        measuring = false
        if (!ok || gainRef <= 0) { failures++; return }  // texture everywhere: keep the last good model
        failures = 0
        val old = model
        // Texture can only raise an estimate, so follow drops at once and rises slowly.
        val same = old != null && gainRef < old.gainRef * ISO_CHANGE && gainRef * ISO_CHANGE > old.gainRef
        fun blend(was: Double, now: Double) = if (same && now > was) was + (now - was) * RISE else now
        model = Model(blend(old?.gain ?: 0.0, gain), blend(old?.readVar ?: 0.0, readVar), gainRef, readRef)
    }

    companion object {
        const val FULL = 1.0
        /** 2x binning keeps 13-31 % (Bayer) and at most 21 % (RGB) of the variance on measured frames. */
        const val BINNED_BAYER = 0.35
        const val BINNED_RGB = 0.25
        // Phone main sensor, ISO 50-4653, as a share of the black-to-white range: gain and
        // read-noise sigma per ISO. Noisier sensors are only rounded more finely by this limit.
        private const val CLEAN_GAIN = 3e-7
        private const val CLEAN_READ = 8e-7
        private const val PERIOD_NS = 1_000_000_000L
        private const val RETRY_NS = 250_000_000L
        private const val ISO_CHANGE = 1.25
        private const val RISE = 0.25
        private const val ADC_VAR = 1.0 / 12
    }
}
