// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ln

data class AdaptiveExposureResult(
    val correctionEv: Double,
    /** log2 of the frame's arithmetic mean level (logs only). */
    val logAverage: Double,
    /** 99.9th-percentile sample level (logs only). */
    val highlight: Double,
    /** Absolute scene level of the frame's geometric mean below EV100 5 (night/dim); false when unknown. */
    val lowKey: Boolean,
    /** EV100 of the frame's geometric mean when the capture exposure is known, else NaN. */
    val sceneEv100: Double = Double.NaN
)

/**
 * The capture exposure of the samples a meter sees: what turns a normalised
 * RAW level into absolute scene luminance (EV100). Night vs day, snow vs a
 * grey wall, a dim room vs a dark object cannot be told apart from relative
 * levels alone; this is the input that lets the scene-referred meter do it.
 */
data class CaptureExposure(val iso: Double, val exposureSeconds: Double, val fNumber: Double) {
    init {
        require(iso.isFinite() && iso > 0.0 && exposureSeconds.isFinite() && exposureSeconds > 0.0 &&
            fNumber.isFinite() && fNumber > 0.0)
    }

    /** EV100 = log2(N^2 / t) - log2(ISO / 100). */
    val ev100: Double get() = (ln(fNumber * fNumber / exposureSeconds) - ln(iso / 100.0)) / ln(2.0)

    companion object {
        /** Phones whose HAL omits LENS_APERTURE: f/1.8 is the median main camera. */
        const val DEFAULT_F_NUMBER = 1.8

        fun of(iso: Int?, exposureTimeNanos: Long?, aperture: Float?): CaptureExposure? {
            if (iso == null || iso <= 0 || exposureTimeNanos == null || exposureTimeNanos <= 0L) return null
            val f = aperture?.takeIf { it.isFinite() && it > 0f }?.toDouble() ?: DEFAULT_F_NUMBER
            return CaptureExposure(iso.toDouble(), exposureTimeNanos / 1e9, f)
        }

        fun from(metadata: RawFrameMetadata): CaptureExposure? =
            of(metadata.sensitivityIso, metadata.exposureTimeNanos, metadata.aperture)
    }
}

/** User-facing meter tuning, wired from [JpegOutputSettings]. */
data class AdaptiveExposureTuning(
    /**
     * Fixed-center subject vote: > 0 tells the meter the subject sits at the
     * focus point (frame centre unless a tap moved it). 0 and no tap = the
     * meter judges the whole frame.
     */
    val centerWeight: Float = 0f,
    /** Tap-to-meter point in the SAMPLED region's normalised coordinates (null = none). */
    val focusX: Float? = null,
    val focusY: Float? = null,
    /**
     * Scene-linear level middle grey lands on (0.18 = neutral). Active
     * D-Lighting re-solves it so its tone curve keeps the subject level.
     */
    val middleGreyTarget: Double = 0.18,
    /**
     * "Sky protection" slider as a bias on the learned meter (0.6..1.0,
     * default 0.85): lower values hold broad highlights (sky, windows, snow
     * in sun) further below white; scenes without them barely move.
     */
    val skyProtection: Double = SceneExposureModel.SKY_PROTECTION_DEFAULT,
    /** Learned meter on; off = baseline (geometric mean to middle grey) + night look. */
    val useNetwork: Boolean = true,
    /** Night darkening scale: 0 none, 1 trained default (-0.75 EV at full night), 2 double. */
    val nightLook: Double = 1.0,
    /**
     * User exposure compensation as a brightness offset on top of the meter
     * (EV dial, PROGRAM profile bias). The meter undoes how the frame was
     * captured, so capture-side compensation alone would vanish.
     */
    val biasEv: Double = 0.0,
    /**
     * Largest brightening the meter may add (before [biasEv]). Shutter
     * priority sets it to the digital gain PROGRAM would allow past max ISO
     * (log2 [DigitalGain.MAX_FACTOR]): the user's shutter wins, the develop
     * does not pull an underexposed frame up without limit.
     */
    val maxLiftEv: Double = SceneExposureModel.EV_MAX
) {
    init {
        require(!maxLiftEv.isNaN())
        require(nightLook.isFinite())
        require(biasEv.isFinite())
        require(middleGreyTarget.isFinite())
        require(skyProtection.isFinite())
        require(centerWeight.isFinite())
        require(focusX == null || focusX.isFinite())
        require(focusY == null || focusY.isFinite())
    }

    fun bounded(): AdaptiveExposureTuning = copy(
        centerWeight = centerWeight.coerceIn(0f, 3f),
        focusX = focusX?.coerceIn(0f, 1f),
        focusY = focusY?.coerceIn(0f, 1f),
        middleGreyTarget = middleGreyTarget.coerceIn(0.01, 0.5),
        skyProtection = skyProtection.coerceIn(SKY_PROTECTION_MIN, SKY_PROTECTION_MAX),
        nightLook = nightLook.coerceIn(0.0, 2.0),
        biasEv = biasEv.coerceIn(-5.0, 5.0),
        maxLiftEv = maxLiftEv.coerceIn(0.0, SceneExposureModel.EV_MAX)
    )

    /** Focus point the model sees: the tap, else the centre when centre weighting is on. */
    internal fun focus(): Pair<Float, Float>? {
        val b = bounded()
        return when {
            b.focusX != null && b.focusY != null -> b.focusX to b.focusY
            b.centerWeight > 0f -> 0.5f to 0.5f
            else -> null
        }
    }

    companion object {
        const val SKY_PROTECTION_MIN = 0.6
        const val SKY_PROTECTION_MAX = 1.0

        fun fromOutputSettings(
            settings: JpegOutputSettings,
            focus: Pair<Float, Float>? = null,
            biasEv: Double = 0.0,
            maxLiftEv: Double = SceneExposureModel.EV_MAX
        ): AdaptiveExposureTuning {
            val resolved = settings.resolvedForPlatform()
            return AdaptiveExposureTuning(
                centerWeight = resolved.centerWeight,
                skyProtection = resolved.highlightSoftHeadroom.toDouble(),
                useNetwork = resolved.sceneMeterNetwork,
                nightLook = resolved.sceneMeterNightLook.toDouble(),
                biasEv = biasEv,
                maxLiftEv = maxLiftEv,
                focusX = focus?.first,
                focusY = focus?.second,
                middleGreyTarget = if (resolved.activeDLighting == ActiveDLighting.OFF) 0.18 else
                    AgxDisplayTransform.invertScopeCurve(
                        AgxDisplayTransform.scopeCurve(0.18f, resolved.copy(activeDLighting = ActiveDLighting.OFF)),
                        resolved
                    ).toDouble()
            ).bounded()
        }
    }
}

/**
 * Marks a develop as an HDR bracket merge: the merge's display compensation
 * is folded into the metered samples and the result is the lift on top of it.
 * The learned meter itself handles above-white data (it sees the clip ceiling).
 */
data class HdrAdaptiveTuning(
    val centerWeight: Float = 0f,
    val focusX: Float? = null,
    val focusY: Float? = null,
    val skyProtection: Double = SceneExposureModel.SKY_PROTECTION_DEFAULT,
    val useNetwork: Boolean = true,
    val nightLook: Double = 1.0,
    val biasEv: Double = 0.0,
    val maxLiftEv: Double = SceneExposureModel.EV_MAX
) {
    fun asTuning(): AdaptiveExposureTuning = AdaptiveExposureTuning(
        centerWeight = centerWeight, focusX = focusX, focusY = focusY, skyProtection = skyProtection,
        useNetwork = useNetwork, nightLook = nightLook, biasEv = biasEv, maxLiftEv = maxLiftEv
    ).bounded()
}

/** One instance is frozen per shutter press and shared by every frame in that logical capture. */
class SharedAdaptiveExposure {
    private var correctionEv: Double? = null

    @Synchronized
    fun resolve(analyze: () -> AdaptiveExposureResult): AdaptiveExposureResult {
        correctionEv?.let { return AdaptiveExposureResult(it, Double.NaN, Double.NaN, false) }
        return analyze().also { correctionEv = it.correctionEv }
    }
}

/**
 * Scene-referred exposure placement before the display transform (v2).
 *
 * Every path (single frame, viewfinder, HDR+/MFSR/LK-R merges, HDR brackets)
 * gathers up to [MAX_SAMPLES] normalised camera-linear samples with their
 * positions and hands them to [SceneExposureModel], which was trained on
 * synthetic physically scaled scenes (tools/models/scene-ae). The old percentile
 * heuristics (highlight guards, low-key damping, night tier, HDR-scene
 * detector, noise gate) are gone: the model learns those trade-offs from an
 * incident-light oracle and the capture's absolute exposure.
 */
object AdaptiveDevelopmentExposure {
    class Workspace internal constructor() {
        internal val values = FloatArray(MAX_SAMPLES * 2)
        internal val xs = FloatArray(MAX_SAMPLES * 2)
        internal val ys = FloatArray(MAX_SAMPLES * 2)
        internal val logs = DoubleArray(MAX_SAMPLES * 2)
        internal var count = 0

        internal fun add(value: Float, x: Float, y: Float) {
            if (!value.isFinite() || count >= values.size) return
            values[count] = value
            xs[count] = x
            ys[count] = y
            count++
        }
    }

    fun workspace(): Workspace = Workspace()

    /** An even linear stride on an even-width Bayer image misses both odd-column sites. */
    private fun bayerSampleStride(pixelCount: Int): Int =
        maxOf(1, pixelCount / MAX_SAMPLES) or 1

    fun analyze(
        cfa: UnpackedRawCfa,
        workspace: Workspace = Workspace(),
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        capture: CaptureExposure? = null
    ): AdaptiveExposureResult {
        require(cfa.values.size == cfa.width * cfa.height)
        sampleCfa(cfa, 1.0, workspace)
        return finish(workspace, tuning, capture?.ev100)
    }

    /**
     * Camera-linear interleaved float RGB, before WB / colour conversion, read like a Bayer frame of the same scene:
     * as many positions as [analyze] and one channel at each, so both kinds of merge get the same exposure.
     * Absolute reads on a duplicate preserve the native merge buffer's state.
     */
    fun analyzeRgb(
        rgb: ByteBuffer,
        width: Int,
        height: Int,
        workspace: Workspace = Workspace(),
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        capture: CaptureExposure? = null,
        /** Brings the samples back to the capture's own level: 2^BaselineExposure of a scaled DNG. */
        gain: Double = 1.0,
        /** Highest level the meter sees: 1 for highlights rebuilt above the sensor clip, which say nothing about the scene's range. */
        ceiling: Float = Float.POSITIVE_INFINITY
    ): AdaptiveExposureResult {
        require(width > 0 && height > 0)
        require(gain.isFinite() && gain > 0.0)
        val g = gain.toFloat()
        val pixels = Math.multiplyExact(width, height)
        val bytes = Math.multiplyExact(pixels, 12)
        require(rgb.remaining() >= bytes)
        val input = rgb.duplicate().order(ByteOrder.nativeOrder())
        val origin = input.position()
        val stride = bayerSampleStride(pixels)
        workspace.count = 0
        var pixel = 0
        while (pixel < pixels) {
            val x = pixel % width
            val y = pixel / width
            val channel = if ((x + y) and 1 == 1) 1 else if (y and 1 == 0) 0 else 2
            workspace.add(minOf(input.getFloat(origin + pixel * 12 + channel * 4) * g, ceiling),
                (x + 0.5f) / width, (y + 0.5f) / height)
            pixel += stride
        }
        return finish(workspace, tuning, capture?.ev100)
    }

    /** Samples packed RAW directly, applying the same normalization and lens gain as GLES. */
    fun analyzeRaw(
        source: ByteBuffer,
        layout: RawPlaneLayout,
        normalization: RawNormalization,
        crop: RawCrop,
        lensShading: LensShadingModel?,
        workspace: Workspace = Workspace(),
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        capture: CaptureExposure? = null
    ): AdaptiveExposureResult {
        require(crop.left + crop.width <= layout.width && crop.top + crop.height <= layout.height)
        val input = source.duplicate().order(ByteOrder.nativeOrder())
        val origin = input.position()
        val pixelCount = crop.width * crop.height
        val stride = bayerSampleStride(pixelCount)
        workspace.count = 0
        var index = 0
        while (index < pixelCount) {
            val x = index % crop.width
            val y = index / crop.width
            val planeX = crop.left + x
            val planeY = crop.top + y
            val sensorX = layout.sensorOriginX + planeX
            val sensorY = layout.sensorOriginY + planeY
            val byteOffset = origin + planeY * layout.rowStride + planeX * layout.pixelStride
            val code = input.getShort(byteOffset).toInt() and 0xffff
            val black = normalization.blackAt(sensorX, sensorY)
            var value = (code - black) / (normalization.whiteLevel - black)
            if (lensShading != null && !lensShading.alreadyApplied) {
                value *= lensShading.gainAt(
                    sensorX, sensorY, normalization.sensorPattern.colorAt(sensorX, sensorY)
                )
            }
            workspace.add(value, (x + 0.5f) / crop.width, (y + 0.5f) / crop.height)
            index += stride
        }
        return finish(workspace, tuning, capture?.ev100)
    }

    /**
     * HDR-merge exposure: the merge's display compensation ([exposureGain],
     * linear, = 2^displayEv) is folded into the samples, so the returned
     * correction is the lift beyond the compensation (callers add both). The
     * capture EV100 is shifted by the same gain so the absolute scene level
     * stays true.
     */
    fun analyzeHdr(
        cfa: UnpackedRawCfa,
        exposureGain: Double,
        workspace: Workspace = Workspace(),
        tuning: HdrAdaptiveTuning = HdrAdaptiveTuning(),
        capture: CaptureExposure? = null
    ): AdaptiveExposureResult {
        require(cfa.values.size == cfa.width * cfa.height)
        require(exposureGain.isFinite() && exposureGain > 0.0) {
            "HDR exposure gain must be finite and positive"
        }
        sampleCfa(cfa, exposureGain, workspace)
        val ev = capture?.ev100?.let { it - ln(exposureGain) / LN_2 }
        return finish(workspace, tuning.asTuning(), ev)
    }

    private fun sampleCfa(cfa: UnpackedRawCfa, gain: Double, workspace: Workspace) {
        val stride = bayerSampleStride(cfa.values.size)
        workspace.count = 0
        val g = gain.toFloat()
        var index = 0
        while (index < cfa.values.size) {
            workspace.add(
                cfa.values[index] * g,
                (index % cfa.width + 0.5f) / cfa.width,
                (index / cfa.width + 0.5f) / cfa.height
            )
            index += stride
        }
    }

    private fun finish(workspace: Workspace, tuning: AdaptiveExposureTuning, ev100: Double?): AdaptiveExposureResult =
        analyzeSamples(workspace.values, workspace.xs, workspace.ys, workspace.count, tuning, ev100, workspace.logs)

    /**
     * Shared core for every path (the viewfinder fills its own sample arrays).
     * [ev100] is the capture EV100 of the samples' exposure, null when unknown.
     */
    internal fun analyzeSamples(
        values: FloatArray,
        xs: FloatArray,
        ys: FloatArray,
        countIn: Int,
        tuning: AdaptiveExposureTuning = AdaptiveExposureTuning(),
        ev100: Double? = null,
        logScratch: DoubleArray = DoubleArray(countIn.coerceAtLeast(1))
    ): AdaptiveExposureResult {
        // Drop non-finite samples in place (the samplers already skip them).
        var count = 0
        for (i in 0 until countIn) {
            if (values[i].isFinite()) {
                values[count] = values[i]; xs[count] = xs[i]; ys[count] = ys[i]
                count++
            }
        }
        if (count < MIN_SAMPLES) return AdaptiveExposureResult(0.0, 0.0, 0.0, false)
        val bounded = tuning.bounded()
        val stats = SceneExposureModel.Stats()
        val features = SceneExposureModel.features(
            values, xs, ys, count, ev100?.takeIf { it.isFinite() }, bounded.focus(), stats, logScratch,
            bounded.skyProtection
        )
        val scene = stats.sceneEv100
        // The night term is additive (oracle: key += night), so rescaling it
        // here equals retraining with another depth. The net already holds
        // the trained depth; the baseline holds none.
        val night = if (scene.isFinite()) SceneExposureModel.nightOffset(scene) else 0.0
        val base = if (bounded.useNetwork) SceneExposureModel.predict(features) - night
            else SceneExposureModel.baseline(features)
        val ev = base + bounded.nightLook * night + ln(bounded.middleGreyTarget / 0.18) / LN_2
        return AdaptiveExposureResult(
            ev.coerceIn(SceneExposureModel.EV_MIN, bounded.maxLiftEv) + bounded.biasEv,
            stats.logMean, stats.p999Linear, scene.isFinite() && scene < LOW_KEY_SCENE_EV100, scene
        )
    }

    /**
     * Exponential chase of a display EV toward a meter reading: big scene
     * moves (|err| > 1 EV, never flicker) snap the TARGET in one update — the
     * viewfinder's per-offer one-pole still glides the RENDER smoothly — while
     * small errors ease in at half rate, averaging flicker out. Holds inside
     * [deadband].
     */
    fun chaseToward(current: Float, reading: Float, deadband: Float): Float {
        require(deadband >= 0f)
        if (!current.isFinite()) return if (reading.isFinite()) reading else 0f
        if (!reading.isFinite()) return current
        val err = reading - current
        if (kotlin.math.abs(err) <= deadband) return current
        val alpha = if (kotlin.math.abs(err) > 1f) 1f else 0.5f
        return current + err * alpha
    }

    const val MAX_SAMPLES = 65_536
    private const val MIN_SAMPLES = 64
    /** Normalized sensor level treated as clipped (white level minus a small black/noise margin). */
    internal const val CLIP_LEVEL = 0.97f
    /** Lowest / highest correction any path may apply; viewfinders clamp to the same range. */
    const val MIN_CORRECTION_EV = SceneExposureModel.EV_MIN
    const val MAX_CORRECTION_EV = SceneExposureModel.EV_MAX
    private const val LOW_KEY_SCENE_EV100 = 5.0
    private const val LN_2 = 0.6931471805599453
}
