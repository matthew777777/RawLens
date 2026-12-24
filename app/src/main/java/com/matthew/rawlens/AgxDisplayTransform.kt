// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.pow

/**
 * CPU golden reference for the SDR display/output boundary.
 *
 * AgX is pinned to Google Filament commit 2a8018f54d5154ceb1bf7005c6c01b13aa70e7ad,
 * filament/src/ToneMapper.cpp SHA-256 1e3212b67f2954721a4336c68fef1904204873835896e25c9ba77f9030aa42cd.
 * Filament's implementation is Apache-2.0 and expects scene-linear Rec.2020. RawLens therefore
 * applies an explicit ACEScg/AP1 D60 -> XYZ D60 -> Bradford D65 -> Rec.2020 D65 transform first.
 */
object AgxDisplayTransform {
    const val REFERENCE_COMMIT = "2a8018f54d5154ceb1bf7005c6c01b13aa70e7ad"
    const val REFERENCE_SHA256 = "1e3212b67f2954721a4336c68fef1904204873835896e25c9ba77f9030aa42cd"
    const val GPU_TOLERANCE = 3e-3f

    /** Returns output-linear sRGB before the one deliberate final display-gamut clip. */
    fun acescgToOutputLinearSrgb(acescg: FloatArray, purityBoost: Float = 1f): FloatArray {
        return acescgToOutputLinearSrgb(
            acescg,
            JpegOutputSettings(agxPurityBoost = purityBoost)
        )
    }

    fun acescgToOutputLinearSrgb(acescg: FloatArray, settings: JpegOutputSettings): FloatArray {
        return acescgToOutputLinear(acescg, REC2020_TO_SRGB, settings.resolvedForPlatform())
    }

    /** Display P3 shares D65 and the sRGB transfer curve, but has wider P3 primaries. */
    fun acescgToOutputLinearDisplayP3(acescg: FloatArray, purityBoost: Float = 1f): FloatArray {
        return acescgToOutputLinearDisplayP3(
            acescg,
            JpegOutputSettings(agxPurityBoost = purityBoost)
        )
    }

    fun acescgToOutputLinearDisplayP3(acescg: FloatArray, settings: JpegOutputSettings): FloatArray {
        return acescgToOutputLinear(acescg, REC2020_TO_DISPLAY_P3, settings.resolvedForPlatform())
    }

    /** Calibrated output primaries before any tone curve or highlight compression. */
    internal fun sceneOutput(acescg: FloatArray, displayP3: Boolean = false): FloatArray =
        map(if (displayP3) REC2020_TO_DISPLAY_P3 else REC2020_TO_SRGB,
            map(ACESCG_TO_REC2020_D65, acescg))

    /**
     * Per-settings constants of the output pipeline, computed once. Per-sample calls then do only
     * pixel maths (the VF LUT bake evaluates ~110k samples per settings change).
     */
    internal class Prepared(input: JpegOutputSettings) {
        val settings = input.resolvedForPlatform()
        val outputMatrix = if (settings.displayP3) REC2020_TO_DISPLAY_P3 else REC2020_TO_SRGB
        val look = ToneLook.values(settings)
        val aces = settings.toneMapper == PhotoToneMapper.ACES_2
        val sigmoidLook = settings.toneLook.bounded()
        val sigmoidParams = SigmoidDisplayTransform.Params.of(sigmoidLook)
        val agxZones = ToneZones.pack(PhotoToneMapper.AGX, sigmoidLook.zones.agx)
        val whiteLog2 = 0f // white at scene-linear 1.0 (the removed "highlight headroom" default)

        fun outputLinear(acescg: FloatArray): FloatArray = acescgToOutputLinear(acescg, outputMatrix, settings, this)

        fun toneBalance(rgb: FloatArray): FloatArray {
            val scale = CameraToneBalance.gain(maxOf(rgb[0], rgb[1], rgb[2]), settings.shadowLift, settings.highlightRecovery, whiteLog2)
            return FloatArray(3) { rgb[it] * scale }
        }
    }

    private fun acescgToOutputLinear(
        inputAcescg: FloatArray,
        outputMatrix: FloatArray,
        settings: JpegOutputSettings,
        prepared: Prepared? = null
    ): FloatArray {
        require(inputAcescg.size == 3 && inputAcescg.all(Float::isFinite))
        val acescg = prepared?.toneBalance(inputAcescg) ?: CameraToneBalance.map(inputAcescg, settings)
        fun pre(rgb: FloatArray) = if (prepared != null) ToneLook.pre(rgb, prepared.look, prepared.aces) else ToneLook.pre(rgb, settings)
        if (settings.toneMapper == PhotoToneMapper.ACES_2) return Aces2DisplayTransform.map(pre(acescg), outputMatrix === REC2020_TO_DISPLAY_P3)
        val sceneRec2020 = map(ACESCG_TO_REC2020_D65, acescg)
        if (settings.toneMapper == PhotoToneMapper.OPENDRT) return OpenDrt.map(sceneRec2020, prepared?.look ?: ToneLook.values(settings), outputMatrix === REC2020_TO_DISPLAY_P3)
        if (settings.toneMapper == PhotoToneMapper.SIGMOID) return map(outputMatrix,
            if (prepared != null) SigmoidDisplayTransform.map(sceneRec2020, prepared.sigmoidLook, prepared.sigmoidParams)
            else SigmoidDisplayTransform.map(sceneRec2020, settings.toneLook))
        // AgX's log domain is non-negative. This is the pinned view-transform domain guard,
        // not the final display-gamut boundary.
        val positiveScene = FloatArray(3) { max(0f, sceneRec2020[it]) }
        // Scene-linear soft shoulder: per-channel exponential compression above the knee.
        // Keeps 0.18 bit-exact, maps 1.0->~0.994, 1.95->~1.49, 16->1.7 asymptote at full
        // strength, so skies keep gradation instead of flattening when exposure pushes
        // tails near white. Strength 0 = pinned Filament AgX only.
        // Must stay in sync with agx_srgb8.glsl agx_base() and VfGpuImport tail.
        val shoulder = (prepared?.settings ?: settings.resolvedForPlatform()).highlightShoulder.coerceIn(0f, 1f)
        val softScene = FloatArray(3) {
            val p = positiveScene[it]
            // Branch on the extremes: p + 1.0*(c-p) is not identity in float
            // arithmetic for large p (cancellation loses the fraction and breaks
            // the highlight plateau monotonicity), so select directly.
            when {
                shoulder >= 1f -> compressHighlight(p)
                shoulder <= 0f -> p
                else -> { val c = compressHighlight(p); p + shoulder * (c - p) }
            }
        }
        var value = softScene
        value = map(AGX_INSET, value)
        val zones = prepared?.agxZones ?: ToneZones.pack(PhotoToneMapper.AGX, settings.toneLook.zones.agx)
        val minimumEv = MIDDLE_GRAY_LOG2 - settings.effectiveAgxShadowEv
        val maximumEv = MIDDLE_GRAY_LOG2 + settings.agxHighlightEv
        val evRange = maximumEv - minimumEv
        for (channel in 0..2) {
            val logValue = log2(max(value[channel], 1e-10f))
            val pivot = settings.effectiveAgxShadowEv / evRange
            val normalized = agxBend((logValue - minimumEv) / evRange, pivot, evRange, zones).coerceIn(0f, 1f)
            value[channel] = (pivot + (normalized - pivot) * settings.agxContrast).coerceIn(0f, 1f)
        }
        value = FloatArray(3) { agxMidtones(contrast(value[it]), zones) }
        if (settings.agxLook == AgxLook.PUNCHY) {
            val luma = dot(value, SRGB_LUMA)
            value = FloatArray(3) { luma + 1.4f * (max(0f, value[it]).pow(1.35f) - luma) }
        }
        val outset = map(AGX_OUTSET, value)
        value = FloatArray(3) { value[it] + settings.agxPurityBoost * (outset[it] - value[it]) }
        value = FloatArray(3) { max(0f, value[it]).pow(2.2f) }
        val mappedLuma = dot(value, REC2020_LUMA)
        if (settings.agxHuePreservation > 0f) {
            val sceneLuma = dot(softScene, REC2020_LUMA)
            if (sceneLuma > 1e-9f) {
                val ratioMapped = FloatArray(3) { softScene[it] * mappedLuma / sceneLuma }
                value = FloatArray(3) {
                    value[it] + settings.agxHuePreservation * (ratioMapped[it] - value[it])
                }
            }
        }
        val gradedLuma = dot(value, REC2020_LUMA)
        value = FloatArray(3) {
            gradedLuma + settings.agxSaturation * (value[it] - gradedLuma)
        }
        value = map(outputMatrix, value)
        value = gamutCompress(value, settings.agxGamutCompression)
        require(value.all(Float::isFinite)) { "AgX produced NaN or infinity" }
        return value
    }

    private fun gamutCompress(value: FloatArray, strength: Float): FloatArray {
        if (strength <= 0f) return value
        val anchor = dot(value, SRGB_LUMA).coerceIn(0f, 1f)
        var boundaryScale = 1f
        value.forEach { channel ->
            val delta = channel - anchor
            if (delta > 0f) boundaryScale = minOf(boundaryScale, (1f - anchor) / delta)
            else if (delta < 0f) boundaryScale = minOf(boundaryScale, -anchor / delta)
        }
        val scale = 1f + strength * (boundaryScale.coerceIn(0f, 1f) - 1f)
        return FloatArray(3) { anchor + scale * (value[it] - anchor) }
    }

    /**
     * Per-channel 1D AgX curve for exposure scopes (waveform/histogram with the
     * view transform applied). This is the achromatic path of [acescgToOutputLinearSrgb]
     * plus the sRGB OETF: for neutral inputs the inset/outset/gamut stages are
     * identity, so `scopeCurve(n)` matches the display-encoded neutral ramp of the
     * full transform. Cross-channel hue work is deliberately skipped: scope data is
     * camera-native linear, not white-balanced ACEScg, so matrixing it would add hue
     * shifts the saved JPEG never has. The curve tracks the user's AgX sliders
     * (contrast, shadow/highlight range, shoulder) via [settings].
     *
     * Must stay in sync with the achromatic path above and agx_srgb8.glsl agx_base().
     */
    fun scopeCurve(inputLinear: Float, settings: JpegOutputSettings = JpegOutputSettings()): Float =
        scopeCurve(inputLinear, Prepared(settings))

    /** [scopeCurve] with per-settings constants hoisted (scope LUT builds run on the camera thread). */
    internal fun scopeCurve(inputLinear: Float, p: Prepared): Float {
        val resolved = p.settings
        if (!inputLinear.isFinite()) return 0f
        val linear = inputLinear * CameraToneBalance.gain(inputLinear, resolved.shadowLift, resolved.highlightRecovery)
        if (resolved.toneMapper == PhotoToneMapper.ACES_2) return scopeOetf(Aces2DisplayTransform.map(ToneLook.pre(floatArrayOf(linear,linear,linear), p.look, true))[0])
        if (resolved.toneMapper == PhotoToneMapper.OPENDRT) return scopeOetf(OpenDrt.map(floatArrayOf(linear, linear, linear), p.look, false)[0])
        if (resolved.toneMapper == PhotoToneMapper.SIGMOID) return scopeOetf(SigmoidDisplayTransform.curve(linear, p.sigmoidParams))
        val positive = max(0f, linear)
        val shoulder = resolved.highlightShoulder.coerceIn(0f, 1f)
        val soft = when {
            shoulder >= 1f -> compressHighlight(positive)
            shoulder <= 0f -> positive
            else -> { val c = compressHighlight(positive); positive + shoulder * (c - positive) }
        }
        val minimumEv = MIDDLE_GRAY_LOG2 - resolved.effectiveAgxShadowEv
        val evRange = resolved.effectiveAgxShadowEv + resolved.agxHighlightEv
        val pivot = resolved.effectiveAgxShadowEv / evRange
        val normalized = agxBend((log2(max(soft, 1e-10f)) - minimumEv) / evRange, pivot, evRange, p.agxZones).coerceIn(0f, 1f)
        val contrasted = (pivot + (normalized - pivot) * resolved.agxContrast).coerceIn(0f, 1f)
        val sigmoid = agxMidtones(contrast(contrasted), p.agxZones)
        val looked = if (resolved.agxLook == AgxLook.PUNCHY)
            sigmoid + 1.4f * (max(0f, sigmoid).pow(1.35f) - sigmoid) else sigmoid
        val displayLinear = max(0f, looked).pow(2.2f).coerceIn(0f, 1f)
        return srgbOetf(displayLinear)
    }

    /** Sampled [scopeCurve] for scope hot loops; index `i` maps linear `i/(size-1)`. */
    fun buildScopeLut(settings: JpegOutputSettings, size: Int = SCOPE_LUT_SIZE, exposureEv: Double = 0.0): FloatArray {
        require(size >= 2)
        val prepared = Prepared(settings)
        val gain = if (exposureEv.isFinite()) 2.0.pow(exposureEv).toFloat() else 1f
        return FloatArray(size) { scopeCurve(it.toFloat() / (size - 1) * gain, prepared) }
    }

    /** LUT lookup for normalized linear 0..1; out-of-range inputs clamp to the ends. */
    fun scopeLutLookup(lut: FloatArray, linear: Double): Float {
        val index = (linear * (lut.size - 1)).toInt().coerceIn(0, lut.size - 1)
        return lut[index]
    }

    /**
     * Lookup into a sensor-normalized LUT. Live scopes bake exposure into
     * buildScopeLut so values above scene-linear 1 reach the tone curve.
     * The optional gain is retained for callers with an unexposed LUT; that
     * lookup saturates at the LUT domain boundary and cannot represent HDR
     * values above it. A null LUT returns the linear sensor value unchanged.
     */
    fun scopeEncode(linear: Double, lut: FloatArray?, exposureGain: Double = 1.0): Double {
        if (lut == null) return linear
        val exposed = if (exposureGain != 1.0) linear * exposureGain else linear
        return scopeLutLookup(lut, exposed).toDouble()
    }

    /** [scopeEncode] between LUT entries: shadows that local tone mapping lifts lie below the first few. */
    fun scopeEncodeSmooth(linear: Double, lut: FloatArray): Double {
        val at = linear.coerceIn(0.0, 1.0) * (lut.size - 1)
        val i = at.toInt().coerceAtMost(lut.size - 2)
        return lut[i] + (lut[i + 1] - lut[i]) * (at - i)
    }

    /**
     * Smallest scene-linear level whose [scopeCurve] encoding reaches [encoded]
     * under [settings]. Lets thresholds (like the meter's broad-mass guard)
     * be stated once in display-encoded terms and re-solved whenever
     * AgX range/contrast/shoulder settings move them in scene-linear space.
     * Bisection over the monotonic [scopeCurve]; targets at/below black return
     * 0, targets above what AgX can render return the scene cap.
     */
    fun invertScopeCurve(encoded: Float, settings: JpegOutputSettings = JpegOutputSettings()): Float {
        require(encoded.isFinite() && encoded in 0f..1f)
        if (encoded <= scopeCurve(0f, settings)) return 0f
        var lo = 0f
        var hi = 1f
        while (hi < SCOPE_INVERT_CAP && scopeCurve(hi, settings) < encoded) {
            lo = hi
            hi *= 2f
        }
        repeat(64) {
            val mid = (lo + hi) / 2f
            if (scopeCurve(mid, settings) < encoded) lo = mid else hi = mid
        }
        return hi
    }

    /** Scene-linear cap for [invertScopeCurve]: far past AgX's range top (~16.3). */
    const val SCOPE_INVERT_CAP = 64f

    const val SCOPE_LUT_SIZE = 1024

    /** Exactly one final display-gamut operation: hard clip in output-linear sRGB. */
    fun finalGamutClip(linearSrgb: FloatArray): FloatArray {
        require(linearSrgb.size == 3 && linearSrgb.all(Float::isFinite))
        return FloatArray(3) { linearSrgb[it].coerceIn(0f, 1f) }
    }

    /** [srgbOetf] for scope curves: non-AgX mappers may overshoot 1 or go NaN; never throw on the camera thread. */
    private fun scopeOetf(v: Float): Float = srgbOetf(if (v.isFinite()) v.coerceIn(0f, 1f) else 0f)

    fun srgbOetf(linear: Float): Float {
        require(linear.isFinite() && linear in 0f..1f)
        return if (linear <= 0.0031308f) 12.92f * linear
        else 1.055f * linear.pow(1f / 2.4f) - 0.055f
    }

    /** Deterministic encoded-space triangular-ish hash dither, centered at zero, amplitude 1 LSB. */
    fun quantizeSrgb8(linearSrgb: FloatArray, x: Int, y: Int): ByteArray {
        val clipped = finalGamutClip(linearSrgb)
        return ByteArray(3) { channel ->
            val encoded = srgbOetf(clipped[channel])
            val dither = (hash01(x, y, channel) - 0.5f) / 255f
            ((encoded + dither) * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
        }
    }

    /** Shadows / highlights: AgX's log curve bent below / above its pivot. Mirrors agx_base(). */
    private fun agxBend(normalized: Float, pivot: Float, evRange: Float, zones: FloatArray): Float =
        if (zones[0] == 0f && zones[1] == 0f) normalized
        else pivot + ToneZones.bend((normalized - pivot) * evRange, zones[0], zones[1]) / evRange

    /** Midtones: power in AgX's look stage, so black and white stay. Mirrors agx_base(). */
    private fun agxMidtones(encoded: Float, zones: FloatArray): Float =
        if (zones[2] == 0f) encoded else max(0f, encoded).pow(1f + zones[2])

    private fun contrast(x: Float): Float {
        val x2 = x * x
        val x4 = x2 * x2
        val x6 = x4 * x2
        return -17.86f * x6 * x + 78.01f * x6 - 126.7f * x4 * x + 92.06f * x4 -
            28.72f * x2 * x + 4.361f * x2 - 0.1718f * x + 0.002857f
    }

    private fun map(matrix: FloatArray, vector: FloatArray) = FloatArray(3) { row ->
        matrix[row * 3] * vector[0] + matrix[row * 3 + 1] * vector[1] +
            matrix[row * 3 + 2] * vector[2]
    }

    private fun dot(left: FloatArray, right: FloatArray): Float =
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]

    private fun hash01(x: Int, y: Int, channel: Int): Float {
        var bits = x * 0x1f123bb5 + y * 0x05491333 + channel * 0x68bc21eb
        bits = bits xor (bits ushr 16)
        bits *= 0x7feb352d
        bits = bits xor (bits ushr 15)
        return (bits ushr 8 and 0x00ffffff) / 16777216f
    }

    private fun log2(value: Float): Float = (ln(value.toDouble()) / LN_2).toFloat()

    /** Scene-linear highlight soft shoulder; keep in sync with GLSL mirrors. */
    fun compressHighlight(value: Float): Float {
        if (!value.isFinite() || value <= HIGHLIGHT_SOFT_KNEE) return value
        val t = (value - HIGHLIGHT_SOFT_KNEE) / HIGHLIGHT_SOFT_SCALE
        return HIGHLIGHT_SOFT_KNEE + HIGHLIGHT_SOFT_SCALE * (1f - kotlin.math.exp(-t.toDouble()).toFloat())
    }

    const val HIGHLIGHT_SOFT_KNEE = 0.9f
    const val HIGHLIGHT_SOFT_SCALE = 0.8f

    private const val MIDDLE_GRAY_LOG2 = -2.473931188f
    private const val LN_2 = 0.6931471805599453
    private val REC2020_LUMA = floatArrayOf(0.2627f, 0.6780f, 0.0593f)
    private val SRGB_LUMA = floatArrayOf(0.2126f, 0.7152f, 0.0722f)

    // Mathematical row-major, column-vector convention.
    private val ACESCG_TO_REC2020_D65 = floatArrayOf(
        1.025877552449f, -0.020020686312f, -0.005775003430f,
        -0.002232441770f, 1.004568990995f, -0.002349522759f,
        -0.005013950857f, -0.025282661381f, 1.030082295555f
    )
    private val AGX_INSET = floatArrayOf(
        0.856627153315983f, 0.0951212405381588f, 0.0482516061458583f,
        0.137318972929847f, 0.761241990602591f, 0.101439036467562f,
        0.11189821299995f, 0.0767994186031903f, 0.811302368396859f
    )
    private val AGX_OUTSET = floatArrayOf(
        1.127100581814437f, -0.110606643096603f, -0.016493938717835f,
        -0.141329763498438f, 1.157823702216272f, -0.016493938717834f,
        -0.141329763498438f, -0.110606643096603f, 1.251936406595040f
    )
    private val REC2020_TO_SRGB = floatArrayOf(
        1.6604910021f, -0.5876411388f, -0.0728498633f,
        -0.1245504745f, 1.1328998971f, -0.0083494226f,
        -0.0181507634f, -0.1005788980f, 1.1187296614f
    )
    private val REC2020_TO_DISPLAY_P3 = floatArrayOf(
        1.343578252570f, -0.282179670449f, -0.061398582051f,
        -0.065297452837f, 1.075787915784f, -0.010490463088f,
        0.002821787226f, -0.019598494598f, 1.016776707234f
    )
}
