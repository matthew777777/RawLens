// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences
import kotlin.math.roundToInt

/** The look panel's curve sliders for Encoded Video, each -1..1 with 0 = untouched. */
data class VideoTone(val contrast: Float = 0f, val highlights: Float = 0f, val shadows: Float = 0f)

/**
 * Contrast, highlights, shadows and brilliance are one luma curve in the record shaders
 * (`applyTone`), so they cost no more than brilliance alone did.
 */
internal object VideoToneCurve {
    private const val RANGE = 0.8f
    /** Slope the curve keeps at black and white, so tones never swap order. */
    private const val MIN_SLOPE = 0.05f

    /** `applyTone`'s (shadows, highlights, contrast). Brilliance alone is (b, -0.7b, b). */
    fun coefficients(brilliance: Float, tone: VideoTone): FloatArray {
        val contrast = tone.contrast + brilliance
        val shadows = (RANGE * tone.shadows + brilliance).coerceAtLeast(0.5f * contrast - 1f + MIN_SLOPE)
        val highlights = (RANGE * tone.highlights - 0.7f * brilliance).coerceAtMost(1f - MIN_SLOPE - 0.5f * contrast)
        return floatArrayOf(shadows, highlights, contrast)
    }

    /** CPU twin of the shader curve on gamma-2.2 luma. */
    fun apply(y: Float, t: FloatArray): Float {
        val iy = 1f - y
        return (y + y * iy * (t[0] * iy * iy + t[1] * y * y + t[2] * (y - 0.5f))).coerceIn(0f, 1f)
    }
}

/**
 * What the idle viewfinder needs to show what a take will record: the grade, the profile encode
 * and the monitor LUT, the same as the take monitor presents.
 */
internal class VideoVfLook(
    profile: EncodedVideoProfile,
    look: VideoLook,
    /** Monitor LUT with its intensity baked in; S-Log3 only. */
    val lut: PhotoLutLook? = null,
    /** The built-in S-Log3 to BT.709 assist: exactly the BT.709 encode of the same picture. */
    technical: Boolean = false,
) {
    val gainEv = look.gainEv
    /** Log footage is not auto-exposed by the recorder. */
    val log = profile == EncodedVideoProfile.SLOG3
    private val grade = floatArrayOf(look.saturation, look.vibrance,
        (if (technical) EncodedVideoProfile.BT709 else profile).wireId.toFloat(), 0f)
    private val tone = VideoToneCurve.coefficients(look.brilliance, look.tone)

    /** GL worker, program current. */
    fun bind(modeLocation: Int, gradeLocation: Int, toneLocation: Int) {
        android.opengl.GLES20.glUniform1i(modeLocation, 3)
        android.opengl.GLES20.glUniform4fv(gradeLocation, 1, grade, 0)
        android.opengl.GLES20.glUniform3fv(toneLocation, 1, tone, 0)
    }
}

/** Everything the video look panel's Tone tab edits; stored values apply to the running take too. */
internal data class VideoLook(
    val gainEv: Float = 0f,
    val tone: VideoTone = VideoTone(),
    val saturation: Float = VfVideoGrade.DEFAULT_SATURATION,
    val vibrance: Float = VfVideoGrade.DEFAULT_VIBRANCE,
    val brilliance: Float = VfVideoGrade.DEFAULT_BRILLIANCE,
) {
    fun applyTo(recorder: EncodedVideoRecorder) {
        recorder.exposureEv = gainEv
        recorder.tone = tone
        recorder.saturation = saturation
        recorder.vibrance = vibrance
        recorder.brilliance = brilliance
    }

    fun save(e: SharedPreferences.Editor): SharedPreferences.Editor = e
        .putFloat(MainActivity.KEY_ENCODED_VIDEO_GAIN, gainEv)
        .putFloat(KEY_CONTRAST, tone.contrast)
        .putFloat(KEY_HIGHLIGHTS, tone.highlights)
        .putFloat(KEY_SHADOWS, tone.shadows)
        .putFloat(MainActivity.KEY_ENCODED_VIDEO_SATURATION, saturation)
        .putFloat(MainActivity.KEY_ENCODED_VIDEO_VIBRANCE, vibrance)
        .putFloat(MainActivity.KEY_ENCODED_VIDEO_BRILLIANCE, brilliance)

    companion object {
        const val KEY_CONTRAST = "encoded_video_contrast"
        const val KEY_HIGHLIGHTS = "encoded_video_highlights"
        const val KEY_SHADOWS = "encoded_video_shadows"

        fun loadTone(p: SharedPreferences): VideoTone {
            fun read(key: String) = p.getFloat(key, 0f).takeIf(Float::isFinite)?.coerceIn(-1f, 1f) ?: 0f
            return VideoTone(read(KEY_CONTRAST), read(KEY_HIGHLIGHTS), read(KEY_SHADOWS))
        }
    }
}

/** The video look panel's sliders in order, each -1..1 with 0 = untouched. */
internal enum class VideoControl(val label: String, val zone: ToneZone?) {
    BRIGHTNESS("Brightness", ToneZone.MIDTONES),
    CONTRAST("Contrast", null),
    HIGHLIGHTS("Highlights", ToneZone.HIGHLIGHTS),
    SHADOWS("Shadows", ToneZone.SHADOWS),
    COLOUR("Colour", null),
    VIBRANCE("Vibrance", null),
    BRILLIANCE("Brilliance", null);

    fun read(l: VideoLook): Float = when (this) {
        BRIGHTNESS -> l.gainEv / GAIN_UNIT_EV
        CONTRAST -> l.tone.contrast
        HIGHLIGHTS -> l.tone.highlights
        SHADOWS -> l.tone.shadows
        COLOUR -> l.saturation - 1f
        VIBRANCE -> l.vibrance
        BRILLIANCE -> l.brilliance
    }.coerceIn(-1f, 1f)

    fun write(l: VideoLook, v: Float): VideoLook = when (this) {
        BRIGHTNESS -> l.copy(gainEv = v * GAIN_UNIT_EV)
        CONTRAST -> l.copy(tone = l.tone.copy(contrast = v))
        HIGHLIGHTS -> l.copy(tone = l.tone.copy(highlights = v))
        SHADOWS -> l.copy(tone = l.tone.copy(shadows = v))
        COLOUR -> l.copy(saturation = 1f + v)
        VIBRANCE -> l.copy(vibrance = v)
        BRILLIANCE -> l.copy(brilliance = v)
    }

    /** Slider position. Brightness is the recorder's gain in 0.1 EV steps, which reaches +4 EV. */
    fun step(l: VideoLook): Int = if (this == BRIGHTNESS) {
        ((l.gainEv - GAIN_MIN_EV) * 10f).roundToInt().coerceIn(0, GAIN_STEPS)
    } else (read(l) * 100f).roundToInt() + 100

    fun gain(step: Int): Float = GAIN_MIN_EV + step / 10f

    fun atStep(l: VideoLook, step: Int): VideoLook =
        if (this == BRIGHTNESS) l.copy(gainEv = gain(step)) else write(l, (step - 100) / 100f)

    companion object {
        const val GAIN_STEPS = 60
        private const val GAIN_MIN_EV = -2f
        /** A drag to the end of the picture's brightness is this many stops. */
        private const val GAIN_UNIT_EV = 2f

        fun of(zone: ToneZone): VideoControl = entries.first { it.zone == zone }
    }
}
