// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.json.JSONObject

/**
 * What the camera knew at the press and the frames do not say: exposure mode, EV dial, focus point and night light.
 * Stored in a photo burst's CRAW, so an offline merge develops it as the camera would have.
 */
internal data class PressDevelop(
    val mode: CaptureExposureMode,
    /** Share of the scene meter this phone applies in P and S ([DeviceLensProfiles.programMeterStrength]). */
    val programStrength: Float = 1f,
    val biasEv: Double = 0.0,
    val maxLiftEv: Double = SceneExposureModel.EV_MAX,
    val focus: Pair<Float, Float>? = null,
    /** Scene light of a Night press in lux; NaN when unknown. */
    val nightLux: Float = Float.NaN,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("exposureMode", mode.name)
        put("programStrength", programStrength.toDouble())
        put("biasEv", biasEv)
        put("maxLiftEv", maxLiftEv)
        focus?.let { put("focusX", it.first.toDouble()); put("focusY", it.second.toDouble()) }
        if (nightLux.isFinite()) put("nightLux", nightLux.toDouble())
    }

    /** Night develops with its own night look or Night Sight tone mapping; every other mode with neither. */
    fun look(settings: JpegOutputSettings): JpegOutputSettings {
        if (mode != CaptureExposureMode.NIGHT) return settings.copy(nightToneMapping = false)
        // Night Sight tone mapping: darkness comes from the tone mapping, not the meter.
        val toneMap = settings.nightModeToneMapping
        return settings.copy(
            sceneMeterNightLook = if (toneMap) 0f else settings.nightModeNightLook,
            nightToneMapping = toneMap,
            nightToneMapLux = if (toneMap) nightLux else Float.NaN
        )
    }

    /** [look] = the settings after [look]. */
    fun development(look: JpegOutputSettings, denoise: DenoiseSettings) = RawDevelopmentSettings(
        denoise = denoise,
        adaptiveExposureStrength = adaptivePreviewStrength(mode, look, programStrength),
        adaptiveExposureTuning = AdaptiveExposureTuning.fromOutputSettings(look, focus, biasEv, maxLiftEv)
    )

    companion object {
        /** Member of the CRAW container metadata. */
        const val KEY = "rawlensPress"

        /** Null for takes from other apps and older versions: they develop as an Auto photo. */
        fun from(container: String): PressDevelop? = runCatching {
            val json = JSONObject(container).optJSONObject(KEY) ?: return null
            val mode = CaptureExposureMode.entries.firstOrNull { it.name == json.optString("exposureMode") } ?: return null
            fun number(key: String, fallback: Double) = json.optDouble(key, fallback).takeIf(Double::isFinite) ?: fallback
            PressDevelop(mode, number("programStrength", 1.0).toFloat().coerceIn(0f, 1f), number("biasEv", 0.0),
                number("maxLiftEv", SceneExposureModel.EV_MAX),
                if (json.has("focusX") && json.has("focusY"))
                    number("focusX", 0.5).toFloat() to number("focusY", 0.5).toFloat() else null,
                json.optDouble("nightLux", Double.NaN).toFloat())
        }.getOrNull()
    }
}
