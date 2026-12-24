// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.pow

/**
 * User strength for the HAL lens-shading (vignetting) correction map, applied
 * where every Camera2 map is read (stills, DNG GainMap, bursts, viewfinder,
 * video). Some HALs (e.g. realme RMX5011) already flatten RAW yet still return
 * a full map, which then over-corrects (dark centre, bright corners).
 *
 * Strength scales the correction in stops: gain' = gain^s. 0 = off (identity
 * map), 1 = HAL map as returned, up to [MAX] for more.
 */
internal object LensShadingStrength {
    const val PREFERENCE_KEY = "lens_shading_strength_pct"
    const val DEFAULT_PCT = 100
    const val MAX_PCT = 150

    @Volatile var strength: Float = 1f

    /** Per-lens strength key (settings key, virtual lenses included); falls back to the global value. */
    fun keyFor(lens: String) = "$PREFERENCE_KEY:$lens"

    fun percentFor(prefs: android.content.SharedPreferences, lens: String?): Int =
        (lens?.let { prefs.getInt(keyFor(it), -1) }?.takeIf { it >= 0 }
            ?: prefs.getInt(PREFERENCE_KEY, DEFAULT_PCT)).coerceIn(0, MAX_PCT)

    /** Called when a lens opens: its own strength becomes the live one. */
    fun loadFor(context: android.content.Context, lens: String?) =
        setPercent(percentFor(context.getSharedPreferences(SettingsBackup.STORE_MAIN, android.content.Context.MODE_PRIVATE), lens))

    fun setPercent(pct: Int) {
        strength = pct.coerceIn(0, MAX_PCT) / 100f
    }

    /** True when the HAL map is not used unchanged (DngCreator would write it verbatim). */
    val modified: Boolean get() = strength != 1f ||
        LensShadingAuto.currentLens?.let(LensShadingAuto::preShaded) == true

    /** In-place: Camera2 gain factors raised to [strength] (kept >= 1 for >= 1 inputs). */
    fun apply(gains: FloatArray): FloatArray {
        // Auto: the open lens delivers pre-shaded RAW (LensShadingAuto) -> no map at any site.
        LensShadingAuto.currentLens?.let { if (LensShadingAuto.preShaded(it)) { gains.fill(1f); return gains } }
        return scale(gains)
    }

    /** [strength] only, for a frame whose own lens was already checked (it may not be the open one). */
    fun scale(gains: FloatArray): FloatArray {
        // Camera2 gains are >= 1; a HAL map below that is only normalized differently. Keep its shape
        // (readers drop or refuse a map with a gain under 1).
        val min = gains.minOrNull() ?: return gains
        if (min > 0f && min < 1f && gains.all { it.isFinite() }) {
            for (i in gains.indices) gains[i] = (gains[i] / min).coerceAtLeast(1f)
        }
        val s = strength
        if (s == 1f) return gains
        for (i in gains.indices) {
            val g = gains[i]
            gains[i] = when {
                !g.isFinite() || g <= 0f -> g
                s == 0f -> 1f
                else -> g.toDouble().pow(s.toDouble()).toFloat()
            }
        }
        return gains
    }
}
