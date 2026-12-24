// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences

/**
 * Settings -> Remosaic "Noise removal": how strongly the HGF-U networks clean single photos. They take the frame's
 * measured noise as an input, so telling them a multiple of it trades fine detail for less noise.
 */
internal object HgfNoise {
    /** [scale]: noise variance told to the network / measured (tools/demosaic/hgf/detail_u.py CKPT@SCALE). */
    enum class Level(val label: String, val scale: Float) { LOW("Low", 1f), MEDIUM("Medium", 2f), HIGH("High", 4f) }

    const val PREFERENCE_KEY = "hgf_noise_removal"
    val DEFAULT = Level.MEDIUM

    /** Hands the scale to the 200 MP root worker, which runs in a process of its own. */
    const val REQUEST_FILE = "hgfu-noise-request"

    @Volatile var level: Level = DEFAULT

    fun fromPreference(name: String?): Level = Level.entries.find { it.name == name } ?: DEFAULT
    fun load(preferences: SharedPreferences) { level = fromPreference(preferences.getString(PREFERENCE_KEY, null)) }

    /** The worker's side: anything but a known scale means "as measured". */
    @JvmStatic fun parseScale(text: String): Float = text.trim().toFloatOrNull()?.takeIf { v -> Level.entries.any { it.scale == v } } ?: 1f
}
