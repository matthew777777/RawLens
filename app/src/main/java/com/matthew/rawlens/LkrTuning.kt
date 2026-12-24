// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences

/**
 * "LK-R Lite v2 Lab": the tuning values that change a v2 merge, exposed in Settings -> Merge behind a
 * hidden-by-default switch. Indices are those of `lkrl_tuning.h` (tools/merge/lkr-lite; the CLI takes the same
 * table as --tune INDEX=VALUE). The table's other entries steer Lite's own solver only: on v2 they change no
 * pixel (each one tried on day, night and fine-pattern crops at 1x and 2x, 2026-12-22), so they have no row and a
 * value stored for them earlier is not sent. Defaults are NOT duplicated here: the sliders show
 * [LkrBridge.nativeTuningDefaults], and only values the user changed are stored (prefs `lkr_lab_<key>`) and sent;
 * every other entry goes over as NaN = "keep the code default".
 */
internal object LkrTuning {
    enum class Kind { SWITCH, INT, FLOAT }

    /** One row: native index, label, help line, range and slider step. */
    enum class Entry(
        val index: Int,
        val label: String,
        val help: String,
        val kind: Kind,
        val min: Float = 0f,
        val max: Float = 1f,
        val step: Float = 1f
    ) {
        V2_FRAME_CHECK(32, "Motion tolerance", "How much a frame may differ before it is left out, × the automatic limit. Lower = fewer ghosts, more noise around moving things.", Kind.FLOAT, .3f, 3f, .05f),
        V2_FINE_PATTERN(33, "Fine pattern tolerance", "Keeps still frames on patterns as fine as the pixels (perforated metal, mesh), × the default. 0 = off.", Kind.FLOAT, 0f, 2f, .05f),
        V2_CONTRAST(31, "Fine contrast", "Crispness of the finest detail, × the default. 0 = off.", Kind.FLOAT, 0f, 2f, .05f),
        V2_CLEAN_LUMA(28, "Noise removal: brightness", "× the strength measured for each photo. 0 = off.", Kind.FLOAT, 0f, 3f, .05f),
        V2_CLEAN_COLOUR(29, "Noise removal: colour", "× the strength measured for each photo. 0 = off.", Kind.FLOAT, 0f, 3f, .05f),
        V2_GRAIN(30, "Grain kept in noise", "Fine texture left in noisy areas, × the default. 0 = smoothest.", Kind.FLOAT, 0f, 2f, .05f),
        LOOK_DAY_GRAIN(5, "Look: day grain", "Fine grain returned in daylight.", Kind.FLOAT, 0f, 1f, .01f),
        LOOK_NIGHT_GRAIN(6, "Look: night grain", "Fine grain returned at night.", Kind.FLOAT, 0f, 1f, .01f),
        LOCAL_MOTION(14, "Local motion", "Per-16px-block motion (wind, parallax).", Kind.SWITCH),
        TILE_LK(17, "Per-tile alignment", "Align each tile on its own (sharp corners).", Kind.SWITCH),
        NOTCH(21, "Bayer pattern filter", "Removes zipper / grid patterns.", Kind.SWITCH),
        CLIP(22, "Clipped level", "Raw level treated as clipped.", Kind.FLOAT, .90f, 1f, .005f),
        OVERLAP(25, "Tile overlap", "Overlap between tiles (px).", Kind.INT, 32f, 96f, 2f),
        WORKERS(26, "Parallel tiles", "Tiles solved at once (GPU/CPU overlap).", Kind.INT, 1f, 4f);

        val key: String get() = "lkr_lab_" + name.lowercase()
    }

    /** Must match lkrl::kTuningCount. */
    const val COUNT = 34
    const val KEY_SHOW_LAB = "lkr_lab_visible"

    private var cachedDefaults: FloatArray? = null

    /** Native defaults (single source of truth); null if the library failed to load. */
    fun defaults(): FloatArray? = cachedDefaults ?: runCatching { LkrBridge.nativeTuningDefaults() }
        .getOrNull()?.takeIf { it.size >= COUNT }?.also { cachedDefaults = it }

    fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)

    fun isOverridden(prefs: SharedPreferences, e: Entry) = prefs.contains(e.key)

    fun value(prefs: SharedPreferences, e: Entry): Float? =
        if (prefs.contains(e.key)) prefs.getFloat(e.key, 0f) else defaults()?.get(e.index)

    fun set(prefs: SharedPreferences, e: Entry, v: Float) {
        val d = defaults()?.get(e.index)
        // Back at the code default: forget the override so future default changes apply.
        if (d != null && kotlin.math.abs(v - d) < e.step / 2) prefs.edit().remove(e.key).apply()
        else prefs.edit().putFloat(e.key, v).apply()
    }

    fun resetAll(prefs: SharedPreferences) =
        prefs.edit().apply { prefs.all.keys.filter { it.startsWith("lkr_lab_") && it != KEY_SHOW_LAB }.forEach { remove(it) } }.apply()

    /** Table for [LkrBridge.nativeMerge]: NaN everywhere except user overrides; null if none. */
    fun overrides(context: Context): FloatArray? {
        val p = prefs(context)
        val out = FloatArray(COUNT) { Float.NaN }
        var any = false
        for (e in Entry.entries) if (p.contains(e.key)) { out[e.index] = p.getFloat(e.key, Float.NaN); any = true }
        return if (any) out else null
    }

    fun format(e: Entry, v: Float): String = when (e.kind) {
        Kind.SWITCH -> if (v >= .5f) "on" else "off"
        Kind.INT -> v.toInt().toString()
        Kind.FLOAT -> if (e.step < .01f) String.format(java.util.Locale.US, "%.3f", v)
            else if (e.step < .05f) String.format(java.util.Locale.US, "%.2f", v)
            else String.format(java.util.Locale.US, "%.1f", v)
    }
}
