// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences

/**
 * "MFSR v2 Lab" (Settings -> Merge, hidden by default like the other labs): switches and strengths of tools/merge/mfsrv2.
 * Defaults are the values in its code; only what the user changed is stored (`mfsrv2_lab_<key>`) and passed on, so an
 * untouched lab is exactly the normal merge.
 */
internal object Mfsrv2Tuning {
    enum class Entry(
        val label: String, val help: String, val isSwitch: Boolean,
        val min: Float, val max: Float, val step: Float, val default: Float,
        /** The native switch for a changed value. */
        private val native: (Float) -> String,
    ) {
        GUARD("Checker guard strength", "Auto output only. How strongly the safer merge replaces places with a checker or zipper. Lower keeps more raw detail and more checker.",
            false, 0f, 1f, .05f, 1f, { "MFSRV2_GUARD=${Math.round(it * 100)}" }),
        COLOUR_RANGE("Thin-line colour fix", "Auto output only. Removes false colour dashes along twigs and wires. Thin coloured lines get slightly paler.",
            true, 0f, 1f, 1f, 1f, { "MFSRV2_NO_COLOUR_RANGE=1" }),
        KERNELNET("Learned kernels", "A small network shapes the merge for each place in the picture: less noise, same detail. Off uses the fixed rule. Not used for CFA RAW.",
            true, 0f, 1f, 1f, 1f, { "MFSRV2_NO_KERNELNET=1" }),
        K_DETAIL("Kernel size in detail ×", "Lower is sharper with more noise and checker, higher is softer.",
            false, .6f, 1.6f, .05f, 1f, { "MFSRV2_KDET_X=${number(.72f * it)}" }),
        K_DENOISE("Kernel size in flat areas ×", "Higher is smoother in skies and walls.",
            false, .6f, 1.6f, .05f, 1f, { "MFSRV2_KDEN_X=${number(1.3f * it)}" }),
        COLOUR_DENOISE("Colour noise removal", "Cleans coloured noise. Off also turns off the texture controls and the night cleaner below.",
            true, 0f, 1f, 1f, 1f, { "MFSRV2_NO_CHROMA=1" }),
        COLOUR_STRENGTH("Colour noise strength", "Higher removes more coloured noise and may dull small coloured details.",
            false, .5f, 6f, .25f, 2f, { "MFSRV2_CD_STRENGTH=${number(it)}" }),
        TEXTURE_DETAIL("Texture kept", "How much fine texture comes back after noise removal. Higher looks more natural and grainier.",
            false, 0f, 2f, .1f, 1f, { "MFSRV2_TEX_DETAIL=${number(it)}" }),
        TEXTURE_COLOUR("Colour texture kept", "The same for fine colour.",
            false, 0f, 1f, .05f, .5f, { "MFSRV2_TEX_COLOUR=${number(it)}" }),
        LUMA("Brightness noise removal", "Extra noise removal for dark scenes. Slower, and can look smooth.",
            true, 0f, 1f, 1f, 0f, { "MFSRV2_LUMA=1" }),
        LUMA_STRENGTH("Brightness noise strength", "Works only with the switch above.",
            false, .25f, 2f, .05f, 1f, { "MFSRV2_LUMA_X=${number(it)}" }),
        NIGHT("Night cleaner", "Removes coloured patches and rough noise in dark places and leaves an even film grain. The finest dark detail gets slightly softer. Bright places stay as they are.",
            true, 0f, 1f, 1f, 0f, { "MFSRV2_NIGHT=1" }),
        NIGHT_COLOUR("Night cleaner: colour patches", "Works only with the night cleaner on. Higher removes more coloured patches and may dull faint colours in the dark.",
            false, .25f, 3f, .25f, 1f, { "MFSRV2_NIGHT_COLOUR=${number(it)}" }),
        NIGHT_GRAIN("Night cleaner: grain", "Works only with the night cleaner on. 0 is smooth, higher is grainier.",
            false, 0f, 2f, .1f, 1f, { "MFSRV2_NIGHT_GRAIN=${number(it)}" }),
        TRACK("Follow motion through the burst", "Fixes wrong alignment on repeating patterns and moving things. Off is faster.",
            true, 0f, 1f, 1f, 1f, { "MFSRV2_NO_TRACK=1" }),
        FAST_ALIGN("Fast alignment", "Off aligns at full size: slower, slightly better on fine repeating patterns.",
            true, 0f, 1f, 1f, 1f, { "MFSRV2_ALIGN_HALF=0" });

        val key: String get() = "mfsrv2_lab_" + name.lowercase()

        /** Null at the default: the native code then uses its own value. */
        internal fun switchFor(v: Float): String? = if (kotlin.math.abs(v - default) < step / 2) null else native(v)
    }

    const val KEY_SHOW_LAB = "mfsrv2_lab_visible"

    private fun number(v: Float) = String.format(java.util.Locale.US, "%.4f", v)

    fun prefs(context: Context): SharedPreferences = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)

    fun value(prefs: SharedPreferences, e: Entry): Float = prefs.getFloat(e.key, e.default).coerceIn(e.min, e.max)

    fun set(prefs: SharedPreferences, e: Entry, v: Float) =
        prefs.edit().apply { if (e.switchFor(v) == null) remove(e.key) else putFloat(e.key, v) }.apply()

    fun resetAll(prefs: SharedPreferences) = prefs.edit().apply { Entry.entries.forEach { remove(it.key) } }.apply()

    fun switches(context: Context): List<String> = prefs(context).let { p -> Entry.entries.mapNotNull { it.switchFor(value(p, it)) } }

    fun format(e: Entry, v: Float): String = if (e.isSwitch) (if (v >= .5f) "on" else "off") else String.format(java.util.Locale.US, "%.2f", v)
}
