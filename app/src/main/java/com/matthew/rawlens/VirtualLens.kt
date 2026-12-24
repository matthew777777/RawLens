// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/**
 * A user-made switcher entry layered on a real camera route: same camera ID, its own
 * name, description and per-lens settings (vendor keys, RAW size/format, DNG overrides,
 * PROGRAM profile). Settings stores key it by [settingsKey] instead of the camera ID.
 */
data class VirtualLens(
    val id: String,
    val baseCameraId: String,
    /** Big text on the switcher disc, e.g. "1×". */
    val zoom: String,
    /** Small second line on the disc, e.g. "NIGHT". */
    val tag: String,
    val description: String = ""
) {
    val settingsKey: String get() = settingsKeyOf(id)
    val switcherLabel: String get() = when {
        zoom.isBlank() -> tag.ifBlank { "Custom" }
        tag.isBlank() -> zoom
        else -> "$zoom · $tag"
    }

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("base", baseCameraId).put("zoom", zoom)
        .put("tag", tag).put("description", description)

    companion object {
        const val READOUT_PREFIX = "virtual:"
        fun settingsKeyOf(id: String) = "$READOUT_PREFIX$id"
        fun idFromReadout(readout: String?): String? =
            readout?.takeIf { it.startsWith(READOUT_PREFIX) }?.removePrefix(READOUT_PREFIX)

        fun fromJson(json: JSONObject): VirtualLens? {
            val id = json.optString("id").takeIf { it.isNotBlank() } ?: return null
            val base = json.optString("base").takeIf { it.isNotBlank() } ?: return null
            return VirtualLens(
                id, base,
                json.optString("zoom").take(MAX_ZOOM),
                json.optString("tag").take(MAX_TAG),
                json.optString("description").take(MAX_DESCRIPTION)
            )
        }

        const val MAX_ZOOM = 6
        const val MAX_TAG = 10
        const val MAX_DESCRIPTION = 120
    }
}

/**
 * Lenses that need a [LensRecipe] are kept in a list of their own ([KEY_SPECIAL]): a RawLens from before recipes does
 * not read it, so it leaves such a lens out instead of taking wrong pictures with it.
 */
class VirtualLensStore(context: Context) {
    private val preferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    init { LensRecipe.stored = LensRecipe.parse(preferences.getString(KEY_RECIPES, null)) }

    @Synchronized fun all(): List<VirtualLens> =
        read(KEY_LENSES) + read(KEY_SPECIAL).filter { it.settingsKey in LensRecipe.stored }

    private fun read(key: String): List<VirtualLens> {
        val raw = preferences.getString(key, null) ?: return emptyList()
        return runCatching {
            val array = JSONArray(raw)
            (0 until array.length()).mapNotNull { VirtualLens.fromJson(array.getJSONObject(it)) }
        }.getOrDefault(emptyList())
    }

    fun get(id: String?): VirtualLens? = id?.let { wanted -> all().firstOrNull { it.id == wanted } }

    /** Keeps the lens's recipe while it stays on its camera. */
    @Synchronized fun save(lens: VirtualLens) {
        val before = (read(KEY_LENSES) + read(KEY_SPECIAL)).firstOrNull { it.id == lens.id }
        save(lens, LensRecipe.stored[lens.settingsKey]?.takeIf { before?.baseCameraId == lens.baseCameraId })
    }

    @Synchronized internal fun save(lens: VirtualLens, recipe: LensRecipe?) {
        val special = recipe?.needed == true
        fun placed(key: String, here: Boolean): List<VirtualLens> {
            val list = read(key).toMutableList()
            val at = list.indexOfFirst { it.id == lens.id }
            when {
                here && at >= 0 -> list[at] = lens
                here -> list += lens
                at >= 0 -> list.removeAt(at)
            }
            return list
        }
        write(placed(KEY_LENSES, !special), placed(KEY_SPECIAL, special),
            if (special) LensRecipe.stored + (lens.settingsKey to recipe!!) else LensRecipe.stored - lens.settingsKey)
    }

    /** A camera route of its own (no virtual lens) goes back to an ordinary lens. */
    @Synchronized internal fun forgetRecipe(key: String) {
        if (key in LensRecipe.stored) write(read(KEY_LENSES), read(KEY_SPECIAL), LensRecipe.stored - key)
    }

    @Synchronized fun delete(id: String) {
        write(read(KEY_LENSES).filterNot { it.id == id }, read(KEY_SPECIAL).filterNot { it.id == id },
            LensRecipe.stored - VirtualLens.settingsKeyOf(id))
        if (activeId() == id) setActive(null)
    }

    /** The virtual lens currently chosen in the switcher, or null for the plain route. */
    fun activeId(): String? = preferences.getString(KEY_ACTIVE, null)

    fun setActive(id: String?) {
        preferences.edit().apply { if (id == null) remove(KEY_ACTIVE) else putString(KEY_ACTIVE, id) }.apply()
    }

    /** Active virtual lens when it sits on [cameraId]. */
    fun activeOn(cameraId: String?): VirtualLens? =
        get(activeId())?.takeIf { cameraId != null && it.baseCameraId == cameraId }

    fun newId(): String = java.lang.Long.toString(System.currentTimeMillis(), 36)

    private fun write(plain: List<VirtualLens>, special: List<VirtualLens>, recipes: Map<String, LensRecipe>) {
        fun text(list: List<VirtualLens>) = JSONArray().also { array -> list.forEach { array.put(it.toJson()) } }.toString()
        LensRecipe.stored = recipes
        preferences.edit().putString(KEY_LENSES, text(plain)).apply {
            if (special.isEmpty()) remove(KEY_SPECIAL) else putString(KEY_SPECIAL, text(special))
            if (recipes.isEmpty()) remove(KEY_RECIPES) else putString(KEY_RECIPES, LensRecipe.toJson(recipes))
        }.apply()
    }

    companion object {
        const val PREFS_NAME = "rawlens_virtual_lenses"
        private const val KEY_LENSES = "lenses"
        private const val KEY_SPECIAL = "lenses_special"
        private const val KEY_RECIPES = "recipes"
        private const val KEY_ACTIVE = "active"

        /**
         * This store's content for a file: lenses that a built-in profile knows how to drive get that knowledge as a
         * recipe ([builtIn]: camera ID, settings key), because the phone that reads the file may not have the profile.
         * [plainRoutes] = selected cameras, whose own route can be such a lens too. Pure, unit-tested.
         */
        internal fun forExport(values: Map<String, *>, plainRoutes: Set<String>, builtIn: (String, String) -> LensRecipe?): Map<String, Any?> {
            fun list(key: String): List<Map<*, *>> = (values[key] as? String)?.let { raw ->
                runCatching { (VendorKeyJson.parseObject("{\"l\":$raw}")["l"] as? List<*>).orEmpty().filterIsInstance<Map<*, *>>() }.getOrNull() }.orEmpty()
            val recipes = HashMap(LensRecipe.parse(values[KEY_RECIPES] as? String))
            val lenses = list(KEY_LENSES) + list(KEY_SPECIAL)
            for (lens in lenses) {
                val key = VirtualLens.settingsKeyOf("${lens["id"]}")
                builtIn("${lens["base"]}", key)?.let { recipes[key] = it }
            }
            for (id in plainRoutes) builtIn(id, id)?.let { recipes[id] = it }
            if (recipes.isEmpty()) return values
            val (special, plain) = lenses.partition { VirtualLens.settingsKeyOf("${it["id"]}") in recipes }
            fun text(list: List<Map<*, *>>) = list.joinToString(",", "[", "]") { lens ->
                lens.entries.joinToString(",", "{", "}") { (k, v) -> "\"${VendorKeyJson.esc("$k")}\":\"${VendorKeyJson.esc("$v")}\"" } }
            return values + mapOf(KEY_LENSES to text(plain), KEY_SPECIAL to text(special), KEY_RECIPES to LensRecipe.toJson(recipes))
        }

        /** Throws when a file holds a lens this version could not use rightly. */
        internal fun checkImport(values: Map<String, *>) { LensRecipe.parse(values[KEY_RECIPES] as? String, strict = true) }
    }
}
