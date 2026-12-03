// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/**
 * In-app third-party notices, read from assets/licenses/index.json: the same file the
 * checkThirdPartyLicenses Gradle task validates against the runtime dependencies, so
 * the viewer cannot silently fall behind what the APK ships.
 */
internal object ThirdPartyLicenses {
    data class Component(
        val name: String,
        val license: String,
        val copyright: String,
        val url: String,
        val usage: String,
        val texts: List<String>,
    )

    data class Index(val appSummary: String, val appLicense: String, val components: List<Component>)

    private fun JSONArray?.strings(): List<String> =
        if (this == null) emptyList() else List(length()) { getString(it) }

    /** Parses index.json and keeps the entries for [flavor] (entries without "flavor" ship everywhere). */
    fun parse(json: String, flavor: String): Index {
        val root = JSONObject(json)
        val app = root.getJSONObject("app")
        val arr = root.getJSONArray("components")
        val components = (0 until arr.length()).map { arr.getJSONObject(it) }
            .filter { !it.has("flavor") || it.getString("flavor") == flavor }
            .map {
                Component(
                    name = it.getString("name"),
                    license = it.getString("license"),
                    copyright = it.optString("copyright"),
                    url = it.optString("url"),
                    usage = it.optString("usage"),
                    texts = it.optJSONArray("texts").strings(),
                )
            }
        return Index(app.getString("summary"), app.getString("license"), components)
    }

    fun load(context: Context): Index =
        parse(context.assets.open("licenses/index.json").bufferedReader().use { it.readText() }, BuildConfig.FLAVOR)

    /** Header block plus every bundled text for one component, each text read once. */
    fun detail(context: Context, c: Component): String = buildString {
        append(c.name).append("\n")
        append("License: ").append(c.license).append("\n")
        if (c.copyright.isNotEmpty()) append(c.copyright).append("\n")
        if (c.url.isNotEmpty()) append(c.url).append("\n")
        if (c.usage.isNotEmpty()) append("\nUsed for: ").append(c.usage).append("\n")
        for (path in c.texts.distinct()) {
            append("\n――――――――\n")
            append(context.assets.open(path).bufferedReader().use { it.readText() })
        }
    }
}
