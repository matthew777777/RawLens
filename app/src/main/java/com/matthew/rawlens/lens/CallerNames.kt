// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * App names worth opening the camera under: phones give some lenses and sizes only to their own camera app or to apps on a
 * list. The list is searched on the phone itself; names that helped on other phones come after it.
 */
internal object CallerNames {
    /** Qualcomm's and LineageOS's lists of apps that see every camera, and the maker's camera app. */
    private val PROPERTY = Regex("""^\[([^]]*(?:aux\.packagelist|privapp\.list|oem_camera_package))]: \[([^]]*)]""", RegexOption.MULTILINE)
    /** A list in a camera config file, e.g. Xiaomi's "miviAppWhiteList"; lists for code scanning are no help. */
    private val LIST = Regex(""""((?!Scan)[A-Za-z_]*(?:white|allow)_?list)"""", RegexOption.IGNORE_CASE)
    private val PACKAGE = Regex(""""((?:[a-z][a-z0-9_]*\.)+[a-zA-Z][A-Za-z0-9_]*)"""")
    private const val LIST_CHARS = 3000

    /** Names that opened more on phones of these makers (GCam and SCAMERA users, our testers). */
    private fun known(maker: String): List<String> = when (maker.lowercase()) {
        "xiaomi", "redmi", "poco" -> listOf("com.android.camera", "com.xiaomi.scanner", "com.ss.android.ugc.aweme")
        "oppo", "oneplus", "realme" -> listOf("com.oplus.camera", "com.meitu.meiyancamera", "com.ss.android.ugc.aweme", "com.fintech.life", "org.codeaurora.snapcam")
        "samsung" -> listOf("com.sec.android.app.camera", "com.samsung.android.scan3d", "com.samsung.android.ruler")
        else -> listOf("com.android.camera", "org.codeaurora.snapcam", "com.ss.android.ugc.aweme")
    }

    /** Pure: names in the system properties [getprop] prints. */
    fun inProperties(getprop: String): List<String> = PROPERTY.findAll(getprop)
        .flatMap { it.groupValues[2].split(',') }.map(String::trim).filter { '.' in it && ' ' !in it }.distinct().toList()

    /** Pure: names on the app lists of a camera config [text]. */
    fun inConfig(text: String): List<String> = LIST.findAll(text).flatMap { m ->
        val from = m.range.last + 1
        val part = text.substring(from, minOf(text.length, from + LIST_CHARS)).substringBefore(']')
        // Screens of an app ("...LoginActivity") are not app names.
        PACKAGE.findAll(part).map { it.groupValues[1] }.filter { n -> n.split('.').none { it.first().isUpperCase() } }
    }.distinct().toList()

    /**
     * Pure: what to try, best first. [own] = the phone's own camera apps, [listed] = found on the phone, [off] = switched off by
     * the person; no other name takes its place.
     */
    fun plan(maker: String, own: List<String>, listed: List<String>, self: String, most: Int = 6, off: Set<String> = emptySet()): List<String> {
        val known = known(maker)
        // A list can be long and mostly about chat apps: known names on it first, then two others.
        return (own + known.filter { it in listed } + known.take(2) + listed.filter { it !in known }.take(2) + known)
            .filter { it != self }.distinct().take(most).filter { it !in off }
    }
}
