// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Tile texts are stored in capitals; on screen they read like the look panel: "AE meter", "Off", "LK-R". */
internal object QuickTileLabel {
    private val acronyms = setOf("HDR", "UHDR", "MFSR", "LK", "ETTR", "AE", "AF", "RAW", "VF", "JPEG", "JXL", "DNG",
        "ZSL", "GPU", "CPU", "BGU", "B&W", "HQ", "ISO", "EV", "WB")
    private val word = Regex("[A-Za-z&]+")
    private val seconds = Regex("(\\d+)S")

    fun pretty(line: String): String {
        seconds.matchEntire(line)?.let { return "${it.groupValues[1]} s" }
        return word.replace(line) { match ->
            val text = match.value
            val start = match.range.first
            when {
                text.length == 1 || text in acronyms || text.any { it.isLowerCase() } -> text
                start == 0 || line[start - 1] == '-' -> text.take(1) + text.drop(1).lowercase()
                else -> text.lowercase()
            }
        }
    }
}
