// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import java.util.Locale

/**
 * The search field on the Settings list. The names are kept here, because building every page just to read them
 * would run its code; SettingsSearchTest fails when a name no longer exists on the page. After RawLUX R2.0.
 */
internal object SettingsSearch {
    /** [title] as written on the page, without its value. [wholePage]: the page itself. */
    data class Hit(val page: Int, val title: String, val wholePage: Boolean = false)

    /** Page index -> the names on it. */
    val names: Map<Int, List<String>> = mapOf(
        0 to listOf("Shutter sound", "Vibration strength", "Photo vibration", "Lens settings", "Blurred bars",
            "Viewfinder", "Rest the camera while nothing moves", "Always use ISP preview", "Preview resolution",
            "Swipe on the viewfinder opens panels", "Focus peaking", "Focus magnifier", "Peaking color",
            "Save GPS location (photos + MP4 video)", "Pause camera while in Settings"),
        1 to listOf("Develop DNGs", "Open camera as", "RAW ImageReader usage", "Redmi sensor modes",
            "Lenses shown in switcher", "Remove hot pixels in merges", "Clear hot-pixel maps", "Format", "Photo LUT",
            "B&W: also keep colour DNG", "HDR local highlight compression", "Clipping protection (all photos)",
            "Local tone mapping", "Display P3 JPEG", "Highlight reconstruction", "JPEG chroma subsampling", "Demosaic",
            "False-color suppression", "Purple defringe", "JPEG quality", "AgX look", "AgX purity boost",
            "Adaptive development exposure (all auto modes)", "Learned scene meter", "Night Sight tone mapping",
            "HDR transfer", "JXL pixel type", "JXL bit depth", "Display P3 JXL", "DNG writer backend",
            "DNG compression", "Lossless compression for linear DNGs", "Compress large DNGs automatically",
            "Embed JPEG preview in DNGs"),
        2 to listOf("Record encoded video", "Output profile", "Frame rate", "Resolution", "Codec", "HEVC bit depth",
            "Video bitrate", "APV quality", "CineForm quality", "Real capture timing", "Full-range levels", "Key frame every",
            "H.264 profile", "Direct to encoder", "Demosaic", "DualGreen false-colour guard",
            "Choose S-Log3 LUT", "Import LUT (.cube)", "Bake LUT into S-Log3 recordings", "Video sound",
            "Uncompressed audio (PCM)", "Compression", "Binning (half resolution)", "DCT denoise",
            "Save Gyroflow file (.gcsv)", "Do Not Disturb while recording", "Lock exposure on record",
            "Lock white balance on record", "Lock focus on record", "Stabilization", "Choose recording folder",
            "Recover older RAW recordings"),
        3 to listOf("Warmth (Cooler / Warmer)", "Tint (Green / Magenta)", "Keep warm light", "Learned white balance",
            "RAW-driven Program AE", "Show brightness targets", "RAW-measured single exposure", "Two-exposure capture",
            "Wide bracket (±4 EV)", "LK-R v2 test bracket", "Face-priority AF/AE", "AF-C with focus point"),
        4 to listOf("Merges", "RAW zero shutter lag", "Top up with fresh frames", "Choose photo folder"),
        5 to listOf("MFSR v2 output", "Show MFSR v2 Lab", "2× super-resolution", "Panorama merge",
            "Keep panorama bursts", "Rebuild blown highlights", "Quad sensor: merge original samples",
            "Exposure bracketing (HDR)", "Burst around shutter press", "Show LK-R Lite v2 Lab",
            "Merge exposure brackets"),
        6 to listOf("Denoiser", "Remove", "Enable RAW denoise", "Luma denoise", "Chroma denoise",
            "Enable capture sharpening", "Sharpening strength"),
        8 to listOf("Camera2 debug overlay", "RAW viewfinder debug overlay", "Save app logs", "Share latest log",
            "Share full system log", "Scan camera sensors (root)", "Export settings to JSON",
            "Import settings from JSON", "Reset all settings"),
        9 to listOf("Open-source notices", "GNU General Public License v3", "Check for updates",
            "Check for updates on startup"),
        SETTINGS_REMOSAIC_TAB to listOf("HGF-U in one step", "Noise removal", "Quad Bayer DNG",
            "Binning (half resolution)", "50 MP RAW", "Quad Resolution RAW (PhotonCamera)",
            "Full-resolution RAW (no remosaic)", "High-res access", "200→50 MP phase correction",
            "200 MP original DNG"),
    )

    fun normalize(text: String): String =
        text.lowercase(Locale.ROOT).replace("×", "x").replace("colour", "color").filter { it.isLetterOrDigit() }

    /** Matches in English and in the shown language ([translate]): exact name, start of a name, then anywhere. */
    fun find(query: String, pages: List<String>, translate: (String) -> String = { it }): List<Hit> {
        val wanted = normalize(query)
        if (wanted.isEmpty()) return emptyList()
        fun rank(title: String): Int = listOf(title, translate(title)).map(::normalize).minOf {
            when {
                it == wanted -> 0
                it.startsWith(wanted) -> 1
                it.contains(wanted) -> 2
                else -> NO_MATCH
            }
        }
        val all = pages.mapIndexed { page, name -> Hit(page, name, wholePage = true) } +
            names.flatMap { (page, titles) -> titles.map { Hit(page, it) } }
        return all.map { it to rank(it.title) }.filter { it.second < NO_MATCH }.sortedBy { it.second }.map { it.first }
    }

    /** True for a row that shows [title], alone or with its value ("Title: value", "Title\nvalue"). */
    fun shows(rowText: String, title: String): Boolean = rowText == title ||
        rowText.startsWith("$title:") || rowText.startsWith("$title\n")

    /** The row of [hit] under [root]; descriptions and rows the page hides do not count. */
    fun locate(root: View, hit: Hit): View? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView) return root.takeIf {
            it.tag != "settings-description" && it.tag != SettingsCardColumn.SECTION_TAG && shows(it.text.toString(), hit.title)
        }
        if (root is ViewGroup) for (i in 0 until root.childCount) locate(root.getChildAt(i), hit)?.let { return it }
        return null
    }

    private const val NO_MATCH = 3
}
