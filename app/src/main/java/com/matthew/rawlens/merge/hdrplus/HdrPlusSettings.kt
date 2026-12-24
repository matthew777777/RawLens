// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * HDR+ burst merge (upstream merge_hdrplus 1:1 port on Vulkan).
 *
 * Runs on Android 11+: fp32-only shaders, 1.0-core Vulkan entry points,
 * host-staged frame buffers via plain direct buffers — no half-float
 * HardwareBuffers, so unlike GPU video record it has no Android 13 floor.
 *
 * Merges a fresh Photo burst or the ZSL ring at sensor resolution: coarse-to-fine tile alignment
 * per alternate, then a robust merge — spatial weighted average ("Fast")
 * or per-frequency Wiener merge ("Higher quality") — with the reference
 * frame's black/white normalization. One merged CFA DNG out. Mutually
 * exclusive with RAW SR in the quick panel (both own the shutter) and with the HDR bracket tile (both merge one shutter
 * press into one DNG: enabling one turns the other off).
 */
data class HdrPlusSettings(
    val enabled: Boolean = false,
    /**
     * False = spatial ("Fast"); true = frequency ("Higher quality" 4-pass
     * Wiener). HQ is the stored manual default. It aligns and merges four times,
     * like upstream. Costs ~240 MB vs ~220 MB at 12.5 MP and takes longer; long-press the
     * quick tile to cycle back to Fast.
     */
    val highQuality: Boolean = true,
    /** Also save every source frame as DNG alongside the merge. */
    val keepSourceBurst: Boolean = false,
    /**
     * True = the auto brain picks Fast/HQ from motion. Long-pressing
     * the quick tile cycles AUTO -> HQ -> FAST -> AUTO; [highQuality]
     * holds the manual choice while auto is off. Disabled by default.
     */
    val autoQuality: Boolean = false,
    /**
     * True = frames of different exposure merge as an exposure bracket (upstream's bracketed bursts): the darkest
     * frame is the reference and brighter ones clean its shadows. Off: every burst merges as one exposure.
     */
    val brackets: Boolean = false
) {
    fun activeFrameCount(configuredCount: Int): Int = configuredCount.coerceIn(
        if (enabled) MIN_MERGE_FRAMES else MIN_ZSL_FRAMES,
        MAX_MERGE_FRAMES
    )

    fun toPreferences(): Map<String, Any> = mapOf(
        "hdr_plus_enabled" to enabled,
        "hdr_plus_high_quality" to highQuality,
        "hdr_plus_keep_source_burst" to keepSourceBurst,
        "hdr_plus_auto_quality" to autoQuality,
        "hdr_plus_brackets" to brackets
    )

    fun quickText(count: Int, buffered: Int, available: Boolean?, busy: Boolean, zsl: Boolean = true): String = "HDR+\n" + when {
        !enabled -> "OFF"
        busy -> "MERGING"
        available == false -> "UNAVAILABLE"
        available == null || (zsl && buffered < activeFrameCount(count)) -> "WARMING"
        autoQuality -> "AUTO ×${activeFrameCount(count)}"
        else -> "${if (highQuality) "HQ" else "FAST"} ×${activeFrameCount(count)}"
    }

    companion object {
        fun fromPreferences(values: Map<String, *>): HdrPlusSettings = HdrPlusSettings(
            enabled = values["hdr_plus_enabled"] as? Boolean ?: false,
            highQuality = values["hdr_plus_high_quality"] as? Boolean ?: true,
            keepSourceBurst = values["hdr_plus_keep_source_burst"] as? Boolean ?: false,
            autoQuality = values["hdr_plus_auto_quality"] as? Boolean ?: false,
            brackets = values["hdr_plus_brackets"] as? Boolean ?: false
        )
        const val MIN_ZSL_FRAMES = 1
        const val MIN_MERGE_FRAMES = 2
        const val MAX_MERGE_FRAMES = 30
        /** Range of the merge's strength (upstream `Config.strength`): higher is cleaner and ghosts more. */
        const val MIN_STRENGTH = 1f
        const val MAX_STRENGTH = 22f
        /** Burst Photo's default: brackets, and bursts whose noise could not be measured. Not a user setting. */
        const val DEFAULT_STRENGTH = 13f
        /** Fixed alignment geometry (upstream defaults; tile-64 unsupported). */
        const val TILE_SIZE = 32
        const val SEARCH_DISTANCE = 64
    }
}
