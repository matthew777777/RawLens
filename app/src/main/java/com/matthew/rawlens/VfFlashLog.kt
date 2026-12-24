// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.Locale
import kotlin.math.abs
import kotlin.math.ln

/**
 * Finds short flashes in the viewfinder: the shown brightness leaves its level for a
 * few frames and comes back. The report lists each frame's RAW brightness, reported exposure and
 * display gain, which tells a sensor / metadata mismatch from a wrong gain. Camera thread only.
 */
internal class VfFlashLog {
    private class Frame(val shownEv: Double, val text: String)
    private val frames = ArrayDeque<Frame>()

    /** [mean]: RAW mean above black, 0..1. [gainEv]: all display gain. Returns a report when a flash has just ended. */
    fun add(mean: Double, gainEv: Double, iso: Int?, exposureNanos: Long?): String? {
        if (!(mean > 0.0) || !gainEv.isFinite()) { frames.clear(); return null }
        val rawEv = ln(mean) / ln(2.0)
        frames.addLast(Frame(rawEv + gainEv, String.format(Locale.ROOT, "%.2f(raw %.2f gain %.2f iso %s %.1fms)",
            rawEv + gainEv, rawEv, gainEv, iso?.toString() ?: "-", (exposureNanos ?: 0L) / 1e6)))
        while (frames.size > WINDOW) frames.removeFirst()
        if (frames.size < WINDOW) return null
        val before = frames.first().shownEv
        val after = frames.last().shownEv
        if (abs(after - before) > LEVEL_EV) return null
        val level = (before + after) / 2
        if (frames.none { abs(it.shownEv - level) > FLASH_EV }) return null
        return frames.joinToString(" ") { it.text }.also { frames.clear() }
    }

    fun reset() = frames.clear()

    private companion object {
        const val WINDOW = 6
        const val LEVEL_EV = 0.12
        const val FLASH_EV = 0.25
    }
}
