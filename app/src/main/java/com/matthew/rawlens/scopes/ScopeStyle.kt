// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.exp

/**
 * Shared look of the histogram and waveform scopes, after PhotonCamera's gallery histogram
 * (`gallery/views/Histogram.java`, GPL-3.0-or-later): solid red, green and blue that add
 * up to white, no outline, inside a hairline frame with two lines at the thirds. Unlike
 * there the curves are smoothed.
 *
 * The waveform is drawn like RawTherapee's (GPL-3.0-or-later, `rtgui/histogrampanel.cc`,
 * `HistogramArea::drawWaveform`): brightness in proportion to the count, the channels
 * added up and the strongest one the opacity.
 */
object ScopeStyle {
    /** See-through dark plate behind the frame. */
    const val PLATE = 0xC4121417.toInt()
    const val CORNER_DP = 15f
    const val INSET_DP = 6f

    /** Frame and thirds lines, one hairline wide. */
    const val FRAME = 0x64FFFFFF

    /** Dashes of the waveform's level lines at every quarter, like RawTherapee's. */
    const val DASH_DP = 2.5f

    /** Gap kept between the scope and the first vertical thirds line. */
    const val GRID_CLEARANCE_DP = 4f

    /** Scope height as a share of its width. */
    const val ASPECT = 0.5f

    /**
     * Scope width that fits the bottom-left thirds cell of a [parentPx]-wide
     * viewfinder: a third of the width minus the start margin and
     * [GRID_CLEARANCE_DP], so the scope never covers a grid line.
     */
    fun slotWidthPx(parentPx: Int, marginStartPx: Int, density: Float): Int =
        (parentPx / 3 - marginStartPx - (GRID_CLEARANCE_DP * density).toInt()).coerceAtLeast(0)

    /** PhotonCamera's colours, with a lighter blue: its own is too dark for daylight. */
    const val RED = 0xFFFF0700.toInt()
    const val GREEN = 0xFF00C90D.toInt()
    const val BLUE = 0xFF2B50FF.toInt()
    val PRIMARIES = intArrayOf(RED, GREEN, BLUE)

    /** Dot at the bright end when more than this share of a channel's samples is clipped. */
    const val CLIP_SHARE = 0.002f
    const val CLIP_DOT_DP = 4f

    /** Bins either side that shape the smooth curve, and its Gaussian width in bins. */
    private const val CURVE_RADIUS = 10
    private const val CURVE_SIGMA = 3.5f
    private val CURVE_KERNEL = FloatArray(CURVE_RADIUS + 1) {
        exp(-0.5f * (it / CURVE_SIGMA) * (it / CURVE_SIGMA))
    }

    /**
     * Smooth curve through [counts]. The first and last bin hold everything crushed or
     * clipped and would bend the curve, so they are left out; clipping has its own mark.
     */
    fun histogramCurve(counts: IntArray, out: FloatArray) {
        for (bin in counts.indices) {
            var sum = 0f
            var weight = 0f
            for (at in maxOf(1, bin - CURVE_RADIUS)..minOf(counts.size - 2, bin + CURVE_RADIUS)) {
                val k = CURVE_KERNEL[if (at < bin) bin - at else at - bin]
                sum += k * counts[at]
                weight += k
            }
            out[bin] = if (weight > 0f) sum / weight else 0f
        }
    }

    fun isClipped(counts: IntArray): Boolean {
        var total = 0L
        for (count in counts) total += count
        return total > 0L && counts[counts.size - 1] > total * CLIP_SHARE
    }

    /** Sum of the colours of the channels in [on], opaque: all three give white. */
    fun mix(on: BooleanArray): Int {
        var out = 0xFF000000.toInt()
        for (shift in intArrayOf(16, 8, 0)) {
            var sum = 0
            for (channel in 0..2) if (on[channel]) sum += PRIMARIES[channel] ushr shift and 255
            out = out or (sum.coerceAtMost(255) shl shift)
        }
        return out
    }

    /**
     * Brightness for a density relative to an evenly filled column. RawTherapee's default is
     * 1/8 (32 over its 256 levels); this is higher, for daylight.
     */
    const val WAVEFORM_BRIGHTNESS = 0.26f

    /**
     * Paints the channels' [counts] (`column * levels + level`) into [out], [columns] x
     * [levels], white level at the top. As in RawTherapee each channel is one pure primary,
     * bright in proportion to its count, and the strongest one is the opacity. RawTherapee
     * writes premultiplied pixels; Android's setPixels takes straight alpha.
     */
    fun paintWaveform(counts: Array<IntArray>, columns: Int, levels: Int, out: IntArray) {
        val (reds, greens, blues) = counts
        for (column in 0 until columns) {
            val start = column * levels
            var total = 0
            for (cell in start until start + levels) total += greens[cell]
            val scale = if (total > 0) 255f * WAVEFORM_BRIGHTNESS * levels / total else 0f
            for (level in 0 until levels) {
                val cell = start + level
                val r = minOf(reds[cell] * scale, 255f)
                val g = minOf(greens[cell] * scale, 255f)
                val b = minOf(blues[cell] * scale, 255f)
                val peak = maxOf(r, g, b)
                out[column + (levels - 1 - level) * columns] = if (peak < 1f) 0 else {
                    val full = 255f / peak
                    (peak.toInt() shl 24) or ((r * full + 0.5f).toInt() shl 16) or
                        ((g * full + 0.5f).toInt() shl 8) or (b * full + 0.5f).toInt()
                }
            }
        }
    }
}
