// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.Bitmap
import android.hardware.camera2.CameraCharacteristics
import android.media.Image
import java.nio.ByteOrder

/** One on-screen scope; only the one being shown is counted. */
internal class ScopeFrame(val histogram: RgbHistogram?, val waveform: RgbWaveform?)

/**
 * Data for the on-screen scopes. The histogram counts a small grid of RGB points. The
 * waveform needs far more to look like RawTherapee's, which counts every pixel, so it
 * copies whole sensor rows and turns codes into levels with a table. A point is one Bayer
 * quad with its greens averaged: a grey spot counts at one level in all three channels.
 */
internal object ScopeSampler {
    const val BINS = 256
    const val COLUMNS = 160
    const val ROWS = 90
    /** With local tone mapping each point needs its own gain, the costly part: take fewer. */
    const val ROWS_LOCAL = 48

    const val WAVE_COLUMNS = 320
    const val WAVE_LEVELS = 192
    const val WAVE_ROWS = 480
    const val WAVE_ROWS_LOCAL = 240

    /** The measured quads: the centred share of the picture that is kept. */
    private class Area(val left: Int, val top: Int, val wide: Int, val high: Int) {
        companion object {
            fun of(quadsWide: Int, quadsHigh: Int, share: Pair<Float, Float>?): Area {
                val wide = (quadsWide * (share?.first ?: 1f)).toInt().coerceIn(1, quadsWide)
                val high = (quadsHigh * (share?.second ?: 1f)).toInt().coerceIn(1, quadsHigh)
                return Area((quadsWide - wide) / 2, (quadsHigh - high) / 2, wide, high)
            }
        }
    }

    /** Histogram counts; values are 0..1. */
    private class Counts(private val agx: Boolean) {
        private val channels = Array(3) { IntArray(BINS) }

        fun add(channel: Int, value: Float) {
            // The epsilon keeps n / 255f * 255 from truncating to n - 1.
            channels[channel][(value * (BINS - 1) + 1e-4f).toInt().coerceIn(0, BINS - 1)]++
        }

        // The panel draws RGB only, so luminance is not counted.
        fun frame() = ScopeFrame(
            RgbHistogram(channels[0], channels[1], channels[2], IntArray(0), agx), null)
    }

    fun sample(
        image: Image,
        characteristics: CameraCharacteristics,
        mode: ScopeMode,
        scopeLut: FloatArray?,
        dynamicBlack: IntArray?,
        dynamicWhite: Int?,
        ltm: LtmLive?,
        frame: RecordedFrame? = null
    ): ScopeFrame? {
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT) ?: return null
        val black = dynamicBlack?.takeIf { it.size == 4 }
            ?: characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { pattern ->
                IntArray(4) { i -> pattern.getOffsetForIndex(i % 2, i / 2) }
            }
        val white = dynamicWhite?.takeIf { it > 0 }
            ?: characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL) ?: return null
        return sample(image, cfa, black, white.coerceAtLeast(1), mode, scopeLut, ltm, frame)
    }

    /** Characteristics-free core. [scopeLut] null means linear RAW; [ltm] is used with a LUT only; [frame] limits the points to what a take keeps. */
    fun sample(
        image: Image,
        cfa: Int,
        black: IntArray?,
        white: Int,
        mode: ScopeMode,
        scopeLut: FloatArray?,
        ltm: LtmLive? = null,
        frame: RecordedFrame? = null
    ): ScopeFrame? {
        if (cfa !in 0..3) return null
        val plane = image.planes?.singleOrNull() ?: return null
        val width = image.width
        val height = image.height
        val quadsWide = width / 2
        val quadsHigh = height / 2
        if (quadsWide < 1 || quadsHigh < 1) return null
        val area = Area.of(quadsWide, quadsHigh, frame?.share(width, height))
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val buffer = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        val packed = if (pixelStride >= 2) null else try {
            RawPackedUnpacker.PackedSampleReader(
                buffer, width, height, rowStride, 0, PackedRawFormat.ofInt(image.format) ?: return null)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val limit = buffer.limit()
        val sites = RawPreviewGeometry.channels(cfa)
        val blacks = IntArray(4) { black?.getOrNull(sites[it]) ?: 0 }
        val inverse = FloatArray(4) { 1f / (white - blacks[it]).coerceAtLeast(1) }
        /** Site [c] (R, Gr, Gb, B) of a quad above black, or -1 past the buffer. */
        fun above(qx: Int, qy: Int, c: Int): Int {
            val x = qx * 2 + (sites[c] and 1)
            val y = qy * 2 + (sites[c] shr 1)
            val code = if (packed != null) packed.codeAt(x, y) else {
                val offset = y * rowStride + x * pixelStride
                if (offset + 1 >= limit) return -1
                buffer.getShort(offset).toInt() and 0xffff
            }
            return (code - blacks[c]).coerceAtLeast(0)
        }
        val local = if (scopeLut == null || ltm == null) null else
            ScopeLtm.build(ltm, quadsWide, quadsHigh) { qx, qy, out ->
                var complete = true
                for (c in 0..3) {
                    val code = above(qx, qy, c)
                    if (code < 0) complete = false
                    out[c] = (code.coerceAtLeast(0) * inverse[c]).coerceAtMost(1f).toDouble()
                }
                complete
            }
        if (mode == ScopeMode.WAVEFORM) {
            val shorts = if (packed == null && pixelStride == 2 && rowStride % 2 == 0) {
                buffer.position(0)
                buffer.asShortBuffer()
            } else null
            return waveform(quadsWide, quadsHigh, area, sites, blacks, white, scopeLut, local) { y, line ->
                when {
                    packed != null -> { packed.readRow(y, line); true }
                    y.toLong() * rowStride + (width - 1L) * pixelStride + 1 >= limit -> false
                    shorts != null -> { shorts.position(y * (rowStride / 2)); shorts.get(line, 0, width); true }
                    else -> {
                        for (x in 0 until width) line[x] = buffer.getShort(y * rowStride + x * pixelStride)
                        true
                    }
                }
            }
        }
        val counts = Counts(scopeLut != null)
        val level = FloatArray(4)
        val rows = if (local == null) ROWS else ROWS_LOCAL
        for (row in 0 until rows) {
            val qy = area.top + ((row + 0.5f) * area.high / rows).toInt()
            for (column in 0 until COLUMNS) {
                val qx = area.left + ((column + 0.5f) * area.wide / COLUMNS).toInt()
                // One offset for the whole quad: grey stays grey.
                val dither = dither(column, row)
                var complete = true
                for (c in 0..3) {
                    val code = above(qx, qy, c)
                    if (code < 0) { complete = false; break }
                    level[c] = level(code, inverse[c], dither)
                }
                if (!complete) continue
                val green = (level[1] + level[2]) / 2
                val gain = local?.gain(qx, qy, level[0].toDouble(), green.toDouble(), level[3].toDouble())?.toFloat() ?: 1f
                counts.add(0, encode(level[0] * gain, scopeLut))
                counts.add(1, encode(green * gain, scopeLut))
                counts.add(2, encode(level[3] * gain, scopeLut))
            }
        }
        return counts.frame()
    }

    /** [readRow] copies one sensor row, false past the buffer's end. */
    private inline fun waveform(
        quadsWide: Int, quadsHigh: Int, area: Area, sites: IntArray, blacks: IntArray, white: Int,
        lut: FloatArray?, local: ScopeLtm?, readRow: (Int, ShortArray) -> Boolean
    ): ScopeFrame {
        val out = Array(3) { IntArray(WAVE_COLUMNS * WAVE_LEVELS) }
        val (reds, greens, blues) = out
        val range = (white - blacks.min()).coerceIn(1, 65535)
        val levels = levelTable(range, lut)
        val sub = levels.sub
        val table = levels.table
        val last = table.size - 1
        val gains = local?.let { LocalGains(it, quadsWide, quadsHigh) }
        val toLinear = 1f / (range * sub)
        val lines = arrayOf(ShortArray(quadsWide * 2 + 1), ShortArray(quadsWide * 2 + 1))
        val redLine = lines[sites[0] shr 1]
        val greenLine1 = lines[sites[1] shr 1]
        val greenLine2 = lines[sites[2] shr 1]
        val blueLine = lines[sites[3] shr 1]
        val rows = if (local == null) WAVE_ROWS else WAVE_ROWS_LOCAL
        for (row in 0 until rows) {
            val qy = area.top + ((row + 0.5f) * area.high / rows).toInt()
            if (!readRow(qy * 2, lines[0]) || !readRow(qy * 2 + 1, lines[1])) continue
            val across = across(row)
            for (column in 0 until WAVE_COLUMNS) {
                val x = (area.left + ((column + across) * area.wide / WAVE_COLUMNS).toInt()) * 2
                val r0 = maxOf((redLine[x + (sites[0] and 1)].toInt() and 0xffff) - blacks[0], 0)
                val g1 = maxOf((greenLine1[x + (sites[1] and 1)].toInt() and 0xffff) - blacks[1], 0)
                val g2 = maxOf((greenLine2[x + (sites[2] and 1)].toInt() and 0xffff) - blacks[2], 0)
                val b0 = maxOf((blueLine[x + (sites[3] and 1)].toInt() and 0xffff) - blacks[3], 0)
                // One offset for the whole quad: grey stays grey.
                val dither = if (sub == 1) 0 else (column * 5 + row * 7 and sub - 1) - sub / 2
                var r = r0 * sub + dither
                var g = (g1 + g2) * sub / 2 + dither
                var b = b0 * sub + dither
                if (gains != null) {
                    val gain = gains.at(x / 2, qy, minOf(r * toLinear, 1f), minOf(g * toLinear, 1f), minOf(b * toLinear, 1f))
                    r = (minOf(r, last) * gain).toInt()
                    g = (minOf(g, last) * gain).toInt()
                    b = (minOf(b, last) * gain).toInt()
                }
                val at = column * WAVE_LEVELS
                reds[at + table[r.coerceIn(0, last)]]++
                greens[at + table[g.coerceIn(0, last)]]++
                blues[at + table[b.coerceIn(0, last)]]++
            }
        }
        return ScopeFrame(null, RgbWaveform(WAVE_COLUMNS, WAVE_LEVELS, reds, greens, blues, lut != null))
    }

    /** Waveform level of every black-subtracted code, in [sub] steps per code for the dither. */
    private class LevelTable(val range: Int, val lut: FloatArray?, val sub: Int, val table: IntArray)

    @Volatile private var lastTable: LevelTable? = null

    private fun levelTable(range: Int, lut: FloatArray?): LevelTable {
        lastTable?.let { if (it.range == range && it.lut === lut) return it }
        // Enough steps for the display curve, which spreads the darkest codes over many levels.
        val sub = when { range <= 4095 -> 16; range <= 16383 -> 4; else -> 1 }
        // Clipped white stays exactly at the top whatever the dither.
        val table = IntArray(range * sub + 1) { at ->
            when {
                at >= range * sub - sub / 2 -> WAVE_LEVELS - 1
                else -> (encode(at / (range * sub).toFloat(), lut) * (WAVE_LEVELS - 1) + 0.5f)
                    .toInt().coerceIn(0, WAVE_LEVELS - 1)
            }
        }
        return LevelTable(range, lut, sub, table).also { lastTable = it }
    }

    /**
     * Local tone mapping gains on a coarse grid of place and light, blended in between: the
     * gain varies smoothly over both, and working it out for every point costs far more.
     */
    private class LocalGains(local: ScopeLtm, private val wide: Int, private val high: Int) {
        private val local = local
        private val gains = FloatArray(ACROSS * DOWN * LIGHTS)

        init {
            for (y in 0 until DOWN) for (x in 0 until ACROSS) for (light in 0 until LIGHTS) {
                val luminance = Math.pow(2.0, (light - DARKEST).toDouble()).toFloat() - FLOOR
                gains[(y * ACROSS + x) * LIGHTS + light] = local.gainAt(
                    x * (wide - 1) / (ACROSS - 1), y * (high - 1) / (DOWN - 1), maxOf(luminance, 0f)).toFloat()
            }
        }

        fun at(qx: Int, qy: Int, r: Float, g: Float, b: Float): Float {
            // Straight-line log2 between powers of two: the grid's own light axis.
            val bits = (local.luminanceOf(r, g, b) + FLOOR).toRawBits()
            val light = ((bits ushr 23) - 127 + DARKEST + (bits and 0x7fffff) * MANTISSA)
                .coerceIn(0f, LIGHTS - 1.001f)
            val x = qx * (ACROSS - 1) / maxOf(wide - 1, 1).toFloat()
            val y = qy * (DOWN - 1) / maxOf(high - 1, 1).toFloat()
            val x0 = minOf(x.toInt(), ACROSS - 2)
            val y0 = minOf(y.toInt(), DOWN - 2)
            val z0 = light.toInt()
            val fx = x - x0
            val fy = y - y0
            val fz = light - z0
            val at = (y0 * ACROSS + x0) * LIGHTS + z0
            fun near(i: Int) = gains[i] + (gains[i + 1] - gains[i]) * fz
            val top = near(at) * (1f - fx) + near(at + LIGHTS) * fx
            val below = at + ACROSS * LIGHTS
            val bottom = near(below) * (1f - fx) + near(below + LIGHTS) * fx
            return top * (1f - fy) + bottom * fy
        }

        private companion object {
            const val ACROSS = 20
            const val DOWN = 15
            const val DARKEST = 12
            const val LIGHTS = DARKEST + 2
            const val FLOOR = 1f / 4096f
            const val MANTISSA = 1f / 8388608f
        }
    }

    /** The same grid over a finished picture: what the saved JPEG or JXL holds. */
    fun sample(bitmap: Bitmap, mode: ScopeMode): ScopeFrame? {
        if (bitmap.width < 2 || bitmap.height < 2) return null
        return samplePicture(bitmap.width, bitmap.height, mode) { y, line ->
            bitmap.getPixels(line, 0, line.size, 0, y, line.size, 1)
        }
    }

    /** [readRow] fills one ARGB row. */
    internal fun samplePicture(width: Int, height: Int, mode: ScopeMode, readRow: (Int, IntArray) -> Unit): ScopeFrame {
        val line = IntArray(width)
        if (mode == ScopeMode.WAVEFORM) {
            val out = Array(3) { IntArray(WAVE_COLUMNS * WAVE_LEVELS) }
            for (row in 0 until WAVE_ROWS) {
                readRow(((row + 0.5f) * height / WAVE_ROWS).toInt(), line)
                val across = across(row)
                for (column in 0 until WAVE_COLUMNS) {
                    val pixel = line[((column + across) * width / WAVE_COLUMNS).toInt()]
                    for (channel in 0..2) {
                        val value = pixel ushr (16 - 8 * channel) and 255
                        out[channel][column * WAVE_LEVELS + (value * (WAVE_LEVELS - 1) + 127) / 255]++
                    }
                }
            }
            return ScopeFrame(null, RgbWaveform(WAVE_COLUMNS, WAVE_LEVELS, out[0], out[1], out[2], true))
        }
        val counts = Counts(agx = true)
        for (row in 0 until ROWS) {
            readRow(((row + 0.5f) * height / ROWS).toInt(), line)
            for (column in 0 until COLUMNS) {
                val pixel = line[((column + 0.5f) * width / COLUMNS).toInt()]
                for (channel in 0..2) counts.add(channel, (pixel ushr (16 - 8 * channel) and 255) / 255f)
            }
        }
        return counts.frame()
    }

    /**
     * Level 0..1 of a black-subtracted code moved by [dither]; black and white
     * stay exactly 0 and 1. The display curve spreads neighbouring shadow codes
     * over many bins, and undithered codes would leave the bins between empty.
     */
    internal fun level(code: Int, inverse: Float, dither: Float): Float {
        if (code <= 0) return 0f
        if (code * inverse >= 1f) return 1f
        return ((code + dither) * inverse).coerceIn(0f, 1f)
    }

    private fun encode(linear: Float, lut: FloatArray?): Float {
        if (lut == null) return linear
        val at = linear.coerceIn(0f, 1f) * (lut.size - 1)
        val i = at.toInt().coerceAtMost(lut.size - 2)
        return lut[i] + (lut[i + 1] - lut[i]) * (at - i)
    }

    /** Where in its column a [row]'s points lie, 0 until 1: over the rows the whole width is covered. */
    private fun across(row: Int): Float {
        val at = (row + 0.5f) * 0.618034f
        return (at - at.toInt()).coerceAtMost(0.999f)
    }

    /** Fixed offset per grid point, -0.5 until 0.5 of one sensor code. */
    internal fun dither(column: Int, row: Int): Float {
        val at = column * 0.7548777f + row * 0.5698403f
        return at - at.toInt() - 0.5f
    }
}
