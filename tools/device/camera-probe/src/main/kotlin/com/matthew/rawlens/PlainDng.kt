// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A minimal uncompressed 16-bit DNG. Android's DngCreator takes black and white from the camera's normal mode, which is
 * wrong for a frame of a deeper sensor mode; here they are given.
 */
internal object PlainDng {
    class Info(val width: Int, val height: Int, /** Codes per 2x2 cell position. */ val black: List<Int>, val white: Int,
               /** Colours of the 2x2 cell: 0 red, 1 green, 2 blue. */ val cfa: List<Int>,
               val make: String, val model: String, val note: String, val exposureNs: Long, val iso: Int,
               /** XYZ to camera, 9 values. */ val matrix: List<Double>, val illuminant: Int, val neutral: List<Double>, val orientation: Int = 1,
               /** Same-colour block of the pixels as the camera gave them: 1 Bayer, 2 Quad, 4 = 4x4. The file is always Bayer. */ val block: Int = 1) {
        fun sized(width: Int, height: Int) = Info(width, height, black, white, cfa, make, model, note, exposureNs, iso, matrix, illuminant, neutral, orientation, block)
    }

    /** Some phones report 0,0,0 (Xiaomi 14 Ultra): no program can balance colours with that. */
    internal fun usable(neutral: List<Double>) = neutral.takeIf { n -> n.size == 3 && n.all { it > 0.0 && it.isFinite() } } ?: listOf(0.5, 1.0, 0.6)

    /**
     * Photo programs only know Bayer, so Quad pixels came out in wrong colours. Every pixel keeps its value and only changes
     * places with one next to it inside its colour cell; [bayerFrom] says where the pixel at [at] comes from (rows and columns
     * alike), so the original order can be made again. Pixels past the last whole cell stay.
     */
    internal fun bayerFrom(at: Int, length: Int, block: Int): Int {
        val cell = block * 2
        if (block < 2 || at >= length / cell * cell) return at
        val t = at % cell
        return at - t + t % 2 * block + t / 2
    }

    private const val SHORT = 3; private const val LONG = 4
    private class Tag(val id: Int, val type: Int, val count: Int, val data: ByteArray)

    /** [pixels]: little-endian 16-bit codes, [stride] bytes per row, starting at 0. */
    fun write(out: OutputStream, pixels: ByteBuffer, stride: Int, i: Info) {
        val bytes = i.width * i.height * 2
        fun le(size: Int, fill: ByteBuffer.() -> Unit) = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN).apply(fill).array()
        fun shorts(id: Int, vararg v: Int) = Tag(id, SHORT, v.size, le(v.size * 2) { v.forEach { putShort(it.toShort()) } })
        fun long(id: Int, v: Int) = Tag(id, LONG, 1, le(4) { putInt(v) })
        fun raw(id: Int, type: Int, v: List<Int>) = Tag(id, type, v.size, ByteArray(v.size) { v[it].toByte() })
        fun text(id: Int, s: String) = (s.toByteArray(Charsets.US_ASCII) + 0).let { Tag(id, 2, it.size, it) }
        fun ratios(id: Int, type: Int, v: List<Double>) = Tag(id, type, v.size, le(v.size * 8) { v.forEach { putInt(Math.round(it * 10000).toInt()); putInt(10000) } })
        fun tags(offset: Int) = listOf(
            long(254, 0), long(256, i.width), long(257, i.height), shorts(258, 16), shorts(259, 1), shorts(262, 32803),
            text(270, if (i.block > 1) "${i.note}, ${i.block}x${i.block} colour blocks rearranged to Bayer" else i.note), text(271, i.make), text(272, i.model), long(273, offset), shorts(274, i.orientation), shorts(277, 1),
            long(278, i.height), long(279, bytes), shorts(284, 1), text(305, "RawLens Probe"),
            shorts(33421, 2, 2), raw(33422, 1, i.cfa),
            Tag(33434, 5, 1, le(8) { putInt((i.exposureNs / 1000).toInt()); putInt(1_000_000) }), shorts(34855, minOf(i.iso, 65535)),
            raw(50706, 1, listOf(1, 4, 0, 0)), raw(50707, 1, listOf(1, 1, 0, 0)), text(50708, "${i.make} ${i.model}"),
            shorts(50713, 2, 2), shorts(50714, *i.black.toIntArray()), long(50717, i.white),
            ratios(50721, 10, i.matrix), ratios(50728, 5, usable(i.neutral)), shorts(50778, i.illuminant),
        )
        fun even(n: Int) = n + (n and 1)
        val directory = 8 + 2 + tags(0).size * 12 + 4
        val start = directory + tags(0).sumOf { if (it.data.size > 4) even(it.data.size) else 0 }
        val head = le(start) {
            put('I'.code.toByte()); put('I'.code.toByte()); putShort(42); putInt(8)
            val all = tags(start)
            putShort(all.size.toShort())
            var at = directory
            for (t in all) {
                putShort(t.id.toShort()); putShort(t.type.toShort()); putInt(t.count)
                if (t.data.size <= 4) put(t.data.copyOf(4)) else { putInt(at); at += even(t.data.size) }
            }
            putInt(0)
            for (t in all) if (t.data.size > 4) put(t.data.copyOf(even(t.data.size)))
        }
        out.write(head)
        val row = ByteArray(i.width * 2)
        val moved = if (i.block > 1) ByteArray(row.size) else row
        val from = IntArray(i.width) { bayerFrom(it, i.width, i.block) }
        val b = pixels.duplicate()
        for (y in 0 until i.height) {
            // The last row of a camera buffer may end before its stride does.
            b.position(bayerFrom(y, i.height, i.block) * stride); b.get(row, 0, row.size)
            if (i.block > 1) for (x in 0 until i.width) { moved[x * 2] = row[from[x] * 2]; moved[x * 2 + 1] = row[from[x] * 2 + 1] }
            out.write(moved)
        }
    }
}
