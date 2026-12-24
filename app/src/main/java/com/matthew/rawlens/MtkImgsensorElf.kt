// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Read-only decoder for MediaTek imgsensor kernel modules (.ko with a symbol table).
 *
 * Every sensor driver has a global `<name>_entry`; following its relocations
 * (entry -> ops -> init_ctx -> static_ctx) leads to that driver's own `mode_struct`
 * array, one record per sensor mode. The mode index is the value MTK's
 * force-sensor-mode switches take. Records that point at a `frame_desc` give
 * the MIPI output (data type, size, virtual channels) whatever the layout.
 * Timing, crop and DCG fields come from the known 480-byte layout (isp7sp) and
 * are used only when the decoded output size matches the frame descriptor.
 */
internal object MtkImgsensorElf {
    data class Size(val width: Int, val height: Int) { override fun toString() = "${width}x$height" }
    data class Stream(val channel: Int, val dataType: Int, val width: Int, val height: Int, val userDesc: Int) {
        val isImage get() = dataType in 0x28..0x2f
        val bits get() = when (dataType) { 0x2a -> 8; 0x2b -> 10; 0x2c -> 12; 0x2d -> 14; else -> 0 }
    }
    data class Saturation(val symbol: String, val gainRatio: Int, val black: Int, val white: Int, val adcBits: Int)
    data class Timing(val pixelClock: Long, val lineLength: Int, val frameLength: Int, val maxFps: Float,
        val mipiPixelRate: Long, val full: Size, val crop: Size, val scaled: Size, val output: Size,
        val dcgMode: Int)
    data class Mode(val index: Int, val streams: List<Stream>, val timing: Timing?, val saturation: Saturation?,
        val pdInfo: String?, val hasDcgTable: Boolean, val frameDesc: String?, val setting: String?) {
        val scenario get() = scenarioName(index)
        val image get() = streams.firstOrNull { it.isImage }
        val dcg get() = hasDcgTable || (timing?.dcgMode ?: 0) != 0 || saturation?.symbol?.contains("dcg", true) == true
    }
    data class Driver(val name: String, val module: String, val modes: List<Mode>, val layoutKnown: Boolean)

    /** MTK scenario order: 0..4 fixed, then custom1..customN. */
    fun scenarioName(index: Int) = when (index) {
        0 -> "preview"; 1 -> "capture"; 2 -> "normal_video"; 3 -> "hs_video"; 4 -> "slim_video"
        else -> "custom${index - 4}"
    }

    private class Sym(val name: String, val section: Int, val value: Long, val size: Long, val local: Boolean, val type: Int)
    private class Rel(val section: Int, val offset: Long, val targetSection: Int, val target: Long)

    private class Elf(val b: ByteBuffer) {
        val names = ArrayList<String>(); val offs = ArrayList<Long>(); val sizes = ArrayList<Long>()
        val types = ArrayList<Int>(); val infos = ArrayList<Int>(); val links = ArrayList<Int>()
        val syms = ArrayList<Sym>(); val rels = ArrayList<Rel>()

        init {
            require(b.getInt(0) == 0x464c457f && b.get(4).toInt() == 2) { "not a 64-bit ELF" }
            val shOff = b.getLong(0x28); val shEnt = b.getShort(0x3a).toInt() and 0xffff
            val shNum = b.getShort(0x3c).toInt() and 0xffff; val shStr = b.getShort(0x3e).toInt() and 0xffff
            val nameIdx = IntArray(shNum)
            for (i in 0 until shNum) {
                val o = (shOff + i.toLong() * shEnt).toInt()
                nameIdx[i] = b.getInt(o); types += b.getInt(o + 4); offs += b.getLong(o + 24); sizes += b.getLong(o + 32)
                links += b.getInt(o + 40); infos += b.getInt(o + 44)
            }
            for (i in 0 until shNum) names += cstr(offs[shStr] + nameIdx[i])
            val symSec = types.indexOf(2)
            require(symSec >= 0) { "stripped module (no symbol table)" }
            val strOff = offs[links[symSec]]
            for (i in 0 until (sizes[symSec] / 24).toInt()) {
                val o = (offs[symSec] + i * 24L).toInt()
                val info = b.get(o + 4).toInt() and 0xff
                syms += Sym(cstr(strOff + b.getInt(o)), b.getShort(o + 6).toInt() and 0xffff, b.getLong(o + 8),
                    b.getLong(o + 16), (info shr 4) == 0, info and 0xf)
            }
            for (s in types.indices) if (types[s] == 4 && links[s] == symSec) {
                for (i in 0 until (sizes[s] / 24).toInt()) {
                    val o = (offs[s] + i * 24L).toInt()
                    val sym = syms[(b.getLong(o + 8) ushr 32).toInt()]
                    rels += Rel(infos[s], b.getLong(o), sym.section, sym.value + b.getLong(o + 16))
                }
            }
        }

        fun cstr(at: Long): String {
            var e = at.toInt(); while (b.get(e).toInt() != 0) e++
            return String(ByteArray(e - at.toInt()).also { b.position(at.toInt()); b.get(it) }, Charsets.US_ASCII)
        }
        fun u32(section: Int, at: Long) = b.getInt((offs[section] + at).toInt()).toLong() and 0xffffffffL
        fun u16(section: Int, at: Long) = b.getShort((offs[section] + at).toInt()).toInt() and 0xffff
        fun u8(section: Int, at: Long) = b.get((offs[section] + at).toInt()).toInt() and 0xff
        fun inFile(section: Int) = types[section] != 8 // not NOBITS
    }

    fun parse(bytes: ByteArray, module: String = "imgsensor.ko"): List<Driver> {
        val elf = Elf(ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN))
        val named = elf.syms.filter { it.name.isNotEmpty() && it.type in 1..2 && it.section in 1 until elf.names.size }
        val bySection = named.groupBy { it.section }.mapValues { (_, v) -> v.sortedBy { it.value } }
        fun owner(section: Int, at: Long): Sym? = bySection[section]?.lastOrNull { it.value <= at }
            ?.takeIf { at < it.value + maxOf(it.size, 1) }
        val edges = HashMap<Sym, MutableList<Sym>>()
        val relsIn = HashMap<Sym, MutableList<Pair<Long, Sym>>>()
        for (r in elf.rels) {
            val src = owner(r.section, r.offset) ?: continue
            val dst = owner(r.targetSection, r.target) ?: continue
            edges.getOrPut(src) { ArrayList() } += dst
            relsIn.getOrPut(src) { ArrayList() } += (r.offset - src.value) to dst
        }
        val entries = named.filter { it.name.endsWith("_entry") && !it.local && it.type == 1 }
        return entries.mapNotNull { entry ->
            val modes = findModeStruct(entry, edges) ?: return@mapNotNull null
            decode(elf, entry.name.removeSuffix("_entry"), module, modes,
                relsIn[modes].orEmpty().sortedBy { it.first })
        }
    }

    /** Breadth-first through local symbols only, so shared driver code never leads to another sensor. */
    private fun findModeStruct(entry: Sym, edges: Map<Sym, List<Sym>>): Sym? {
        var frontier = listOf(entry); val seen = hashSetOf(entry)
        repeat(5) {
            val next = ArrayList<Sym>()
            for (s in frontier) for (t in edges[s].orEmpty()) {
                if (t.name == "mode_struct") return t
                if (t.local && seen.add(t)) next += t
            }
            frontier = next
        }
        return null
    }

    private fun decode(elf: Elf, name: String, module: String, table: Sym, refs: List<Pair<Long, Sym>>): Driver? {
        val fdOffsets = refs.filter { it.second.name.startsWith("frame_desc") }.map { it.first }.sorted()
        if (fdOffsets.isEmpty()) return null
        val stride = if (fdOffsets.size > 1) fdOffsets[1] - fdOffsets[0] else table.size
        if (stride <= 0 || table.size % stride != 0L) return null
        val count = (table.size / stride).toInt()
        val fdField = fdOffsets[0] % stride
        val known = stride == 480L && fdField == 200L && elf.inFile(table.section)
        val modes = (0 until count).map { i ->
            val base = i * stride
            val inMode = refs.filter { it.first in base until base + stride }.associate { (it.first - base) to it.second }
            val fd = inMode[fdField]
            val streams = fd?.let { frameDesc(elf, it) }.orEmpty()
            val sat = inMode.values.firstOrNull { it.name.startsWith("imgsensor_saturation_info") }?.let {
                Saturation(it.name, elf.u32(it.section, it.value).toInt(), elf.u32(it.section, it.value + 4).toInt(),
                    elf.u32(it.section, it.value + 8).toInt(), elf.u32(it.section, it.value + 12).toInt())
            }
            var timing = if (known) timing(elf, table, base) else null
            val img = streams.firstOrNull { it.isImage }
            if (timing != null && img != null && (timing.output.width != img.width || timing.output.height != img.height)) timing = null
            Mode(i, streams, timing, sat, inMode.values.firstOrNull { it.name.contains("pd_info") }?.name,
                inMode.values.any { it.name.endsWith("dcg_ratio_table") }, fd?.name, inMode[0]?.name)
        }
        return Driver(name, module, modes, modes.any { it.timing != null })
    }

    private fun frameDesc(elf: Elf, s: Sym): List<Stream> {
        if (!elf.inFile(s.section) || s.size <= 0 || s.size % 20 != 0L) return emptyList()
        return (0 until (s.size / 20).toInt()).map { k ->
            val o = s.value + k * 20L
            Stream(elf.u8(s.section, o), elf.u8(s.section, o + 1), elf.u16(s.section, o + 4),
                elf.u16(s.section, o + 6), elf.u16(s.section, o + 8))
        }.filter { it.width > 0 && it.height > 0 }
    }

    private fun timing(elf: Elf, t: Sym, base: Long): Timing? {
        fun w(i: Int) = elf.u32(t.section, t.value + base + i * 4)
        fun size(i: Int) = Size((w(i) and 0xffff).toInt(), (w(i) ushr 16).toInt())
        val fps = w(18) / 10f
        if (fps <= 0f || fps > 2000f || w(14) == 0L) return null
        return Timing(w(14), w(16).toInt(), w(17).toInt(), fps, w(19), size(25), size(27), size(28), size(32), w(102).toInt())
    }
}
