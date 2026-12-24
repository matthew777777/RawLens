// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Reads the sensor modes out of a Qualcomm `com.qti.sensormodule.*.bin` ("QTI Chromatix Header" file).
 * CamX's public `SensorModeTable` has only width, height and fps; this file also has the bit depth, the
 * crop, the binning and the number of streams, which is what tells DCG / zoom-crop modes from the normal one.
 *
 * The file describes itself: section 0 is a list of named records (60 bytes: id, name[32], ..., offset, size),
 * section 1 the data they point into. A list field is stored as (count, record id). Checked on the Motorola
 * Edge 50 Pro OV50E file (parser V3.5.1), whose last 4 bytes are the CRC-32 of everything before them.
 * Fields inside a mode have no names, so values that make no sense give an empty list, never a guess.
 */
internal object QcomSensorModule {
    /** [x],[y] = first pixel of the picture on the sensor's output; [exposures] = full-size picture streams. */
    data class Mode(val index: Int, val size: MtkImgsensorElf.Size, val bits: Int, val fps: Float, val binning: Int,
                    val x: Int, val y: Int, val exposures: Int, val pdaf: Boolean, val capabilities: List<Int>)
    data class Module(val sensor: String, val modes: List<Mode>)

    private class Record(val name: String, val offset: Int, val size: Int)

    private const val RECORD = 60
    /** Bytes of one stream, then where binning and fps sit after the stream list: V3.5.1 (Edge 50 Pro), V3.6.2 (Xiaomi 14 Ultra). */
    private class Layout(val stream: Int, val binning: Int, val fps: Int)
    private val LAYOUTS = listOf(Layout(60, 32, 40), Layout(76, 72, 80))
    private const val STREAM_V6 = 89
    /** CSI-2 data types RAW10, RAW12, RAW14, RAW16. */
    private val RAW_TYPES = 0x2b..0x2e

    fun parse(b: ByteArray): Module? = runCatching { read(b) }.getOrNull() ?: runCatching { readV6(b) }.getOrNull()

    /**
     * Parser V6 files (Motorola Signature) have no named records, and values sit at odd offsets. Each stream is
     * (0x55, count, id, CSI data type, 4 bytes, x, y, width, height, bits); the streams of one mode follow each other
     * directly. Read on four sensors and equal to the phone's own mode list on the three rear ones. No fps in there: 0.
     */
    private fun readV6(b: ByteArray): Module? {
        val buf = java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        if (String(b, 0, 20, Charsets.ISO_8859_1) != "QTI Chromatix Header" || !String(b, 0x28, 40, Charsets.ISO_8859_1).startsWith("Parameter Parser V6.")) return null
        class Stream(val at: Int, val x: Int, val y: Int, val w: Int, val h: Int, val bits: Int)
        val modes = ArrayList<ArrayList<Stream>>()
        var last = -STREAM_V6
        for (o in 0..b.size - 37) {
            if (b[o] != 0x55.toByte() || buf.getInt(o) != 0x55 || buf.getInt(o + 4) !in 1..32 || b[o + 12].toInt() !in RAW_TYPES) continue
            val s = Stream(o, buf.getInt(o + 17), buf.getInt(o + 21), buf.getInt(o + 25), buf.getInt(o + 29), buf.getInt(o + 33))
            if (s.w !in 64..40_000 || s.h !in 64..40_000 || s.bits !in 8..16 || s.x !in 0..40_000 || s.y !in 0..40_000) continue
            if (o - last == STREAM_V6) modes.last() += s else modes += arrayListOf(s)
            last = o
        }
        val largest = modes.maxOfOrNull { it[0].w } ?: return null
        return Module("", modes.mapIndexed { i, streams ->
            val p = streams[0]
            // A window from the middle of the sensor is read pixel by pixel, not binned.
            val crop = p.x >= p.w / 4 && p.y >= p.h / 4
            val pictures = streams.count { it.w == p.w && it.h == p.h }
            Mode(i, MtkImgsensorElf.Size(p.w, p.h), p.bits, 0f, if (crop) 1 else maxOf(1, Math.round(largest.toFloat() / p.w)), p.x, p.y,
                pictures, pictures < streams.size, emptyList())
        })
    }

    private fun read(b: ByteArray): Module? {
        val buf = java.nio.ByteBuffer.wrap(b).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        fun u(o: Int) = buf.getInt(o)
        fun text(o: Int, max: Int) = String(b, o, max, Charsets.ISO_8859_1).substringBefore('\u0000')
        if (!text(0, 20).startsWith("QTI Chromatix")) return null
        val sections = u(0xa0)
        if (u(0xa4) < 2) return null
        val listAt = u(sections + 4); val listSize = u(sections + 8)
        val data = u(sections + 16)
        val records = HashMap<Int, Record>()
        for (o in listAt..listAt + listSize - RECORD step RECORD) records[u(o)] = Record(text(o + 4, 32), u(o + 48), u(o + 52))
        val sensor = records.values.firstOrNull { it.name == "sensorName" }?.let { text(data + it.offset, it.size) }.orEmpty()

        val infoId = records.entries.firstOrNull { it.value.name == "resolutionData" }?.key ?: return null
        val table = records.getValue(infoId)
        // The word before the table's id is the number of modes.
        val info = records.values.firstOrNull { it.name == "resolutionInfo" } ?: return null
        val count = (0 until 16).map { data + info.offset + 4 * it }.firstOrNull { u(it) == infoId }?.let { u(it - 4) } ?: return null
        if (count !in 1..128 || table.size % count != 0) return null
        val stride = table.size / count
        val modes = (0 until count).map { i ->
            val at = data + table.offset + i * stride
            fun list(name: String): Pair<Int, Record>? = (4 until stride step 4)
                .firstOrNull { records[u(at + it)]?.name == name && u(at + it - 4) in 1..32 }?.let { it to records.getValue(u(at + it)) }
            val (field, streams) = list("streamConfiguration") ?: return null
            val n = u(at + field - 4)
            val layout = LAYOUTS.firstOrNull { streams.size == n * it.stream } ?: return null
            val pictures = ArrayList<IntArray>(); var pdaf = false
            for (s in 0 until n) {
                val o = data + streams.offset + s * layout.stream
                val v = intArrayOf(u(o + 8), u(o + 12), u(o + 16), u(o + 20), u(o + 24), u(o + 28))
                val sameSize = pictures.isEmpty() || (v[3] == pictures[0][3] && v[4] == pictures[0][4])
                if (v[0] in RAW_TYPES && sameSize) pictures += v else if (pictures.isNotEmpty()) pdaf = true
            }
            val p = pictures.firstOrNull() ?: return null
            val fps = buf.getDouble(at + field + layout.fps).toFloat()
            val bin = u(at + field + layout.binning)
            if (p[3] !in 64..40_000 || p[4] !in 64..40_000 || p[5] !in 8..16 || fps !in 0.5f..2000f || bin !in 1..16) return null
            val caps = list("capability")?.let { (f, r) -> (0 until minOf(u(at + f - 4), r.size / 4)).map { u(data + r.offset + 4 * it) } }.orEmpty()
            Mode(i, MtkImgsensorElf.Size(p[3], p[4]), p[5], fps, bin, p[1], p[2], pictures.size, pdaf, caps)
        }
        return Module(sensor, modes)
    }
}
