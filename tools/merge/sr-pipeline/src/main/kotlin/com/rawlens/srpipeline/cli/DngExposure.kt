// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.cli

import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Path

/**
 * Reads a DNG's exposure (ExposureTime 33434 x ISO 34855) from IFD0 or the EXIF IFD (34665): enough to bring
 * mixed-exposure bursts (HDR+ dataset bursts hold a longer frame) to the reference's exposure.
 */
internal object DngExposure {
    /** exposure time (s) x ISO (1 when the ISO tag is missing), or null when the time is missing or unreadable. */
    fun read(path: Path): Double? = runCatching {
        RandomAccessFile(path.toFile(), "r").use { file ->
            val size = file.length()   // IFDs can sit after the image data (HDR+ dataset: IFD0 at the end); the map is lazy
            val b = file.channel.map(FileChannel.MapMode.READ_ONLY, 0, size)
            b.order(when (b.getShort(0).toInt()) { 0x4949 -> ByteOrder.LITTLE_ENDIAN; 0x4D4D -> ByteOrder.BIG_ENDIAN; else -> return null })
            var time: Double? = null
            var iso: Double? = null
            fun scan(ifd: Int, followExif: Boolean) {
                if (ifd <= 0 || ifd + 2L > size) return
                val n = b.getShort(ifd).toInt() and 0xFFFF
                for (i in 0 until n) {
                    val e = ifd + 2 + 12 * i
                    if (e + 12L > size) return
                    val tag = b.getShort(e).toInt() and 0xFFFF
                    val type = b.getShort(e + 2).toInt() and 0xFFFF
                    when (tag) {
                        33434 -> if (time == null) time = rational(b, type, b.getInt(e + 8), size)
                        34855 -> if (iso == null) iso = when (type) {
                            3 -> (b.getShort(e + 8).toInt() and 0xFFFF).toDouble()
                            4 -> (b.getInt(e + 8).toLong() and 0xFFFFFFFFL).toDouble()
                            else -> null
                        }
                        34665 -> if (followExif) scan(b.getInt(e + 8), false)
                    }
                }
            }
            scan(b.getInt(4), true)
            // No ISO tag (synthetic align_bench DNGs): exposure time alone, the same for every frame of such a burst.
            val t = time; val s = iso ?: 1.0
            if (t != null && t > 0.0 && s > 0.0) t * s else null
        }
    }.getOrNull()

    private fun rational(b: ByteBuffer, type: Int, offset: Int, size: Long): Double? {
        if (offset <= 0 || offset + 8L > size) return null
        val num = b.getInt(offset).toLong(); val den = b.getInt(offset + 4).toLong()
        return when (type) {
            5 -> if ((den and 0xFFFFFFFFL) == 0L) null else (num and 0xFFFFFFFFL).toDouble() / (den and 0xFFFFFFFFL)
            10 -> if (den == 0L) null else num.toDouble() / den
            else -> null
        }
    }
}
