// SPDX-License-Identifier: Apache-2.0
//
// Gallery preview of a .craw take. Copy this one file into your app: no native
// code, no dependencies, and only the start of the file is read.
//
//   val jpeg = contentResolver.openInputStream(uri)?.use { CrawPreview.read(it) }
//   val bitmap = jpeg?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }
//
// Returns null for takes recorded without a preview: decode a RAW frame there.

package com.matthew.rawlens

import java.io.DataInputStream
import java.io.IOException
import java.io.InputStream

internal object CrawPreview {
    private const val MAX_JPEG = 16 * 1024 * 1024

    /** The embedded JPEG: sRGB, already upright. Does not close [input]. */
    fun read(input: InputStream): ByteArray? = try {
        find(DataInputStream(input.buffered()))
    } catch (_: IOException) {
        null // truncated or not a .craw file
    }

    private fun find(d: DataInputStream): ByteArray? {
        val header = ByteArray(16).also(d::readFully)
        if (String(header, 0, 4, Charsets.US_ASCII) != "CRAW" || header[4].toInt() != 0 || header[5].toInt() != 0) return null
        while (true) {
            val head = ByteArray(16).also(d::readFully) // fourcc, u32 flags, u64 size
            val size = le(head, 8, 8)
            if (size < 0) return null
            when (String(head, 0, 4, Charsets.US_ASCII)) {
                "THMB" -> {
                    if (size < 12 || size > MAX_JPEG) return null
                    val body = ByteArray(size.toInt()).also(d::readFully)
                    val crc = ByteArray(4).also(d::readFully)
                    if (crc32c(body) != le(crc, 0, 4)) return null
                    // After the i64 timestamp. Other forms (CRAW RGB) need a CRAW decoder.
                    if (body[8] == 0xFF.toByte() && body[9] == 0xD8.toByte()) return body.copyOfRange(8, body.size)
                }
                // The preview precedes the first frame, so stop there.
                "FRAM", "INDX" -> return null
                else -> skip(d, size + 4)
            }
        }
    }

    private fun crc32c(data: ByteArray): Long {
        var c = -1
        for (b in data) {
            c = c xor (b.toInt() and 0xff)
            repeat(8) { c = (c ushr 1) xor (0x82F63B78.toInt() and -(c and 1)) }
        }
        return c.inv().toLong() and 0xffffffffL
    }

    private fun skip(d: DataInputStream, count: Long) {
        var left = count
        while (left > 0) {
            val n = d.skip(left)
            if (n > 0) left -= n else { d.readByte(); left-- }
        }
    }

    private fun le(b: ByteArray, at: Int, n: Int): Long {
        var v = 0L
        for (i in n - 1 downTo 0) v = v shl 8 or (b[at + i].toLong() and 0xff)
        return v
    }
}
