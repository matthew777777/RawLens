// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Android 17 (API 37) packed 14-bit RAW format. This project's compile SDK
 * predates the `ImageFormat.RAW14` constant, so it is addressed by value
 * (44, verified against the android-37 SDK platform). `getOutputSizes`
 * accepts any format int; on older releases it simply reports empty.
 */
internal const val IMAGE_FORMAT_RAW14 = 44

/** Densely packed Bayer formats advertised by Camera2. */
enum class PackedRawFormat(val bitsPerPixel: Int) {
    RAW10(10),
    RAW12(12),
    RAW14(14);

    /** Packed data bytes per row, excluding padding. */
    fun packedRowBytes(width: Int): Int = width * bitsPerPixel / 8

    /** Packed bytes of a row up to and including sample [x]. */
    fun bytesThrough(x: Long): Long = when (this) {
        RAW10 -> (x / 4 + 1) * 5
        RAW12 -> (x / 2 + 1) * 3
        RAW14 -> (x / 4 + 1) * 7
    }

    /** Camera2 stream value for session configuration. */
    fun toImageFormat(): Int = when (this) {
        RAW10 -> android.graphics.ImageFormat.RAW10
        RAW12 -> android.graphics.ImageFormat.RAW12
        RAW14 -> IMAGE_FORMAT_RAW14
    }

    companion object {
        /** Known packed formats by Camera2 stream value; null covers `RAW_SENSOR` and anything refused. */
        fun ofInt(format: Int): PackedRawFormat? = when (format) {
            android.graphics.ImageFormat.RAW10 -> RAW10
            android.graphics.ImageFormat.RAW12 -> RAW12
            IMAGE_FORMAT_RAW14 -> RAW14
            else -> null
        }
    }
}
