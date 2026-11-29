// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Saved-DNG raw-data compression. Uncompressed is the default for maximum
 * reader compatibility. JPEG uses standard DNG lossless JPEG tiles for
 * integer CFA samples. JXL stores the mosaic losslessly as a JPEG XL
 * codestream (DNG 1.7, Compression 52546 — the same flavor as iPhone
 * ProRAW), roughly halving single-frame and HDR+ merged DNG sizes on noisy
 * phone sensors. Packed captures support lossless JPEG. Float DNGs and
 * linear RGB DNGs use their own export paths.
 *
 * Compatibility warning (shown in Settings): Adobe Lightroom / Camera Raw /
 * DNG Converter 16+ and Apple Photos read JXL DNGs; darktable (rawspeed)
 * and most LibRaw-based tools do not yet.
 */
enum class DngCompression(val preferenceValue: String, val label: String) {
    UNCOMPRESSED("uncompressed", "Uncompressed (widest compatibility)"),
    LOSSLESS_JPEG("lossless_jpeg", "Lossless JPEG (broad compatibility)"),
    JXL("jxl", "JXL lossless (DNG 1.7, smaller)");

    companion object {
        fun fromPreference(value: String?): DngCompression =
            entries.firstOrNull { it.preferenceValue == value } ?: UNCOMPRESSED
    }
}
