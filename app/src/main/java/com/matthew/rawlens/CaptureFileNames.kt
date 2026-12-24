// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/**
 * Single source of truth for capture file names.
 *
 * Scheme: `IMG_YYYYMMDD_HHMMSS_mmm[_TYPE].ext` (e.g. `IMG_20260910_133342_527.dng`).
 *
 * Properties:
 * - Unique per millisecond; burst/source frames sharing one timestamp stay unique via `_Fxx`.
 * - Lexicographically sortable in chronological order.
 * - Human-readable; capture parameters (ISO, shutter, WB, EV, sensor ID) belong in
 *   DNG/EXIF metadata, never in the name.
 * - Every output of one capture shares the same timestamp stem so related files group
 *   together: `IMG_<ts>.dng` + `IMG_<ts>.jpg`, or `IMG_<ts>_F00.dng` … + `IMG_<ts>_HDR.dng`.
 */
object CaptureFileNames {
    // PhotonCamera-parity naming. Future SR hook: re-add TYPE_SR/TYPE_MOSAIC here.
    const val PREFIX = "IMG"
    const val TYPE_HDR = "HDR"
    const val TYPE_RAW = "RAW"
    const val TYPE_LINEAR = "LINEAR"
    const val TYPE_AI = "AI"
    const val TYPE_HDRPLUS = "HDRPLUS"
    const val TYPE_MFSR = "MFSR"
    const val TYPE_LKR = "LK-R"
    const val TYPE_BURST = "BURST"
    const val TYPE_BW = "BW"
    const val TYPE_PANO = "PANO"

    private const val STEM_PATTERN = "yyyyMMdd_HHmmss_SSS"

    private val stemFormat = ThreadLocal.withInitial {
        SimpleDateFormat(STEM_PATTERN, Locale.US).apply {
            timeZone = TimeZone.getDefault()
        }
    }

    /** `IMG_20260910_133342_527` — shared stem for every output of one capture. */
    fun stem(captureTimeMillis: Long): String =
        "${PREFIX}_${requireNotNull(stemFormat.get()).format(captureTimeMillis)}"

    /**
     * Full display name. [typeSuffix] must be null/blank, a known sharp-merge type, or `[A-Za-z0-9]+`
     * (e.g. `HDR`, `F00`); anything else is rejected so exposure metadata
     * (`-2EV`, `+`, spaces) can never leak back into file names.
     */
    fun fileName(captureTimeMillis: Long, typeSuffix: String?, extension: String): String {
        require(extension.matches(EXTENSION_REGEX)) { "Unsupported extension: $extension" }
        val suffix = typeSuffix?.takeIf { it.isNotBlank() }?.let {
            require(it.matches(SUFFIX_REGEX) || it.uppercase(Locale.US) in SHARP_MERGE_SUFFIXES) {
                "File suffix must be alphanumeric or a known sharp-merge type: $it"
            }
            "_${it.uppercase(Locale.US)}"
        }.orEmpty()
        return "${stem(captureTimeMillis)}$suffix.$extension"
    }

    /**
     * Appends `_<lut>` before the extension, e.g. `IMG_<ts>_HDR_Kodak-2383.jpg`. The LUT name is
     * reduced to `[A-Za-z0-9-]`, `.cube` dropped, max 32 chars; a blank result leaves the name unchanged.
     */
    fun withLutName(displayName: String, lutName: String?): String {
        val tag = lutName?.substringBeforeLast(".cube")?.substringBeforeLast(".CUBE")
            ?.replace(Regex("[^A-Za-z0-9]+"), "-")?.trim('-')?.take(32)?.trim('-')
        if (tag.isNullOrEmpty()) return displayName
        val dot = displayName.lastIndexOf('.')
        return displayName.substring(0, dot) + "_" + tag + displayName.substring(dot)
    }

    /** Plain single-shot DNG: `IMG_<ts>.dng`. */
    fun singleDng(captureTimeMillis: Long): String = fileName(captureTimeMillis, null, "dng")

    /** Plain single-shot JPEG sharing its DNG's stem: `IMG_<ts>.jpg`. */
    fun singleJpeg(captureTimeMillis: Long): String = fileName(captureTimeMillis, null, "jpg")

    /** Merged HDR outputs: `IMG_<ts>_HDR.dng` / `IMG_<ts>_HDR.jpg`. */
    fun hdrDng(captureTimeMillis: Long): String = fileName(captureTimeMillis, TYPE_HDR, "dng")

    fun hdrJpeg(captureTimeMillis: Long): String = fileName(captureTimeMillis, TYPE_HDR, "jpg")

    // Future SR hook: srDng() (IMG_<ts>_SR.dng) here.

    /** HDR+ merged outputs: `IMG_<ts>_HDRPLUS.dng/jpg`. */
    fun hdrPlusDng(captureTimeMillis: Long): String = fileName(captureTimeMillis, TYPE_HDRPLUS, "dng")

    /** B&W photosite DNG (monochrome LinearRaw): `IMG_<ts>_BW.dng`, `IMG_<ts>_HDRPLUS_BW.dng`. */
    fun monoDng(captureTimeMillis: Long, type: String? = null): String =
        fileName(captureTimeMillis, if (type == null) TYPE_BW else "${type}_$TYPE_BW", "dng")

    /** Stitched panorama: `IMG_<ts>_PANO.<extension>`. */
    fun panorama(captureTimeMillis: Long, extension: String): String = fileName(captureTimeMillis, TYPE_PANO, extension)

    /** Linear RGB prime DNG from burst merge: `IMG_<ts>_LINEAR.dng`. */
    fun linearRgbDng(captureTimeMillis: Long): String = fileName(captureTimeMillis, TYPE_LINEAR, "dng")

    // Future SR hook: mosaicSrDng() (IMG_<ts>_MOSAIC.dng) here.

    /** Burst/bracket source frame: `IMG_<ts>_F00.dng`, `IMG_<ts>_F01.dng`, … */
    fun bracketDng(captureTimeMillis: Long, index: Int): String {
        require(index in 0..99) { "Bracket index out of range: $index" }
        return fileName(captureTimeMillis, "F%02d".format(index), "dng")
    }

    /** Offline-merge burst take: `IMG_<ts>_BURST.craw` (recordingType=BURST, never a video take). */
    fun burstCraw(captureTimeMillis: Long): String = fileName(captureTimeMillis, TYPE_BURST, "craw")

    private val SHARP_MERGE_SUFFIXES = setOf(TYPE_MFSR, TYPE_LKR)
    private val SUFFIX_REGEX = Regex("[A-Za-z0-9]+")
    private val EXTENSION_REGEX = Regex("[A-Za-z0-9]{2,5}")
}
