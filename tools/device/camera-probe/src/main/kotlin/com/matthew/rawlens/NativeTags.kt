// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Vendor tags by number through the NDK, including the ones missing from every Java key list. */
internal object NativeTags {
    class Tag(val id: Int, val type: String, val values: List<String>)

    private val loaded = runCatching { System.loadLibrary("cameraprobe") }.isSuccess

    private external fun vendorTags(metadata: Any): String?
    private external fun templateTags(id: String, which: Int): String?

    /** Rows of a RAW16 [buffer] whose reader has no CPU flag, tight, little-endian; reads it the way RawLens does. */
    fun rawPixels(buffer: android.hardware.HardwareBuffer, into: java.nio.ByteBuffer): Boolean = loaded && copyRaw(buffer, into)
    private external fun copyRaw(buffer: android.hardware.HardwareBuffer, into: java.nio.ByteBuffer): Boolean

    /** [metadata] = CameraCharacteristics or a capture result; null when the phone cannot tell (Android 10). */
    fun of(metadata: Any): List<Tag>? = if (loaded) runCatching { vendorTags(metadata) }.getOrNull()?.let(::parse) else null
    fun ofTemplate(id: String, which: Int): List<Tag>? = if (loaded) runCatching { templateTags(id, which) }.getOrNull()?.let(::parse) else null

    internal fun parse(text: String): List<Tag> = text.lines().mapNotNull { line ->
        val p = line.trim().split(' ')
        if (p.size < 3) null else p[0].removePrefix("0x").toLongOrNull(16)?.let { Tag(it.toInt(), p[1], p.drop(3)) }
    }

    /**
     * RAW sizes in a vendor stream list that has no name, recognised by its shape (format, width, height, input), with the tag's
     * number. The Galaxy S21+ keeps RAW 9248x6936 of camera 50 only there.
     */
    fun rawSizes(tags: List<Tag>): Map<MtkImgsensorElf.Size, String> = tags.filter { it.type == "int" && it.values.size >= 16 && it.values.size % 4 == 0 }
        .flatMap { t ->
            val rows = t.values.mapNotNull(String::toIntOrNull).chunked(4)
            if (rows.sumOf { it.size } != t.values.size || !rows.all { it[0] in 32..38 && it[1] in 160..40_000 && it[2] in 120..40_000 && it[3] in 0..1 }) emptyList()
            else rows.filter { it[0] == 32 && it[3] == 0 }.map { MtkImgsensorElf.Size(it[1], it[2]) to "%08X".format(t.id) }
        }.toMap()

    /** A Qualcomm sensor mode table recognised by its shape, for phones that do not name the tag. */
    fun modeTable(tags: List<Tag>): List<CameraDumpParser.SensorMode> = tags.asSequence().filter { it.type == "int" && it.values.size >= 8 }
        .map { t -> CameraDumpParser.modeTable(t.values.mapNotNull(String::toIntOrNull)).takeIf { modes ->
            modes.size in 1..128 && t.values.size == 2 + modes.size * t.values[1].toInt() &&
                modes.all { it.size.width in 160..40_000 && it.size.height in 120..40_000 && it.fps in 1..1000 }
        } }.firstOrNull { it != null }.orEmpty()
}
