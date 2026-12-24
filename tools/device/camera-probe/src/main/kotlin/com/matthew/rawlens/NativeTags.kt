// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Vendor tags by number through the NDK, including the ones missing from every Java key list. */
internal object NativeTags {
    class Tag(val id: Int, val type: String, val values: List<String>)

    private val loaded = runCatching { System.loadLibrary("cameraprobe") }.isSuccess

    private external fun vendorTags(metadata: Any): String?
    private external fun templateTags(id: String, which: Int): String?

    /** [metadata] = CameraCharacteristics or a capture result; null when the phone cannot tell (Android 10). */
    fun of(metadata: Any): List<Tag>? = if (loaded) runCatching { vendorTags(metadata) }.getOrNull()?.let(::parse) else null
    fun ofTemplate(id: String, which: Int): List<Tag>? = if (loaded) runCatching { templateTags(id, which) }.getOrNull()?.let(::parse) else null

    internal fun parse(text: String): List<Tag> = text.lines().mapNotNull { line ->
        val p = line.trim().split(' ')
        if (p.size < 3) null else p[0].removePrefix("0x").toLongOrNull(16)?.let { Tag(it.toInt(), p[1], p.drop(3)) }
    }

    /** A Qualcomm sensor mode table recognised by its shape, for phones that do not name the tag. */
    fun modeTable(tags: List<Tag>): List<CameraDumpParser.SensorMode> = tags.asSequence().filter { it.type == "int" && it.values.size >= 8 }
        .map { t -> CameraDumpParser.modeTable(t.values.mapNotNull(String::toIntOrNull)).takeIf { modes ->
            modes.size in 1..128 && t.values.size == 2 + modes.size * t.values[1].toInt() &&
                modes.all { it.size.width in 160..40_000 && it.size.height in 120..40_000 && it.fps in 1..1000 }
        } }.firstOrNull { it != null }.orEmpty()
}
