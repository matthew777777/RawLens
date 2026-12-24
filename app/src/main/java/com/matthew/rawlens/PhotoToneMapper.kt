// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Persisted with the develop contract, including queued captures and offline merges. */
enum class PhotoToneMapper(val label: String) {
    AGX("AgX"), SIGMOID("Sigmoid"), ACES_2("ACES 2.0"), OPENDRT("OpenDRT");
    val shaderMode: Int get() = when(this) { AGX -> 0; SIGMOID -> 2; ACES_2 -> 3; OPENDRT -> 4 }

    /**
     * The photo output shader built for this mapper alone. With all four in one program the Mali-G615
     * needs 64 registers and runs at half occupancy; each alone needs 32 in the JPEG / JXL pass.
     */
    fun specialize(source: String): String {
        check(MODE_UNIFORM in source) { "Tone mapper switch is missing" }
        return source.replace(MODE_UNIFORM, "const highp int u_basic = $shaderMode;")
    }

    companion object {
        private const val MODE_UNIFORM = "uniform highp int u_basic;"
        /** Uniforms that only some mappers read: absent from the other mappers' programs. */
        fun ownsUniform(name: String) = name == "u_basic" || name == "u_highlight_shoulder" || name.startsWith("u_agx_")

        const val PREFERENCE_KEY = "jpeg_tone_mapper"
        val selectable: List<PhotoToneMapper> = entries

        fun fromPreference(value: String?): PhotoToneMapper =
            selectable.firstOrNull { it.name == value } ?: SIGMOID
    }
}
