// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Test

/** The app loads the committed vf .spv files, so each must be built from the current .comp. */
class VfSpirvFreshTest {
    private val root = generateSequence(File("").absoluteFile) { it.parentFile }
        .first { File(it, "settings.gradle.kts").exists() || File(it, "settings.gradle").exists() }
    private val shaders = File(root, "app/src/main/assets/shaders/vf")

    private fun sha256(bytes: ByteArray) =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    @Test
    fun committedSpirvMatchesItsSource() {
        val rows = File(root, "tools/gpu/shader-analysis/vf_spv_manifest.txt").readLines().map { it.split(" ") }
        val stale = rows.filter { row ->
            val sources = row.drop(3).map { File(shaders, it).readBytes() }.reduce(ByteArray::plus)
            sha256(File(shaders, row[0]).readBytes()) != row[1] || sha256(sources) != row[2]
        }.map { it[0] }
        assertEquals("Stale SPIR-V: run tools/gpu/shader-analysis/build_vf_spv.sh", emptyList<String>(), stale)
        assertEquals(
            shaders.list().orEmpty().filter { it.endsWith(".spv") }.sorted(),
            rows.map { it[0] }.sorted(),
        )
    }
}
