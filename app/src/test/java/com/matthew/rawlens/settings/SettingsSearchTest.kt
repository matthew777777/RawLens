// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test
import java.io.File

class SettingsSearchTest {
    private val pages = listOf("General", "Photo", "Video", "Exposure", "Burst & ZSL", "Multi-frame", "Noise & detail",
        "Lenses", "Advanced", "About", "Remosaic")

    @Test fun findsByPartIgnoringCaseSpacesAndSpelling() {
        assertEquals(listOf("Peaking color", "Focus peaking"), SettingsSearch.find("PEAK", pages).map { it.title })
        assertEquals("2× super-resolution", SettingsSearch.find("2x super", pages).single().title)
        assertTrue(SettingsSearch.find("false color", pages).any { it.title == "DualGreen false-colour guard" })
        assertEquals(emptyList<SettingsSearch.Hit>(), SettingsSearch.find("  ", pages))
        assertEquals(emptyList<SettingsSearch.Hit>(), SettingsSearch.find("zzz", pages))
    }

    @Test fun exactNameComesFirstAndPagesAreFoundToo() {
        assertEquals("Resolution", SettingsSearch.find("resolution", pages).first().title)
        assertTrue(SettingsSearch.find("video", pages).first().wholePage)
    }

    @Test fun findsTheTranslatedName() {
        val hits = SettingsSearch.find("migawki", pages) { if (it == "Shutter sound") "Dźwięk migawki" else it }
        assertEquals(listOf("Shutter sound"), hits.map { it.title })
    }

    @Test fun aRowIsMatchedByItsWholeName() {
        assertTrue(SettingsSearch.shows("Codec\nHEVC", "Codec"))
        assertTrue(SettingsSearch.shows("JPEG quality: 95%", "JPEG quality"))
        assertFalse(SettingsSearch.shows("Remove hot pixels in merges", "Remove"))
    }

    /** A setting that was renamed or removed must be changed in [SettingsSearch.names] too. */
    @Test fun everyNameStillExistsInTheSettingsCode() {
        val root = listOf(File("src/main/java/com/matthew/rawlens"), File("app/src/main/java/com/matthew/rawlens"))
            .first { it.isDirectory }
        val code = File(root, "settings").walk().filter { it.extension == "kt" && it.name != "SettingsSearch.kt" }
            .joinToString("\n") { it.readText() }
        val gone = SettingsSearch.names.values.flatten().filter { "\"$it" !in code }
        assertEquals(emptyList<String>(), gone)
    }
}
