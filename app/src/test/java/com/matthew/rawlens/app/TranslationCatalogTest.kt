// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TranslationCatalogTest {
    private val german = TranslationCatalog(mapOf(
        "Off" to "Aus", "Codec" to "Codec-Typ", "Frame rate" to "Bildrate", "READY" to "Bereit",
        "Settings" to "Einstellungen", "Scope" to "Messbild", "Level" to "",
        "Switch to {0} lens, camera {1}" to "Kamera {1}: zu Objektiv {0} wechseln",
        "{0} ON" to "{0} an", "SAVED {0}" to "{0} gespeichert", "Delete {0}?" to "Löschen?",
        "{0} waiting · {1} saved" to "{0} warten · {1} gesichert",
        "Got it" to "Verstanden"), Locale.GERMAN)

    @Test fun exactTextIgnoresCaseAndKeepsCapitals() {
        assertEquals("Aus", german.translate("Off"))
        assertEquals("AUS", german.translate("OFF"))
        assertEquals("BEREIT", german.translate("READY"))
        assertEquals("Bereit", german.translate("Ready"))
    }

    @Test fun composedTextIsTranslatedByPart() {
        assertEquals("Bildrate: 30FPS", german.translate("Frame rate: 30FPS"))
        assertEquals("Bildrate\nAus", german.translate("Frame rate\nOff"))
        assertEquals("BEREIT • ZSL 4/8", german.translate("READY • ZSL 4/8"))
        assertEquals("Einstellungen  ⓘ", german.translate("Settings  ⓘ"))
        assertEquals("  Aus ", german.translate("  Off "))
    }

    @Test fun valuesMoveWithTheTranslation() {
        assertEquals("Kamera 3: zu Objektiv 5× wechseln", german.translate("Switch to 5× lens, camera 3"))
        assertEquals("LK-R AN", german.translate("LK-R ON"))
        assertEquals("DNG GESPEICHERT", german.translate("SAVED DNG"))
        assertEquals("2 warten · 5 gesichert", german.translate("2 waiting · 5 saved"))
    }

    @Test fun missingBlankOrBrokenEntriesStayEnglish() {
        assertEquals("Unknown text", german.translate("Unknown text"))
        assertEquals("Level", german.translate("Level"))
        assertEquals("Delete Zoom?", german.translate("Delete Zoom?"))
        assertEquals("1/120", german.translate("1/120"))
        assertEquals("", german.translate(""))
    }

    @Test fun piecesCoverTheWholeSource() {
        for (text in listOf("READY • ZSL 4/8", "Frame rate: 30FPS\nOff", " Off  ⓘ", "a • • b", "\n\n", "Codec: ")) {
            var at = 0
            for (piece in german.pieces(text)) { assertEquals(text, at, piece.start); at = piece.end }
            assertEquals(text, text.length, at)
        }
    }

    @Test fun languageFollowsThePhone() {
        val files = setOf("de", "zh", "pt-BR", "he", "sr-Latn")
        fun pick(vararg tags: String) = TranslationCatalog.pick(tags.toList(), files)
        assertEquals("de", pick("de-AT"))
        assertEquals("zh", pick("zh-Hans-CN"))
        assertEquals("pt-BR", pick("pt-PT"))
        assertEquals("he", pick("iw-IL"))
        assertEquals("sr-Latn", pick("sr-Latn-RS"))
        assertEquals("de", pick("pl-PL", "de-DE"))
        assertNull(pick("en-US", "de-DE"))
        assertNull(pick("pl-PL"))
    }

    @Test fun everyLanguageFileIsUsable() {
        fun load(file: File) = VendorKeyJson.parseObject(file.readText()).mapValues { it.value as String }
        val dir = File("src/main/assets/i18n")
        val english = load(File(dir, "en.json"))
        assertTrue(english.size > 1000)
        english.forEach { (key, value) -> assertEquals(key, value) }
        val places = Regex("\\{\\d+\\}")
        for (file in dir.listFiles()!!.filter { it.extension == "json" }) load(file).forEach { (key, value) ->
            if (value.isNotBlank()) assertEquals("${file.name}: $key",
                places.findAll(key).map { it.value }.toSet(), places.findAll(value).map { it.value }.toSet())
        }
    }

    @Test fun everyEnglishTextIsFoundAtRuntime() {
        val keys = VendorKeyJson.parseObject(File("src/main/assets/i18n/en.json").readText()).keys
        val pseudo = TranslationCatalog(TranslationCatalog.pseudo(keys), Locale.ROOT)
        val lost = keys.filter { key ->
            val shown = key.replace(Regex("\\{\\d+\\}"), "7")
            pseudo.translate(shown) == shown
        }
        assertEquals(emptyList<String>(), lost)
    }
}
