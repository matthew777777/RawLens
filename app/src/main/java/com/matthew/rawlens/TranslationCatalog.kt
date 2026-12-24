// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/**
 * One language: English text -> translation, as in `assets/i18n/<tag>.json`. Pure Kotlin, unit
 * tested in TranslationCatalogTest.
 *
 * The app builds many labels from parts ("Codec: HEVC", "READY • ZSL WARMING"), so a text with no
 * entry of its own is cut at line breaks, bullets and "Title: value" and each part looked up.
 * tools/i18n/extract.py makes the same cuts. Keys may hold {0}, {1}... for values filled in at
 * runtime. Lookup ignores case, since tiles and the status pill restyle capitals.
 */
internal class TranslationCatalog(entries: Map<String, String>, private val locale: Locale) {
    /** Source range [start, end) and its shown text. */
    class Piece(val start: Int, val end: Int, val text: String)

    private class Template(val pattern: Regex, val anchor: String, val weight: Int, val key: String, val value: String)

    private val exact = HashMap<String, Pair<String, String>>()
    private val templates: List<Template>
    private val memo = ConcurrentHashMap<String, List<Piece>>()

    init {
        val found = ArrayList<Template>()
        for ((key, value) in entries) {
            // An untranslated entry (blank or same as the English) must not hide its parts.
            if (value.isBlank() || value == key) continue
            if (!PLACE.containsMatchIn(key)) {
                exact[normal(key)] = key to value
                continue
            }
            // A broken translation (missing or extra value) falls back to English.
            if (places(key) != places(value)) continue
            val literals = PLACE.split(key)
            val pattern = literals.joinToString("([^\\n•]*?)") { part ->
                part.split(SPACES).joinToString("\\s+") { if (it.isEmpty()) "" else Regex.escape(it) }
            }
            found += Template(Regex(pattern, RegexOption.IGNORE_CASE),
                literals.flatMap { it.split(SPACES) }.maxByOrNull { it.length }.orEmpty().lowercase(Locale.ROOT),
                literals.sumOf { it.length }, key, value)
        }
        templates = found.sortedByDescending { it.weight }
    }

    fun translate(text: String): String {
        val pieces = pieces(text)
        return if (pieces.size == 1) pieces[0].text else pieces.joinToString("") { it.text }
    }

    /** [text] cut into parts in order, covering all of it. */
    fun pieces(text: String): List<Piece> {
        memo[text]?.let { return it }
        val out = ArrayList<Piece>()
        cut(text, 0, 0, out)
        // Live readouts make new texts for ever; the cache only has to hold what is on screen.
        if (memo.size > MEMO_MAX) memo.clear()
        memo[text] = out
        return out
    }

    private fun cut(text: String, at: Int, depth: Int, out: MutableList<Piece>) {
        val body = text.trim()
        if (depth > MAX_DEPTH || !WORD.containsMatchIn(body)) {
            if (text.isNotEmpty()) out += Piece(at, at + text.length, text)
            return
        }
        whole(body, depth)?.let { shown ->
            val from = text.indexOf(body)
            val end = from + body.length
            if (from > 0) out += Piece(at, at + from, text.substring(0, from))
            out += Piece(at + from, at + end, shown)
            if (end < text.length) out += Piece(at + end, at + text.length, text.substring(end))
            return
        }
        for (mark in MARKS) {
            if (!text.contains(mark)) continue
            var from = 0
            while (true) {
                val next = text.indexOf(mark, from)
                val end = if (next < 0) text.length else next
                if (end > from) cut(text.substring(from, end), at + from, depth + 1, out)
                if (next < 0) return
                out += Piece(at + next, at + next + mark.length, mark)
                from = next + mark.length
            }
        }
        val colon = text.indexOf(": ")
        if (colon in 2..MAX_TITLE) {
            cut(text.substring(0, colon), at, depth + 1, out)
            out += Piece(at + colon, at + colon + 2, ": ")
            cut(text.substring(colon + 2), at + colon + 2, depth + 1, out)
            return
        }
        out += Piece(at, at + text.length, text)
    }

    private fun whole(body: String, depth: Int): String? {
        val low = normal(body)
        exact[low]?.let { (key, value) -> return cased(body, key, value) }
        for (template in templates) {
            if (!low.contains(template.anchor)) continue
            val match = template.pattern.matchEntire(body) ?: continue
            val args = match.groupValues.drop(1).map { arg ->
                val parts = ArrayList<Piece>()
                cut(arg, 0, depth + 1, parts)
                parts.joinToString("") { it.text }
            }
            // {n} is the n-th value of the key, whatever order the translation uses.
            val order = PLACE.findAll(template.key).map { it.value }.toList()
            val shown = StringBuilder()
            var from = 0
            // The English text decides the capitals; the values keep their own.
            val shouting = shouts(PLACE.split(template.key).joinToString(" ") { it }, body)
            for (place in PLACE.findAll(template.value)) {
                shown.append(capitals(template.value.substring(from, place.range.first), shouting))
                shown.append(args[order.indexOf(place.value)])
                from = place.range.last + 1
            }
            shown.append(capitals(template.value.substring(from), shouting))
            return shown.toString()
        }
        return null
    }

    private fun capitals(text: String, on: Boolean) = if (on) text.uppercase(locale) else text

    private fun cased(shown: String, key: String, value: String) = capitals(value, shouts(key, shown))

    /** Capitals on screen stay capitals ("OFF" -> "AUS"); "OK" is simply how that word is written. */
    private fun shouts(key: String, shown: String): Boolean =
        shown.none { it.isLowerCase() } && shown.count { it.isLetter() } >= 2 && key != "OK"

    companion object {
        private const val MEMO_MAX = 1500
        private const val MAX_DEPTH = 4
        private const val MAX_TITLE = 48
        private val PLACE = Regex("\\{\\d+\\}")
        private val SPACES = Regex("\\s+")
        private val WORD = Regex("\\p{L}[\\p{L}&]")
        private val MARKS = listOf("\n", "  ⓘ", " • ", " · ")

        private fun normal(text: String) = SPACES.replace(text.trim(), " ").lowercase(Locale.ROOT)
        private fun places(text: String) = PLACE.findAll(text).map { it.value }.toSortedSet()

        /**
         * File to use out of [available] for the phone's [languages] (BCP 47 tags, first choice
         * first), or null for English. The list ends at English: it is what the app is written in.
         */
        fun pick(languages: List<String>, available: Set<String>): String? {
            for (tag in languages) {
                val parts = tag.split('-', '_')
                val language = when (val code = parts[0].lowercase(Locale.ROOT)) {
                    "iw" -> "he"; "in" -> "id"; "ji" -> "yi"; "no" -> "nb"; "tl" -> "fil"
                    else -> code
                }
                if (language == "en") return null
                val region = parts.drop(1).firstOrNull { it.length == 2 }?.uppercase(Locale.ROOT)
                val script = parts.firstOrNull { it.length == 4 }
                    ?: if (language == "zh" && region in setOf("TW", "HK", "MO")) "Hant" else null
                val wanted = listOfNotNull(script?.let { "$language-$it" }, region?.let { "$language-$it" }, language)
                wanted.firstNotNullOfOrNull { name -> available.firstOrNull { it.equals(name, ignoreCase = true) } }
                    ?.let { return it }
                // Another region of the same language still beats English (pt-PT phone, pt-BR file).
                available.filter { it.startsWith("$language-") }.minOrNull()?.let { return it }
            }
            return null
        }

        /** A stand-in language for layout checks: every text about 40 % longer, with accents. */
        fun pseudo(keys: Collection<String>): Map<String, String> = keys.associateWith { key ->
            val accents = mapOf('a' to 'å', 'e' to 'é', 'i' to 'î', 'o' to 'ö', 'u' to 'ü', 'A' to 'Å', 'E' to 'É', 'O' to 'Ö')
            key.map { accents[it] ?: it }.joinToString("") + "~".repeat((PLACE.replace(key, "").length * 2 + 4) / 5)
        }
    }
}
