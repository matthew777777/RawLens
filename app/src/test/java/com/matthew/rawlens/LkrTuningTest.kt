// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The LK-R Lite v2 Lab rows against the native table they index (lkrl_tuning.h). */
class LkrTuningTest {
    private val native: List<String> = run {
        val header = listOf("../tools", "tools").map { File("$it/merge/lkr-lite/src/main/cpp/lkrl_tuning.h") }.first { it.isFile }.readText()
        Regex("^ {2}(k\\w+)( = 0)?,?", RegexOption.MULTILINE).findAll(header.substringAfter("enum Tuning : int {").substringBefore("};"))
            .map { it.groupValues[1] }.toList()
    }

    @Test fun tableHasTheNativeSize() {
        assertEquals("kTuningCount", native.last())
        assertEquals(native.size - 1, LkrTuning.COUNT)
    }

    @Test fun rowsPointAtTheirOwnNativeEntry() {
        val plain = { s: String -> s.replace("_", "").lowercase() }
        val renamed = mapOf("kNotch" to "notch")
        for (e in LkrTuning.Entry.entries)
            assertEquals(plain(e.name), plain(renamed[native[e.index]] ?: native[e.index].drop(1)))
        assertTrue(LkrTuning.Entry.entries.map { it.index }.let { it.size == it.toSet().size })
    }

    @Test fun statusPillKeepsTheShortName() {
        assertEquals("LK-R v2 ON", CaptureStatusPill.prettify("LK-R v2 ON"))
        assertEquals("LK-R v2 Locked • Saving", CaptureStatusPill.prettify("LK-R v2 LOCKED • SAVING"))
    }
}
