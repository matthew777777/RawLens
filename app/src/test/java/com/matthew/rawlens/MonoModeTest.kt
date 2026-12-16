// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class MonoModeTest {
    @Test fun offIsDefaultAndOldNamesMigrateToClean() {
        assertEquals(MonoMode.OFF, MonoSettings().mode)
        for (value in listOf(null, "unknown", "OFF")) {
            assertEquals(MonoMode.OFF, MonoMode.fromPreference(value))
        }
        for (value in listOf("AUTO", "DIRECT", "CLEAN")) {
            assertEquals(MonoMode.CLEAN, MonoMode.fromPreference(value))
        }
        assertEquals(MonoMode.DETAIL, MonoMode.fromPreference("DETAIL"))
    }
    @Test fun cycleContainsOnlyExplicitModes() {
        assertEquals(listOf(MonoMode.OFF, MonoMode.DETAIL, MonoMode.CLEAN, MonoMode.QUINCUNX), MonoMode.entries.toList())
        assertEquals(MonoMode.OFF, MonoMode.QUINCUNX.next())
    }
}
