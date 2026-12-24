// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BurstSaveModeTest {
    @Test fun parsesStoredValues() {
        assertEquals(BurstSaveMode.CRAW_ONLY, BurstSaveMode.parse("craw_only"))
        assertEquals(BurstSaveMode.CRAW, BurstSaveMode.parse("craw"))
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.parse("off"))
    }

    @Test fun legacyBooleanStringsMeanBurstOnly() {
        // RawLens's old boolean switch meant "burst instead of photo", unlike
        // PhotonCamera's legacy true (its ZIP form, which RawLens omits).
        assertEquals(BurstSaveMode.CRAW_ONLY, BurstSaveMode.parse("true"))
        assertEquals(BurstSaveMode.CRAW_ONLY, BurstSaveMode.parse("1"))
        assertEquals(BurstSaveMode.CRAW_ONLY, BurstSaveMode.parse(true))
        assertEquals(BurstSaveMode.CRAW_ONLY, BurstSaveMode.fromLegacyBoolean(true))
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.fromLegacyBoolean(false))
    }

    @Test fun unknownValuesFallBackToOff() {
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.parse(null))
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.parse(""))
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.parse("zip"))
        assertEquals(BurstSaveMode.OFF, BurstSaveMode.parse(false))
    }

    @Test fun valuesRoundTrip() {
        for (mode in BurstSaveMode.entries) {
            assertEquals(mode, BurstSaveMode.parse(mode.value))
        }
    }

    @Test fun archivesOnlyForCrawForms() {
        assertFalse(BurstSaveMode.OFF.archives)
        assertTrue(BurstSaveMode.CRAW.archives)
        assertTrue(BurstSaveMode.CRAW_ONLY.archives)
    }
}
