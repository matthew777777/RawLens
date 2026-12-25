// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ExperimentalLensesTest {
    @Test fun onlyLensesThatAskForMoreAreExperimental() {
        val lenses = DeviceLensProfiles.matching("23127PN0CG", "houji").single().lenses.associateBy { it.name }
        listOf("0.6x", "1x", "3.2x", "SELF").forEach { assertFalse(it, ExperimentalLenses.special(lenses.getValue(it))) }
        listOf("1xD", "2x", "H1x", "H32").forEach { assertTrue(it, ExperimentalLenses.special(lenses.getValue(it))) }
    }

    @Test fun onlyRealFailuresCount() {
        listOf("CAPTURE ERROR", "CAPTURE TIMEOUT", "CAPTURE FAILED: reason 0", "50 MP SESSION REFUSED", "50 MP PREVIEW REFUSED")
            .forEach { assertTrue(it, ExperimentalLenses.failed(it)) }
        listOf(null, "CAPTURE ERROR: no exposure yet", "CAPTURE ERROR: camera not ready", "SAVING PREVIOUS PHOTO")
            .forEach { assertFalse("$it", ExperimentalLenses.failed(it)) }
    }

    @Test fun goesBackToTheNormalLensOfTheSameCameraFirst() {
        assertEquals("2", ExperimentalLenses.normal("lens:x", listOf("2" to false, "0" to false)))
        assertEquals("0", ExperimentalLenses.normal("4", listOf("4" to true, "3" to true, "0" to false)))
        assertNull(ExperimentalLenses.normal("4", listOf("4" to true, "3" to true)))
    }
}
