// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.matthew.rawlens.SensorModeProbe.Verdict
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class RunJournalTest {
    @get:Rule val folder = TemporaryFolder()
    private val phone = RunJournal.Companion.Phone("v34", "maker/phone:17")

    private fun attempt(text: String, camera: String = "2"): SensorModeProbe.Attempt {
        val route = RootSensorScan.Route(text)
        return SensorModeProbe.Attempt(RootSensorScan.Candidate("HAL id 2", 4, "4000x3000@30", "", listOf(route), emptyList()), route, camera, MtkImgsensorElf.Size(4000, 3000), false)
    }

    @Test fun answersSurviveAndCarryOn() {
        val file = folder.root.resolve("a/journal")
        val a = attempt("one"); val b = attempt("two")
        val raw = SensorModeProbe.Outcome(a, Verdict.WORKS, "runs \"mode\"\nline", 37, 29.97f, mapOf("k.mode" to "4", "e" to ""), 2, 1, "codes", true, true,
            SensorModeProbe.Levels(70, 15408, 0.25f, 16), SensorModeProbe.Told(64f, 1023))
        val checked = raw.copy(note = "checked", verdict = Verdict.UNCONFIRMED)
        val failed = SensorModeProbe.Outcome(b, Verdict.FAILED, "no")
        assertNull(RunJournal.open(file, phone))
        RunJournal.start(file, phone, "20261224_1").apply { add(raw, checked); add("tests of camera 2") }
        // The app dies in the middle of a line, the next run goes on, stops too, and a third takes over.
        file.appendText("{\"route\": \"cut")
        RunJournal.open(file, phone)!!.apply {
            assertEquals(2, size); assertEquals("20261224_1", job)
            assertEquals(raw, raw(a)); assertEquals(checked, checked(a)); assertNull(raw(b)); assertNull(raw(attempt("one", "3")))
            add(failed, failed)
        }
        val third = RunJournal.open(file, phone)!!
        assertEquals(3, third.size); assertEquals(raw, third.raw(a)); assertEquals(failed, third.checked(b))
        assertTrue(third.has("tests of camera 2")); assertTrue(!third.has("buffers of camera 2"))
    }

    @Test fun anotherProbeOrPhoneSoftwareStartsOver() {
        val file = folder.root.resolve("journal")
        RunJournal.start(file, phone, "1").add("tests of camera 0")
        assertNotNull(RunJournal.open(file, phone))
        assertNull(RunJournal.open(file, phone.copy(probe = "v35"))); assertNull(RunJournal.open(file, phone.copy(build = "maker/phone:18")))
        RunJournal.start(file, phone, "2")
        assertNull(RunJournal.open(file, phone))
        file.writeText("garbage"); assertNull(RunJournal.open(file, phone))
    }
}
