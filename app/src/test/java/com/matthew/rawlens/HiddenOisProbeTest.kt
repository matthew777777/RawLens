// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.SharedPreferences
import android.hardware.camera2.CameraMetadata
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HiddenOisProbeTest {
    private val ON = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
    private val OFF = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF

    @Test fun notHiddenNeverRequests() {
        val p = HiddenOisProbe(FakePrefs()).apply { bind("0", false) }
        assertEquals(HiddenOisProbe.Verdict.NOT_HIDDEN, p.verdict)
        assertFalse(p.requestable)
        assertFalse(p.onResult(true, ON))
    }

    @Test fun reportedOnConfirmsAndIsRemembered() {
        val prefs = FakePrefs()
        val p = HiddenOisProbe(prefs).apply { bind("4", true) }
        assertTrue(p.requestable)
        assertFalse(p.confirmed)
        repeat(HiddenOisProbe.CONFIRM_RESULTS - 1) { assertFalse(p.onResult(true, ON)) }
        assertTrue(p.onResult(true, ON))
        assertTrue(p.confirmed)
        val again = HiddenOisProbe(prefs).apply { bind("4", true) }
        assertEquals(HiddenOisProbe.Verdict.WORKS, again.verdict)
    }

    @Test fun reportedOffRefusesAndIsRemembered() {
        val prefs = FakePrefs()
        val p = HiddenOisProbe(prefs).apply { bind("4", true) }
        repeat(HiddenOisProbe.MAX_OFF_RESULTS - 1) { assertFalse(p.onResult(true, OFF)) }
        assertTrue(p.onResult(true, null))
        assertFalse(p.requestable)
        assertEquals(HiddenOisProbe.Verdict.REFUSED, HiddenOisProbe(prefs).apply { bind("4", true) }.verdict)
    }

    @Test fun returnedModeGovernsRegardlessOfRequest() {
        // PhotonCamera Auto semantics: no key is sent, so OFF results mean the
        // HAL template itself leaves OIS off — the trial refuses on those.
        val p = HiddenOisProbe(FakePrefs()).apply { bind("4", true) }
        repeat(HiddenOisProbe.MAX_OFF_RESULTS - 1) { assertFalse(p.onResult(false, OFF)) }
        assertTrue(p.onResult(false, OFF))
        assertEquals(HiddenOisProbe.Verdict.REFUSED, p.verdict)
        // And ON results under an unset key confirm the template runs OIS.
        val q = HiddenOisProbe(FakePrefs()).apply { bind("4", true) }
        repeat(HiddenOisProbe.CONFIRM_RESULTS - 1) { assertFalse(q.onResult(false, ON)) }
        assertTrue(q.onResult(false, ON))
        assertEquals(HiddenOisProbe.Verdict.WORKS, q.verdict)
    }

    @Test fun failedFramesAndRejectedRequestRefuse() {
        // Failure before any ON result refuses at once.
        val p = HiddenOisProbe(FakePrefs()).apply { bind("4", true) }
        assertTrue(p.onFailure(true, 0))
        assertEquals(HiddenOisProbe.Verdict.REFUSED, p.verdict)
        // After ON results, the 3-failure budget applies.
        val r = HiddenOisProbe(FakePrefs()).apply { bind("4", true) }
        assertFalse(r.onResult(true, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON))
        repeat(HiddenOisProbe.MAX_FAILURES - 1) { assertFalse(r.onFailure(true, 0)) }
        assertTrue(r.onFailure(true, 0))

        val q = HiddenOisProbe(FakePrefs()).apply { bind("4", true) }
        assertTrue(q.onRequestRejected("bad value"))
        assertFalse(q.requestable)
    }

    @Test fun unfinishedTrialsEventuallyRefuse() {
        val prefs = FakePrefs()
        repeat(HiddenOisProbe.MAX_UNDECIDED_TRIALS) {
            assertEquals(HiddenOisProbe.Verdict.TRIAL, HiddenOisProbe(prefs).apply { bind("4", true) }.verdict)
        }
        assertEquals(HiddenOisProbe.Verdict.REFUSED, HiddenOisProbe(prefs).apply { bind("4", true) }.verdict)
        // Another camera has its own trial.
        assertEquals(HiddenOisProbe.Verdict.TRIAL, HiddenOisProbe(prefs).apply { bind("0", true) }.verdict)
    }

    private class FakePrefs : SharedPreferences {
        val map = HashMap<String, Any?>()
        override fun getAll(): MutableMap<String, *> = map
        override fun getString(key: String?, defValue: String?) = map[key] as String? ?: defValue
        override fun getStringSet(key: String?, defValues: MutableSet<String>?) = defValues
        override fun getInt(key: String?, defValue: Int) = map[key] as Int? ?: defValue
        override fun getLong(key: String?, defValue: Long) = map[key] as Long? ?: defValue
        override fun getFloat(key: String?, defValue: Float) = map[key] as Float? ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean) = map[key] as Boolean? ?: defValue
        override fun contains(key: String?) = map.containsKey(key)
        override fun registerOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            override fun putString(key: String?, value: String?) = apply { map[key!!] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = this
            override fun putInt(key: String?, value: Int) = apply { map[key!!] = value }
            override fun putLong(key: String?, value: Long) = apply { map[key!!] = value }
            override fun putFloat(key: String?, value: Float) = apply { map[key!!] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { map[key!!] = value }
            override fun remove(key: String?) = apply { map.remove(key) }
            override fun clear() = apply { map.clear() }
            override fun commit() = true
            override fun apply() {}
        }
    }
}
