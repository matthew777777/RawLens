// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Mfsrv2SettingsTest {
    @Test fun autoOutputByDefaultAndForUnknownValues() {
        assertEquals(Mfsrv2Output.AUTO, MfsrSettings.fromPreferences(emptyMap<String, Any>()).mfsrv2Output)
        assertEquals(Mfsrv2Output.AUTO, MfsrSettings.fromPreferences(mapOf("mfsrv2_output" to "nonsense")).mfsrv2Output)
    }

    @Test fun everyOutputSurvivesSaving() {
        for (o in Mfsrv2Output.entries)
            assertEquals(o, MfsrSettings.fromPreferences(MfsrSettings(mfsrv2Output = o).toPreferences()).mfsrv2Output)
    }

    /** Someone who used the old MFSR keeps MFSR on, at the same size; its removed switches change nothing. */
    @Test fun oldMfsrUsersMoveOver() {
        val old = mapOf("mfsr_enabled" to true, "mfsr_engine" to "MFSR", "mfsr_full_res" to true, "mfsrv2" to false,
            "mfsr_s3" to false, "mfsr_kernelnet" to false, "mfsr_experimental_two_band" to true, "mfsr_rt_sharpen" to true)
        assertEquals(MfsrSettings(enabled = true, mfsrFullRes = true), MfsrSettings.fromPreferences(old))
    }

    @Test fun shortMemoryDropsTwoTimesThenFrames() {
        val px = 12_500_000L
        fun need(n: Int, s: Int) = Mfsrv2Merge.estimateBytes(px, n, s, cfa = false)
        assertEquals(2 to 16, Mfsrv2Merge.plan(px, 16, twoTimes = true, cfa = false, budget = null))
        assertEquals(2 to 16, Mfsrv2Merge.plan(px, 16, twoTimes = true, cfa = false, budget = need(16, 2)))
        assertEquals(1 to 16, Mfsrv2Merge.plan(px, 16, twoTimes = true, cfa = false, budget = need(16, 2) - 1))
        assertEquals(1 to 8, Mfsrv2Merge.plan(px, 16, twoTimes = false, cfa = false, budget = need(8, 1)))
        assertEquals(1 to 16, Mfsrv2Merge.plan(px, 16, twoTimes = true, cfa = true, budget = null))
        assertEquals(null, Mfsrv2Merge.plan(px, 16, twoTimes = false, cfa = false, budget = need(2, 1) - 1))
    }

    @Test fun mirroringPutsRedFirst() {
        for (pattern in BayerPattern.entries) {
            val (fx, fy) = Mfsrv2Merge.flips(pattern)
            // Mirrored even-sized frame: sample (0, 0) comes from the cell's (fx, fy).
            assertEquals(CfaColor.RED, pattern.colorAt(fx, fy))
            assertEquals(CfaColor.BLUE, pattern.colorAt(1 - fx, 1 - fy))
        }
    }

    @Test fun twoTimesNeedsMoreMemoryThanOneAndCfaLess() {
        val px = 12_500_000L
        val one = Mfsrv2Merge.estimateBytes(px, 8, 1, cfa = false)
        // Measured peaks on a Mali-G615, 8 frames: 0.98 GB at 1x, 1.93 GB at 2x. Above them, but not so far that 2x is refused for nothing.
        // 1x with the learned kernels: 66 MiB more, both limits moved by that.
        assertTrue(one in 1_049_000_000L..1_369_000_000L)
        assertTrue(Mfsrv2Merge.estimateBytes(px, 8, 2, cfa = false) in 1_930_000_000L..2_200_000_000L)
        assertTrue(Mfsrv2Merge.estimateBytes(px, 8, 1, cfa = true) < one)
        assertTrue(Mfsrv2Merge.estimateBytes(px, 16, 1, cfa = false) > one)
    }

    @Test fun untouchedLabSendsNothingAndEveryChangeSendsOneSwitch() {
        for (e in Mfsrv2Tuning.Entry.entries) {
            assertEquals(null, e.switchFor(e.default))
            for (v in listOf(e.min, e.max)) if (v != e.default)
                assertTrue(e.name, e.switchFor(v)!!.matches(Regex("MFSRV2_[A-Z_]+=[0-9.]+")))
        }
        assertEquals("MFSRV2_GUARD=50", Mfsrv2Tuning.Entry.GUARD.switchFor(.5f))
        assertEquals(null, Mfsrv2Tuning.Entry.NIGHT.switchFor(0f))
        assertEquals("MFSRV2_NIGHT=1", Mfsrv2Tuning.Entry.NIGHT.switchFor(1f))
        assertEquals("MFSRV2_ALIGN_HALF=0", Mfsrv2Tuning.Entry.FAST_ALIGN.switchFor(0f))
    }

    @Test fun shadersAreCompiledAgainOnlyWhenTheSettingsNeedOthers() {
        val s = MfsrSettings(enabled = true)
        val key = Mfsrv2Merge.warmKey(s, listOf("MFSRV2_B=1", "MFSRV2_A=1"))
        assertEquals(key, Mfsrv2Merge.warmKey(s.copy(keepSourceBurst = true), listOf("MFSRV2_A=1", "MFSRV2_B=1")))
        assertTrue(key != Mfsrv2Merge.warmKey(s.copy(mfsrFullRes = true), listOf("MFSRV2_A=1", "MFSRV2_B=1")))
        assertTrue(key != Mfsrv2Merge.warmKey(s, emptyList()))
        // CFA RAW is always 1x
        val cfa = s.copy(mfsrv2Output = Mfsrv2Output.CFA_RAW)
        assertEquals(Mfsrv2Merge.warmKey(cfa, emptyList()), Mfsrv2Merge.warmKey(cfa.copy(mfsrFullRes = true), emptyList()))
        assertFalse('\n' in key)
    }
}
