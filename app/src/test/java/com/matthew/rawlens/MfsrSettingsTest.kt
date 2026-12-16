// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MfsrSettingsTest {
    @Test fun mfsrLabUsesIndependentDetailAndFlatDenoiseByDefault() {
        assertEquals(1f, MfsrTuning.Entry.INDEPENDENT_WIDTHS.defaultValue(), 0f)
        assertEquals(0.85f, MfsrTuning.Entry.K_DETAIL.defaultValue(), 0f)
        assertEquals(1.30f, MfsrTuning.Entry.K_DENOISE.defaultValue(), 0f)
    }

    @Test fun removedLkrKernelNetSwitchIsIgnored() {
        // KernelNet was removed from LK-R (2026-11-20); a saved choice must not change anything.
        assertEquals(MfsrSettings(), MfsrSettings.fromPreferences(mapOf("lkr_kernelnet_denoise" to false)))
    }

    @Test fun preferencesSurviveReload() {
        for (enabled in listOf(false, true)) {
            val original = MfsrSettings(enabled = enabled, keepSourceBurst = enabled)
            assertEquals(original, MfsrSettings.fromPreferences(original.toPreferences()))
        }
    }

    @Test fun legacyFramePreferenceCannotOverrideZslSelection() {
        for (legacy in listOf(2, 8, 15, 99, "junk")) {
            val settings = MfsrSettings.fromPreferences(mapOf("mfsr_frames" to legacy))
            assertEquals(MfsrSettings(), settings)
            assertEquals(12, settings.activeFrameCount(12))
            assertEquals(false, settings.toPreferences().containsKey("mfsr_frames"))
        }
    }

    @Test fun followsZslWithMfsrOnlyCeiling() {
        val settings = MfsrSettings(enabled = true)
        val ceiling = MfsrSettings.MAX_MERGE_FRAMES   // 30 since a157caaa (merges use the whole burst)
        for (count in 2..ceiling) assertEquals(count, settings.activeFrameCount(count))
        assertEquals(2, settings.activeFrameCount(1))
        assertEquals(ceiling, settings.activeFrameCount(ceiling + 10))
    }

    @Test fun lkrFollowsTheFullBurstRange() {
        val settings = MfsrSettings(enabled = true, engine = MfsrEngine.LKR)
        for (count in 2..59) assertEquals(count, settings.activeFrameCount(count))
        assertEquals(59, settings.activeFrameCount(80))
        assertEquals("LK-R\n×40", settings.quickText(MfsrEngine.LKR, 40, 40, true, false))
        for (z in listOf(LkrZoom.X1_5, LkrZoom.X2, LkrZoom.FULL_2X))
            assertEquals(30, settings.copy(lkrZoom = z).activeFrameCount(40))
    }

    @Test fun quickTextUsesConfiguredCountAndWaitsForFullSelection() {
        val on = MfsrSettings(enabled = true)
        val m = MfsrEngine.MFSR
        assertEquals("MFSR\nOFF", MfsrSettings().quickText(m, 12, 12, true, false))
        assertEquals("MFSR\nMERGING", on.quickText(m, 12, 12, true, true))
        assertEquals("MFSR\nUNAVAILABLE", on.quickText(m, 12, 12, false, false))
        assertEquals("MFSR\nWARMING", on.quickText(m, 12, 8, true, false))
        assertEquals("MFSR\n×12", on.quickText(m, 12, 12, true, false))
        assertEquals("MFSR\nWARMING", on.quickText(m, 40, 29, true, false))
        assertEquals("MFSR\n×30", on.quickText(m, 40, 30, true, false))
    }

    @Test fun lkrMiddleReferenceDefaultsOnAndRoundTrips() {
        assertTrue(MfsrSettings().lkrMiddleReference)
        assertTrue(MfsrSettings.fromPreferences(emptyMap<String, Any>()).lkrMiddleReference)
        val off = MfsrSettings(lkrMiddleReference = false)
        assertFalse(MfsrSettings.fromPreferences(off.toPreferences()).lkrMiddleReference)
    }

    @Test fun greenFitDefaultsOnForCompatibleMfsrAndCanBeDisabled() {
        val defaults = MfsrSettings.fromPreferences(emptyMap<String, Any>())
        assertTrue(defaults.useGreenFit)
        val disabled = defaults.copy(greenFit = false)
        assertFalse(MfsrSettings.fromPreferences(disabled.toPreferences()).useGreenFit)
        assertFalse(defaults.copy(mfsrFullRes = true).useGreenFit)
        assertFalse(defaults.copy(zipperFix = false).useGreenFit)
        assertFalse(defaults.copy(twoBand = true).useGreenFit)
    }

    @Test fun rtSharpenDefaultsOffAndRoundTrips() {
        assertFalse(MfsrSettings.fromPreferences(emptyMap<String, Any>()).rtSharpen)
        val enabled = MfsrSettings(rtSharpen = true)
        assertEquals(enabled, MfsrSettings.fromPreferences(enabled.toPreferences()))
    }

    @Test fun kbSr2xDefaultsOffAndRoundTrips() {
        assertFalse(MfsrSettings().mfsrFullRes)
        assertFalse(MfsrSettings.fromPreferences(emptyMap<String, Any>()).mfsrFullRes)
        val on = MfsrSettings(mfsrFullRes = true)
        assertTrue(MfsrSettings.fromPreferences(on.toPreferences()).mfsrFullRes)
    }

    @Test fun wronskiDefaultsAtBothScalesAndTwoBandRequiresOptIn() {
        for (fullRes in listOf(false, true)) {
            val settings = MfsrSettings(mfsrFullRes = fullRes)
            val legacy = mapOf("mfsr_full_res" to fullRes, "mfsr_two_band" to true)
            assertEquals(settings, MfsrSettings.fromPreferences(legacy))
            assertFalse(settings.twoBand)
            val optedIn = settings.copy(twoBand = true)
            assertEquals(optedIn, MfsrSettings.fromPreferences(optedIn.toPreferences()))
        }
    }

    @Test fun lkrDefaultsToNoPrior() {
        assertFalse(MfsrSettings().lkrDctPrior)
        assertFalse(MfsrSettings.fromPreferences(emptyMap<String, Any>()).lkrDctPrior)
        // Settings saved for the removed legacy switches are ignored.
        assertFalse(MfsrSettings.fromPreferences(mapOf("lkr_use_prior" to true, "lkr_paper_parity_v2" to true)).lkrDctPrior)
        // Legacy DCT switch removed 2026-12-06: a stored true is ignored too.
        assertFalse(MfsrSettings.fromPreferences(MfsrSettings(lkrDctPrior = true).toPreferences()).lkrDctPrior)
    }

    @Test fun lkrNpuDenoiseIsOptInAndStoredSeparately() {
        assertFalse(MfsrSettings.fromPreferences(mapOf("lkr_network" to true)).lkrNpuDenoise)
        // The learned path always runs: stored NPU / DCT switches are ignored.
        val settings = MfsrSettings(lkrNpuDenoise = true, lkrNetwork = false, lkrDctPrior = true)
        assertFalse(MfsrSettings.fromPreferences(settings.toPreferences()).lkrNpuDenoise)
    }

    @Test fun lkrNoPriorIsOptInAndPreservesSavedDenoisers() {
        assertFalse(MfsrSettings.fromPreferences(mapOf("lkr_network" to true)).lkrNoPrior)
        val settings = MfsrSettings(lkrNoPrior = true, lkrNetwork = true, lkrNpuDenoise = true, lkrDctPrior = true)
        assertFalse(MfsrSettings.fromPreferences(settings.toPreferences()).lkrNoPrior)
    }

    @Test fun lkrZoomCropsTheCentreAndKeepsSensorOutput() {
        assertEquals(null, LkrZoom.X1.crop(4080, 3060))
        // 2x: centre half, solved at x2 -> exactly 4080x3060
        assertArrayEquals(intArrayOf(1020, 764, 2040, 1530), LkrZoom.X2.crop(4080, 3060))
        // 1.5x: centre 2720x2040, solved at x2 (5440x4080) then resampled to the sensor size
        assertArrayEquals(intArrayOf(680, 510, 2720, 2040), LkrZoom.X1_5.crop(4080, 3060))
        for (z in LkrZoom.entries) z.crop(4080, 3060)?.forEach { assertEquals(0, it % 2) }   // Bayer phase
        assertEquals(LkrZoom.X1_5, LkrZoom.X1.next())
        assertEquals(LkrZoom.FULL_2X, LkrZoom.X2.next())
        assertEquals(LkrZoom.X1, LkrZoom.FULL_2X.next())
        assertEquals(null, LkrZoom.FULL_2X.crop(4080, 3060))
        val z = MfsrSettings(lkrZoom = LkrZoom.X2)
        assertEquals(LkrZoom.X2, MfsrSettings.fromPreferences(z.toPreferences()).lkrZoom)
    }

    @Test fun eachEngineHasItsOwnTile() {
        val lkr = MfsrSettings(enabled = true, engine = MfsrEngine.LKR)
        assertEquals("LK-R\n×12", lkr.quickText(MfsrEngine.LKR, 12, 12, true, false))
        assertEquals("LK-R\n×12", lkr.copy(lkrHdr = LkrHdrMode.ON).quickText(MfsrEngine.LKR, 12, 12, true, false))
        assertEquals("LK-R\n×12", lkr.copy(lkrHdr = LkrHdrMode.OFF).quickText(MfsrEngine.LKR, 12, 12, true, false))
        assertEquals("MFSR\n×12", lkr.copy(engine = MfsrEngine.MFSR).quickText(MfsrEngine.MFSR, 12, 12, true, false))
        assertEquals("MFSR\nOFF", lkr.quickText(MfsrEngine.MFSR, 12, 12, true, false))
        assertTrue(lkr.isOn(MfsrEngine.LKR))
        assertFalse(lkr.isOn(MfsrEngine.MFSR))
        assertFalse(lkr.copy(enabled = false).isOn(MfsrEngine.LKR))
        assertEquals("LK-R\nOFF", MfsrSettings().quickText(MfsrEngine.LKR, 12, 12, true, false))
    }

    @Test fun s3SurvivesReload() {
        for (s3 in listOf(false, true)) {
            val original = MfsrSettings(s3 = s3)
            assertEquals(original, MfsrSettings.fromPreferences(original.toPreferences()))
        }
        // KernelNet was removed from MFSR (2026-11-20): a saved kernel choice is ignored.
        assertEquals(MfsrSettings(), MfsrSettings.fromPreferences(mapOf("mfsr_kernel" to "KERNELNET")))
        // Corrupt values heal to the defaults, like the frame count.
        assertEquals(
            true,
            MfsrSettings.fromPreferences(mapOf("mfsr_s3" to "junk")).s3
        )
    }

    @Test fun defaultsOff() {
        val fresh = MfsrSettings.fromPreferences(emptyMap<String, Any>())
        assertEquals(MfsrSettings(), fresh)
        assertEquals(false, fresh.enabled)
        assertEquals(false, fresh.keepSourceBurst)
        assertEquals(true, fresh.s3)
    }

    @org.junit.Test fun learnedNoiseDefaultsOnAndRoundTrips() {
        org.junit.Assert.assertEquals(true, MfsrSettings.fromPreferences(emptyMap<String, Any>()).learnedNoise)
        val off = MfsrSettings(learnedNoise = false)
        org.junit.Assert.assertEquals(off, MfsrSettings.fromPreferences(off.toPreferences()))
    }
    @Test fun freshPhotoBurstDoesNotWaitForZslRing() {
        val on = MfsrSettings(enabled = true)
        assertEquals("MFSR\n×8", on.quickText(MfsrEngine.MFSR, 8, 0, true, false, zsl = false))
    }

}
