// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ProgramAeSolverTest {
    private val limits = ExposureBalanceLimits(
        isoMin = 100,
        isoMax = 6400,
        shutterMinNanos = 1_000_000L,
        shutterMaxNanos = 66_000_000L,
        shutterStartNanos = 33_000_000L
    )

    @Test
    fun balanceSliderMapsToMultiplier() {
        assertEquals(0.25f, ProgramAeProfile.balanceToMultiplier(0f), 0.01f)
        assertEquals(1.0f, ProgramAeProfile.balanceToMultiplier(0.5f), 0.01f)
        assertEquals(4.0f, ProgramAeProfile.balanceToMultiplier(1f), 0.01f)
    }

    @Test
    fun multiplierRoundTripsThroughSlider() {
        assertEquals(0.5f, ProgramAeProfile.multiplierToBalance(1f), 0.02f)
        assertEquals(0f, ProgramAeProfile.multiplierToBalance(0.25f), 0.02f)
        assertEquals(1f, ProgramAeProfile.multiplierToBalance(4f), 0.02f)
    }

    @Test
    fun shutterPriorityIsFasterThanIsoPriority() {
        val isoPriority = AutoExposureBalance.applyProgram(400, 20_000_000L, 0f, limits)
        val shutterPriority = AutoExposureBalance.applyProgram(400, 20_000_000L, 1f, limits)
        assertTrue(
            "shutter priority must be faster: iso-prio=${isoPriority.shutterNanos} " +
                "shutter-prio=${shutterPriority.shutterNanos}",
            shutterPriority.shutterNanos < isoPriority.shutterNanos
        )
        assertTrue(shutterPriority.iso >= isoPriority.iso)
    }

    @Test
    fun isoLockFixesGainWhileShutterTracksScene() {
        val dark = AutoExposureBalance.applyProgram(
            100, 40_000_000L, 0.5f, limits, ProgramLockMode.ISO_LOCK, lockedIso = 400
        )
        val bright = AutoExposureBalance.applyProgram(
            100, 10_000_000L, 0.5f, limits, ProgramLockMode.ISO_LOCK, lockedIso = 400
        )
        assertEquals(400, dark.iso)
        assertEquals(400, bright.iso)
        assertTrue(dark.shutterNanos > bright.shutterNanos)
    }

    @Test
    fun shutterLockFixesShutterWhileGainTracksScene() {
        val dark = AutoExposureBalance.applyProgram(
            100, 40_000_000L, 0.5f, limits,
            ProgramLockMode.SHUTTER_LOCK, lockedShutterNanos = 10_000_000L
        )
        val bright = AutoExposureBalance.applyProgram(
            100, 10_000_000L, 0.5f, limits,
            ProgramLockMode.SHUTTER_LOCK, lockedShutterNanos = 10_000_000L
        )
        assertEquals(10_000_000L, dark.shutterNanos)
        assertEquals(10_000_000L, bright.shutterNanos)
        assertTrue(dark.iso > bright.iso)
    }

    @Test
    fun shutterPriorityOverridesProgramShutterBoundsButKeepsIsoLimits() {
        val program = ProgramAeProfile(
            isoMin = 200, isoMax = 1600, shutterMaxNanos = 16_000_000L,
            lockMode = ProgramLockMode.ISO_LOCK, lockedIso = 400
        )
        val shutter = 250_000_000L
        val priority = program.forShutterPriority(shutter)
        val bounds = requireNotNull(
            ProgramAeSolver.resolveLimits(priority, 100, 6400, 1_000_000L, 1_000_000_000L) {
                error("The handheld limit does not apply to shutter priority")
            }
        )
        for ((meteredIso, expectedIso) in listOf(100 to 200, 800 to 800, 6400 to 1600)) {
            val result = AutoExposureBalance.applyProgram(
                meteredIso, shutter, priority.balance, bounds, priority.lockMode,
                priority.lockedIso, priority.lockedShutterNanos
            )
            assertEquals(shutter, result.shutterNanos)
            assertEquals(expectedIso, result.iso)
        }
        assertEquals(ProgramLockMode.ISO_LOCK, program.lockMode)
        assertEquals(16_000_000L, program.shutterMaxNanos)
    }

    @Test
    fun energyEntryPointPreservesExposure() {
        val energy = 100.0 * 20_000_000L
        val result = AutoExposureBalance.applyProgramEnergy(energy, 0.5f, limits)
        assertEquals(energy, result.iso.toDouble() * result.shutterNanos, energy * 0.05)
    }

    @Test
    fun isoMinBoundIsRespected() {
        val tight = limits.copy(isoMin = 800)
        val result = AutoExposureBalance.applyProgram(100, 5_000_000L, 0f, tight)
        assertTrue(result.iso >= 800)
    }

    @Test
    fun unreachableIsoLockReportsShutterLimited() {
        // Locked ISO 100 with huge energy demand: shutter clamps at the cap.
        val result = AutoExposureBalance.applyProgram(
            6400, 66_000_000L, 0.5f, limits, ProgramLockMode.ISO_LOCK, lockedIso = 100
        )
        assertEquals(100, result.iso)
        assertEquals(66_000_000L, result.shutterNanos)
        assertTrue(result.shutterLimited)
    }

    @Test
    fun unreachableShutterLockReportsIsoLimited() {
        // Locked fast shutter with huge energy demand: gain clamps at the cap.
        val result = AutoExposureBalance.applyProgram(
            6400, 66_000_000L, 0.5f, limits,
            ProgramLockMode.SHUTTER_LOCK, lockedShutterNanos = 1_000_000L
        )
        assertEquals(1_000_000L, result.shutterNanos)
        assertEquals(6400, result.iso)
        assertTrue(result.isoLimited)
    }

    @Test
    fun shutterLockHoldsAcrossSceneBrightness() {
        // Locked 1/15 s must not drift when the scene brightens or darkens, even
        // though the fully-automatic low-light cap would move underneath it.
        val bright = AutoExposureBalance.applyProgram(
            100, 5_000_000L, 0.5f, limits,
            ProgramLockMode.SHUTTER_LOCK, lockedShutterNanos = 66_000_000L
        )
        val dark = AutoExposureBalance.applyProgram(
            6400, 66_000_000L, 0.5f, limits,
            ProgramLockMode.SHUTTER_LOCK, lockedShutterNanos = 66_000_000L
        )
        assertEquals(66_000_000L, bright.shutterNanos)
        assertEquals(66_000_000L, dark.shutterNanos)
        assertTrue(dark.iso > bright.iso)
    }

    @Test
    fun isoLockHoldsAcrossSceneBrightness() {
        val bright = AutoExposureBalance.applyProgram(
            100, 5_000_000L, 0.5f, limits, ProgramLockMode.ISO_LOCK, lockedIso = 100
        )
        // 50 ms at ISO 100 sits below the static ceiling but above the moving
        // low-light cap: the locked path must still honor the full 50 ms.
        val dark = AutoExposureBalance.applyProgram(
            100, 50_000_000L, 0.5f, limits, ProgramLockMode.ISO_LOCK, lockedIso = 100
        )
        assertEquals(100, bright.iso)
        assertEquals(100, dark.iso)
        assertEquals(50_000_000L, dark.shutterNanos)
        assertTrue(dark.shutterNanos > bright.shutterNanos)
    }

    @Test
    fun isoPriorityNeverUsesMoreGainThanNeutral() {
        // Across the whole energy range, balance 0.0 must hold the shutter at least
        // as long and the ISO at most as high as neutral 0.5 (clamp-backs may equalize).
        var energy = 100.0 * 500_000L
        while (energy <= 6400.0 * 66_000_000L) {
            val prio = AutoExposureBalance.applyProgramEnergy(energy, 0f, limits)
            val neutral = AutoExposureBalance.applyProgramEnergy(energy, 0.5f, limits)
            assertTrue(
                "energy=$energy prio iso=${prio.iso} neutral iso=${neutral.iso}",
                prio.iso <= neutral.iso
            )
            assertTrue(
                "energy=$energy prio shutter=${prio.shutterNanos} neutral=${neutral.shutterNanos}",
                prio.shutterNanos >= neutral.shutterNanos
            )
            energy *= 1.5
        }
    }

    @Test
    fun profileJsonRoundTrips() {
        val profile = ProgramAeProfile(
            balance = 0.7f, isoMin = 100, isoMax = 1600,
            shutterMinNanos = 2_000_000L, shutterMaxNanos = 33_000_000L,
            useAutoSafeShutter = false, lockMode = ProgramLockMode.SHUTTER_LOCK,
            lockedIso = 0, lockedShutterNanos = 10_000_000L, evBias = 0.7f,
            metering = ProgramMetering.AVERAGE
        )
        assertEquals(profile, ProgramAeProfile.fromJson(profile.toJson()))
    }

    @Test
    fun newLensStartsWithoutLimits() {
        val fresh = ProgramAeProfile.NEW_LENS
        assertEquals(0, fresh.isoMax)
        assertEquals(0L, fresh.shutterMaxNanos)
        assertEquals(ProgramAeProfile.fromLegacy(1f, 0, 0L, true), fresh)
    }

    @Test
    fun legacyMigrationSeedsPerLensProfile() {
        val migrated = ProgramAeProfile.fromLegacy(1f, 1600, 33_000_000L, true)
        assertEquals(0.5f, migrated.balance, 0.02f)
        assertEquals(1600, migrated.isoMax)
        assertEquals(33_000_000L, migrated.shutterMaxNanos)
    }





}
