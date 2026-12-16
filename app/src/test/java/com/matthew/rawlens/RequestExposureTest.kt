// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class RequestExposureTest {
    private fun inputs(
        selectedIso: Int? = null, selectedExposure: Long? = null, still: Boolean = false,
        programActive: Boolean = false, dynamic: Boolean = false, zsl: Boolean = false,
        pIso: Int? = null, pShutter: Long? = null, tIso: Int? = null, tShutter: Long? = null,
        ettr: Boolean = false, eIso: Int? = null, eShutter: Long? = null, manualSensor: Boolean = true,
    ) = RequestExposure.Inputs(selectedIso, selectedExposure, still, programActive, dynamic, zsl,
        pIso, pShutter, tIso, tShutter, ettr, eIso, eShutter, 100, 10_000_000L,
        50..6400, 100_000L..1_000_000_000L, manualSensor)

    @Test fun hardwareAeByDefault() = assertNull(RequestExposure.resolve(inputs()))

    @Test fun manualIsoWinsAndIsClamped() {
        assertEquals(SensorExposure(6400, 10_000_000L),
            RequestExposure.resolve(inputs(selectedIso = 99_999)))
        // ISO-only manual: the shutter is the last metered one, never a
        // left-over PROGRAM pair (R-A3-1).
        assertEquals(SensorExposure(6400, 10_000_000L),
            RequestExposure.resolve(inputs(selectedIso = 99_999, pIso = 800, pShutter = 1L)))
    }

    @Test fun programLivePairOnRepeating() {
        assertEquals(SensorExposure(800, 20_000_000L), RequestExposure.resolve(inputs(
            programActive = true, dynamic = true, pIso = 800, pShutter = 20_000_000L)))
    }

    @Test fun zslKeepsHardwareAe() = assertNull(RequestExposure.resolve(inputs(
        programActive = true, dynamic = true, zsl = true, pIso = 800, pShutter = 20_000_000L)))

    @Test fun ettrPairOnStillUnlessGliding() {
        val still = inputs(still = true, ettr = true, eIso = 200, eShutter = 30_000_000L)
        assertEquals(SensorExposure(200, 30_000_000L), RequestExposure.resolve(still))
        val gliding = inputs(still = true, ettr = true, eIso = 200, eShutter = 30_000_000L,
            dynamic = true, pIso = 400, pShutter = 10_000_000L, tIso = 800, tShutter = 10_000_000L)
        assertEquals(SensorExposure(400, 10_000_000L), RequestExposure.resolve(gliding))
    }

    @Test fun noManualSensorMeansHardwareAe() =
        assertNull(RequestExposure.resolve(inputs(selectedIso = 400, manualSensor = false)))
    @Test fun photoMergeAutoFreezesMeteredExposure() {
        assertEquals(SensorExposure(320, 15_000_000L),
            RequestExposure.forPhotoMerge(null, null, 320, 15_000_000L, true))
    }

    @Test fun photoMergePreservesProgramEttrAndManualStillSelection() {
        for (pair in listOf(SensorExposure(800, 8_000_000L),
            SensorExposure(100, 2_000_000_000L), SensorExposure(200, 30_000_000L))) {
            assertEquals(pair, RequestExposure.forPhotoMerge(pair.iso, pair.exposureNanos,
                1600, 1_000_000L, true))
        }
    }

    @Test fun photoMergeDeclinesUnsupportedOrUnmeteredCapture() {
        assertNull(RequestExposure.forPhotoMerge(100, 10_000_000L, 100, 10_000_000L, false))
        assertNull(RequestExposure.forPhotoMerge(null, null, 0, 0L, true))
    }

    @Test fun handheldCapTradesShutterForIso() {
        val capped = RequestExposure.capHandheld(SensorExposure(1000, 50_000_000L), 12_500_000L, 6400)
        assertEquals(SensorExposure(4000, 12_500_000L), capped)
    }

    @Test fun handheldCapKeepsShortShutterAndStopsAtIsoMax() {
        val short = SensorExposure(200, 5_000_000L)
        assertEquals(short, RequestExposure.capHandheld(short, 12_500_000L, 6400))
        assertEquals(SensorExposure(6400, 12_500_000L),
            RequestExposure.capHandheld(SensorExposure(6000, 50_000_000L), 12_500_000L, 6400))
    }
}
