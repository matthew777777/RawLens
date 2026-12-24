// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class LapisExposureTest {
    @Test fun commandsStayInsideTheRealSensorRange() {
        assertEquals("E 10000 1024", LapisRootSession.exposureCommand(50, 10_000_000L, 400))
        assertEquals("E 5000 4096", LapisRootSession.exposureCommand(200, 5_000_000L, 400))
        assertEquals("E 400000 8192", LapisRootSession.exposureCommand(12800, 2_000_000_000L, 400))
        assertEquals("E 10000 16384", LapisRootSession.exposureCommand(12800, 10_000_000L, LapisRootProfile.Mode.CROP_2X_DSG.sensorIsoMax))
        assertTrue(LapisRootProfile.Mode.entries.all { it.raw14 == (it.sensorIsoMax > 0) })
        assertEquals("E 100 1024", LapisRootSession.exposureCommand(1, 1L, 400))
    }

    @Test fun onlyChangesReachTheWorkerAndOnlyInDcg() {
        val sent = mutableListOf<String>()
        val dcg = LapisRootSession.Spec(LapisRootProfile.Mode.DCG14).apply { exposureSink = { sent += it } }
        dcg.requestExposure(null, null)
        dcg.requestExposure(200, 5_000_000L)
        dcg.requestExposure(200, 5_000_000L)
        dcg.requestExposure(null, null)
        assertEquals(listOf("E 5000 4096", "A"), sent)
        LapisRootSession.Spec(LapisRootProfile.Mode.CROP_2X).apply { exposureSink = { sent += it } }.requestExposure(200, 5_000_000L)
        assertEquals(2, sent.size)
    }

    @Test fun gateFiresOnceOnTheRightExposureOrOnTimeout() {
        val gate = LapisExposureGate()
        val fired = mutableListOf<Boolean>()
        val first = gate.arm(400, 100_000_000L) { fired += it }
        gate.onResult(400, 30_000_000L)
        gate.onResult(50, 100_000_000L)
        assertTrue(fired.isEmpty())
        gate.onResult(400, 99_990_000L)
        gate.onResult(400, 99_990_000L)
        gate.expire(first)
        assertEquals(listOf(true), fired)
        val second = gate.arm(100, 1_000_000L) { fired += it }
        gate.expire(first)
        gate.expire(second)
        assertEquals(listOf(true, false), fired)
    }
}
