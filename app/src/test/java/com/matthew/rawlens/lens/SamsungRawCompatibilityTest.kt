// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SamsungRawCompatibilityTest {
    private val sensor = 4080 to 3060

    /** Galaxy A13, main camera. */
    @Test fun aSlowSensorSizeReplacesAMuchSmallerQuickOne() {
        val slow = setOf(4080 to 3060, 4080 to 2296, 8160 to 6120)
        assertTrue(SamsungRawCompatibility.sensorInstead(2400 to 1080, sensor, slow))
        assertTrue(SamsungRawCompatibility.sensorInstead(null, sensor, slow))
    }

    @Test fun whatWorkedBeforeStays() {
        // Galaxy M35: the quick list has the whole sensor. Its front and the A13's front are a little smaller than the sensor.
        assertFalse(SamsungRawCompatibility.sensorInstead(sensor, sensor, setOf(8160 to 6120)))
        assertFalse(SamsungRawCompatibility.sensorInstead(3264 to 2448, 3280 to 2464, setOf(3280 to 2464)))
        // Never a size the phone does not name, never one above the limit.
        assertFalse(SamsungRawCompatibility.sensorInstead(2400 to 1080, sensor, setOf(8160 to 6120)))
        assertFalse(SamsungRawCompatibility.sensorInstead(2400 to 1080, 8160 to 6120, setOf(8160 to 6120)))
    }
}
