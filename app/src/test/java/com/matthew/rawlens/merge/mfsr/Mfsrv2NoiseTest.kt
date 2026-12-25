// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Mfsrv2NoiseTest {
    private fun fit(scale: Double = 1.0, ratio: Double = -0.03) =
        "fit ${1.2e-5 * scale} ${1.3e-5 * scale} ${1.2e-5 * scale} 4e-7 5e-7 4e-7 $ratio"
    private fun after(iso: Double, vararg reports: String) =
        reports.fold(Mfsrv2Noise.Store()) { s, r -> Mfsrv2Noise.after(s, iso, r) }
    private fun numbers(known: String?) = requireNotNull(known).split(',').map { it.toDouble() }

    @Test fun threeFitsAreNeeded() {
        assertNull(Mfsrv2Noise.known(after(50.0, fit(), fit()), 50.0))
        assertNotNull(Mfsrv2Noise.known(after(50.0, fit(), fit(), fit()), 50.0))
    }

    @Test fun meanOfTheFits() {
        val v = numbers(Mfsrv2Noise.known(after(50.0, fit(0.9), fit(1.0), fit(1.1)), 50.0))
        assertEquals(8, v.size)
        assertEquals(1.3e-5, v[1], 1e-9)
        assertEquals(5e-7, v[4], 1e-11)
        assertEquals(-0.03, v[6], 1e-6)
        assertEquals(0.065, v[7], 1e-6)
    }

    @Test fun followsTheIsoInsideTheWindowOnly() {
        val store = after(100.0, fit(), fit(), fit())
        val v = numbers(Mfsrv2Noise.known(store, 105.0))
        assertEquals(1.3e-5 * 1.05, v[1], 1e-9)
        assertEquals(5e-7 * 1.05 * 1.05, v[4], 1e-11)
        assertNull(Mfsrv2Noise.known(store, 125.0))
        assertNull(Mfsrv2Noise.known(store, 80.0))
    }

    @Test fun poorReportsAreNotKept() {
        val store = after(50.0, "weak 1e-5 1e-5 1e-5 4e-7 5e-7 4e-7 0", "", "fit 1e-5 1e-5", "fit 1e-5 1e-5 0 4e-7 5e-7 4e-7 0", "fit 1e-5 1e-5 nan 4e-7 5e-7 4e-7 0")
        assertTrue(store.fits.isEmpty())
    }

    @Test fun everyTenthPhotoMeasuresAgain() {
        var store = after(50.0, fit(), fit(), fit())
        repeat(10) {
            assertNotNull(Mfsrv2Noise.known(store, 50.0))
            store = Mfsrv2Noise.after(store, 50.0, "known 1e-5 1e-5 1e-5 4e-7 5e-7 4e-7 0")
        }
        assertNull(Mfsrv2Noise.known(store, 50.0))
        store = Mfsrv2Noise.after(store, 50.0, fit())
        assertEquals(4, store.fits.size)
        assertNotNull(Mfsrv2Noise.known(store, 50.0))
    }

    @Test fun oldFitsOfTheSameIsoGo() {
        val other = after(400.0, fit(), fit(), fit())
        val store = (1..20).fold(other) { s, i -> Mfsrv2Noise.after(s, 50.0, fit(1.0 + i)) }
        assertEquals(3, store.fits.count { it.iso == 400.0 })
        assertEquals(12, store.fits.count { it.iso == 50.0 })
        assertEquals(1.2e-5 * 21, store.fits.last().a[0], 1e-12)
        assertNotNull(Mfsrv2Noise.known(store, 400.0))
    }

    @Test fun fileKeepsEverything() {
        val store = Mfsrv2Noise.after(after(50.0, fit(), fit(), fit()), 50.0, "known 1e-5 1e-5 1e-5 4e-7 5e-7 4e-7 0")
        assertEquals(store, Mfsrv2Noise.read(Mfsrv2Noise.write(store)))
        assertEquals(Mfsrv2Noise.Store(), Mfsrv2Noise.read("something else"))
        assertEquals(Mfsrv2Noise.Store(), Mfsrv2Noise.read(""))
    }
}
