// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BesideMergeTest {
    @Test fun `runs beside the caller and join waits for the end`() {
        val go = CountDownLatch(1)
        val done = AtomicBoolean(false)
        val beside = BesideMerge("test") { go.await(); Thread.sleep(50); done.set(true) }
        assertFalse(done.get())             // the caller was not held back
        go.countDown()
        beside.join()
        assertTrue(done.get())
        assertNull(beside.failure)
    }

    @Test fun `an interrupted join still waits and keeps the flag`() {
        val done = AtomicBoolean(false)
        val beside = BesideMerge("test") { Thread.sleep(100); done.set(true) }
        Thread.currentThread().interrupt()
        beside.join()
        assertTrue(done.get())
        assertTrue(Thread.interrupted())
    }

    @Test fun `a failure does not reach the photo`() {
        val beside = BesideMerge("test") { error("disk full") }
        beside.join()
        assertTrue(beside.failure is IllegalStateException)
    }
}
