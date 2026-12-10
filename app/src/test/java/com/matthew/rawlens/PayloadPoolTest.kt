// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.*
import org.junit.Test

class PayloadPoolTest {
    private val live = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<ByteBuffer, Boolean>())
    private var created = 0
    private fun pool(floor: Int, ceiling: Int) = PayloadPool(floor, ceiling,
        { synchronized(live) { created++; ByteBuffer.allocate(16).also { live.add(it) } } },
        { synchronized(live) { assertTrue("freed twice", live.remove(it)) } })
    private fun PayloadPool.take(head: Boolean = false, waitMs: Long = 0) = acquire(waitMs) { head }

    @Test fun `healthy take reuses one slot`() {
        val p = pool(5, 24)
        assertEquals(0, created)
        repeat(100) { val b = p.take()!!; p.wrote(b, 8); p.release(b) }
        assertEquals(1, created)
    }

    @Test fun `a stall grows past the floor only within the budget`() {
        val p = pool(2, 24)
        p.setBudget(50)
        val held = ArrayList<ByteBuffer>()
        while (true) held += (p.take() ?: break).also { p.wrote(it, 10) }
        assertEquals(5, held.size)
        assertEquals(50L, p.memoryBytes)
        assertEquals(5, p.peak)
    }

    @Test fun `no budget still leaves the floor`() {
        val p = pool(5, 24)
        p.setBudget(0)
        val held = List(5) { p.take()!!.also { b -> p.wrote(b, 10) } }
        assertNull(p.take())
        assertEquals(5, held.size)
    }

    @Test fun `the frame everyone waits for gets a slot over the ceiling, once`() {
        val p = pool(2, 3)
        repeat(3) { p.wrote(p.take()!!, 1) }
        assertNull(p.take())
        assertNotNull(p.take(head = true))
        assertNull(p.take(head = true))
        assertEquals(4, p.slots)
    }

    @Test fun `a frame that becomes the head while waiting is served`() {
        val p = pool(1, 1)
        p.take()
        var asked = 0
        assertNotNull(p.acquire(5_000) { ++asked > 3 })
    }

    @Test fun `idle slots are freed after a quiet interval, never below the floor`() {
        val p = pool(2, 24)
        val held = List(10) { p.take()!!.also { b -> p.wrote(b, 1) } }
        p.trim()
        held.forEach(p::release)
        p.trim() // all ten were in use during this interval
        assertEquals(10, p.slots)
        val b = p.take()!!; p.release(b)
        p.trim()
        assertEquals(2, p.slots)
        assertEquals(2, live.size)
    }

    @Test fun `a smaller budget frees idle slots at once`() {
        val p = pool(2, 24)
        val held = List(10) { p.take()!!.also { b -> p.wrote(b, 10) } }
        held.drop(4).forEach(p::release)
        p.setBudget(0)
        assertEquals(4, p.slots)
        held.take(4).forEach(p::release)
        p.setBudget(0)
        assertEquals(2, p.slots)
    }

    @Test fun `closing frees idle slots now and used ones when they return`() {
        val p = pool(5, 24)
        val a = p.take()!!; val b = p.take()!!
        p.release(a)
        p.close(abandon = false)
        assertEquals(setOf(b), live.toSet())
        assertNull(p.take(waitMs = 1_000))
        p.release(b)
        assertTrue(live.isEmpty())
        p.release(b) // a second return is ignored
    }

    @Test fun `a buffer returned twice is lent out once`() {
        val p = pool(5, 24)
        val b = p.take()!!
        p.release(b); p.release(b)
        assertNotSame(p.take(), p.take())
    }

    @Test fun `abandon frees everything`() {
        val p = pool(5, 24)
        repeat(4) { p.take() }
        p.close(abandon = true)
        assertTrue(live.isEmpty())
    }

    @Test fun `a failed mapping is an empty pool, not a crash`() {
        assertNull(PayloadPool(5, 24, { null }, {}).acquire(0) { true })
    }

    @Test fun `concurrent borrowers stay under the ceiling`() {
        val p = pool(2, 3)
        val executor = Executors.newFixedThreadPool(8)
        try {
            List(8) { executor.submit { repeat(200) {
                val b = p.take(waitMs = 10_000) ?: error("stalled")
                Thread.yield(); p.wrote(b, 1); p.release(b)
            } } }.forEach { it.get(20, TimeUnit.SECONDS) }
        } finally { executor.shutdownNow() }
        assertTrue(created <= 3)
    }

    @Test fun `budget follows free memory`() {
        val mb = 1L shl 20
        assertEquals(0L, PayloadPool.budgetFor(8000 * mb, 200 * mb, low = true))
        assertEquals(0L, PayloadPool.budgetFor(300 * mb, 200 * mb, low = false))
        assertEquals(200 * mb, PayloadPool.budgetFor(1000 * mb, 200 * mb, low = false))
        assertEquals(256 * mb, PayloadPool.budgetFor(4500 * mb, 200 * mb, low = false))
        assertEquals(6, PayloadPool.ceilingFor(3, is64Bit = false))
    }
}
