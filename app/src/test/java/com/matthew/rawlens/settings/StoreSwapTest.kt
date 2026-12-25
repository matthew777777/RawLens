// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StoreSwapTest {
    private val stores = linkedMapOf("a" to mapOf<String, Any>("x" to 1), "b" to mapOf("y" to 2), "c" to mapOf("z" to 3))

    @Test fun replacesEverything() {
        val new = mapOf("a" to mapOf<String, Any>("x" to 9, "n" to true), "b" to emptyMap())
        assertEquals(2, StoreSwap.replace(new, { stores.getValue(it) }) { name, values -> stores[name] = values; values.size })
        assertEquals(linkedMapOf("a" to new["a"], "b" to emptyMap<String, Any>(), "c" to mapOf("z" to 3)), stores)
    }

    @Test fun aFailureBringsTheOldValuesBack() {
        val before = LinkedHashMap(stores)
        var writes = 0
        val new = linkedMapOf("a" to mapOf<String, Any>("x" to 9), "b" to mapOf<String, Any>("y" to 8), "c" to mapOf<String, Any>("z" to 7))
        val failure = runCatching {
            StoreSwap.replace(new, { stores.getValue(it) }) { name, values ->
                stores[name] = values
                if (++writes == 2) throw java.io.IOException("full")
                values.size
            }
        }.exceptionOrNull()
        assertEquals("full", failure?.message)
        assertEquals(before, stores)
    }
}
