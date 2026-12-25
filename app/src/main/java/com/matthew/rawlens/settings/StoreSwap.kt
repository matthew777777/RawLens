// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Replaces several preference stores as one step: when one write fails, those already touched get their old values back. */
internal object StoreSwap {
    /** Returns the sum of what [write] returned. [read] is called for every store before the first write. */
    fun replace(
        stores: Map<String, Map<String, Any>>,
        read: (String) -> Map<String, Any>,
        write: (String, Map<String, Any>) -> Int,
    ): Int {
        val before = stores.keys.associateWith(read)
        val touched = ArrayList<String>()
        try {
            return stores.entries.sumOf { (name, entries) ->
                touched += name
                write(name, entries)
            }
        } catch (failure: Exception) {
            for (name in touched) {
                try { write(name, before.getValue(name)) } catch (again: Exception) { failure.addSuppressed(again) }
            }
            throw failure
        }
    }
}
