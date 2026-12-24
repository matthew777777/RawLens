// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Holds one still back until a preview result shows its exposure. Camera thread only. */
internal class LapisExposureGate {
    private class Wait(val ticket: Int, val iso: Int, val nanos: Long, val action: (Boolean) -> Unit)
    private var wait: Wait? = null
    private var tickets = 0

    /** [action] gets true once reached, false from [expire]; a newer still replaces an older one. */
    fun arm(iso: Int, nanos: Long, action: (Boolean) -> Unit): Int {
        wait = Wait(++tickets, iso, nanos, action)
        return tickets
    }

    fun onResult(iso: Int, nanos: Long) {
        val w = wait ?: return
        if (!LapisRootSession.matches(w.iso, w.nanos, iso, nanos)) return
        wait = null
        w.action(true)
    }

    fun expire(ticket: Int) {
        val w = wait?.takeIf { it.ticket == ticket } ?: return
        wait = null
        w.action(false)
    }
}
