// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * [work] on a thread of its own beside a merge, started at once. It reads the merge's inputs, so the owner calls
 * [join] before it frees them. A failure is logged and never reaches the photo.
 */
internal class BesideMerge(name: String, work: () -> Unit) {
    @Volatile var failure: Throwable? = null
        private set

    private val thread = Thread({
        try { work() } catch (e: Throwable) {
            failure = e
            Log.w("RawLensCamera", "$name failed; photo unaffected", e)
        }
    }, name).apply { start() }

    /** Waits for the end of the work even when interrupted (the flag is kept): the frames must not go away under it. */
    fun join() {
        var interrupted = false
        while (true) try { thread.join(); break } catch (_: InterruptedException) { interrupted = true }
        if (interrupted) Thread.currentThread().interrupt()
    }
}
