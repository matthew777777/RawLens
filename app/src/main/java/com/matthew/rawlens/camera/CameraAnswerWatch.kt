// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Notices a camera that never answers: asked to open, to close or to start a session, and no callback came, so
 * nothing else in the app would ever try again and the viewfinder stays black. The idea and the two waits are from
 * RawLUX R2.0 (LuxPreviewRecovery). Camera thread only.
 */
internal class CameraAnswerWatch {
    enum class Action { WAIT, REOPEN, GIVE_UP }

    private var step: Any? = null
    private var since = 0L
    private var attempts = 0

    /** [waitingFor]: what the camera still owes, null for nothing. A new step starts a new wait, but no new budget. */
    fun poll(now: Long, waitingFor: Any?): Action {
        if (waitingFor != step) {
            step = waitingFor
            since = now
        }
        if (waitingFor == null || attempts > WAITS_MS.size || now - since < WAITS_MS[minOf(attempts, WAITS_MS.size - 1)])
            return Action.WAIT
        attempts++
        since = now
        return if (attempts <= WAITS_MS.size) Action.REOPEN else Action.GIVE_UP
    }

    /** The user started the camera, or pictures arrive again. */
    fun reset() {
        step = null
        attempts = 0
    }

    companion object {
        const val LOOK_MS = 1000L
        /** Working cameras answer within about 2 s. */
        private val WAITS_MS = longArrayOf(7_000L, 14_000L)
    }
}
