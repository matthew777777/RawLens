// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Build

/**
 * 50 MP RAW of the Galaxy M35: camera 0 gave real frames (10 of 10) beside a full-size JPEG, and the same request on camera 23 restarted the
 * whole phone (2026-12-26). Only the person at the phone starts this test, on camera 0 alone, and a phone it restarted is never asked again.
 */
internal object FullRaw {
    const val CAMERA = "0"
    const val PHOTOS = 5
    const val STEP = "50 MP RAW photos of camera $CAMERA"

    fun offered(model: String = Build.MODEL.orEmpty()): Boolean = model.startsWith("SM-M356")

    /** Pure: what [came] photos out of [PHOTOS] mean. */
    fun verdict(came: Int): String = when {
        came >= PHOTOS -> "WORKS: $came of $PHOTOS photos came"
        came > 0 -> "not reliable: only $came photos came, then it failed"
        else -> "does not work in this app: no 50 MP RAW came"
    }
}
