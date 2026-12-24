// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** RawLens's own log file and crash handler from the first moment, then whatever the last run left behind. */
class ProbeApp : android.app.Application() {
    override fun onCreate() {
        super.onCreate()
        runCatching { LogcatFileWriter.start(this) }
        ProbeSession.recoverAtLaunch(this)
    }
}
