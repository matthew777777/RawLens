// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.app.Application

/**
 * Process entry point. Installs the global crash handler before any
 * activity, service, or background executor runs, so fatal traces from
 * lens discovery, the viewfinder, or the launcher itself always land in
 * the session log. Continuous logcat streaming stays opt-out via the
 * existing `logcat_file_enabled` preference and is started by MainActivity.
 */
class RawLensApp : Application() {
    override fun onCreate() {
        super.onCreate()
        Localization.install(this)
        CameraColorRepair.cameraManager =
            getSystemService(android.hardware.camera2.CameraManager::class.java)
        try {
            LogcatFileWriter.installCrashHandler(this)
        } catch (_: Throwable) {
            // Never crash startup because crash logging is unavailable.
        }
        try {
            EncodedVideoSettingsMigration.migrate(this)
        } catch (failure: Exception) {
            Log.w("RawLensApp", "Could not migrate video settings", failure)
        }
        try {
            EncodedVideoBreadcrumb.reportPrevious(this)
        } catch (_: Throwable) {
            // Never crash startup because breadcrumb reporting is unavailable.
        }
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        Localization.reload(this)
    }

    /**
     * Probe only: logs the memory pressure level so session logs show what
     * the system asked for. Release policy stays in the activity/controller.
     */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        runCatching { DeviceImpactProbe.noteTrimMemory(level) }
    }
}
