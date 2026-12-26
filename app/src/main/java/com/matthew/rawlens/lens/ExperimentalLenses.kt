// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context

/**
 * Lenses of a built-in profile that need more than an ordinary camera stream (full-size photos, sensor modes) and have not
 * worked on this very phone yet. They are marked in the lens row; when one fails, RawLens says so and opens the normal lens.
 * The first good photo, or a running viewfinder for a lens without its own photo way, ends the mark for good.
 */
internal class ExperimentalLenses(context: Context) {
    private val prefs = context.getSharedPreferences("experimental_lenses", Context.MODE_PRIVATE)

    fun isOpen(cameraId: String?, key: String?): Boolean {
        val lens = DeviceLensProfiles.ownLens(cameraId, key) ?: return false
        return special(lens) && !prefs.getBoolean(name(cameraId!!, key!!), false)
    }

    /** True when the mark was still there. */
    fun works(cameraId: String?, key: String?): Boolean {
        if (!isOpen(cameraId, key)) return false
        prefs.edit().putBoolean(name(cameraId!!, key!!), true).apply()
        return true
    }

    companion object {
        /** RAW frames of the viewfinder that prove a lens without its own photo way. */
        const val PROOF_FRAMES = 30
        /** A lens that shows no RAW frame for this long has failed. */
        const val NO_PICTURE_MS = 15_000L

        private fun name(cameraId: String, key: String) = "works:$cameraId:$key"

        /** Pure: asks the phone for something it does not offer to every app. */
        fun special(lens: DeviceLensProfiles.Lens): Boolean = lens.photo != null || lens.sessionKeys.isNotEmpty() ||
            lens.requestKeys.isNotEmpty() || lens.entries.isNotEmpty() || lens.operatingMode != 0 ||
            // A preview that simply keeps running is ordinary.
            lens.companion?.running == false || lens.unlistedSize

        /** Pure: does this ending of a full-size photo speak against the lens? A press that came too early does not. */
        fun failed(message: String?): Boolean = message != null && (message == "CAPTURE ERROR" || message == "CAPTURE TIMEOUT" ||
            message.startsWith("CAPTURE FAILED") || message.endsWith(" REFUSED"))

        /**
         * Pure: the settings key of the lens to go back to. [routes]: key and still-experimental mark of each camera's own lens, the
         * failed lens's camera first, then in order of preference. Null: there is no better lens.
         */
        fun normal(failed: String, routes: List<Pair<String, Boolean>>): String? =
            routes.firstOrNull { (key, open) -> key != failed && !open }?.first
    }
}
