// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Persisted values of the still burst selector (Settings → Burst →
 * "Save burst as"), modelled on PhotonCamera's `BurstSaveMode` (dev
 * branch): the shutter's merged photo and its CRAW burst archive are
 * independent outcomes.
 *
 * - [OFF]: merged photo only (no archive).
 * - [CRAW]: photo plus the exact merge inputs kept as `IMG_<ts>_BURST.craw`
 *   for a later offline merge (PhotonCamera's "CRAW").
 * - [CRAW_ONLY]: burst archive only; merging and post-processing are
 *   skipped (PhotonCamera's "CRAW (only)"). This is also what RawLens's
 *   old boolean switch meant, so a stored legacy `true` migrates here.
 *
 * PhotonCamera additionally offers a ZIP-of-DNGs archive; RawLens has no
 * ZIP reader in the Merges screen, so only the CRAW forms exist here.
 */
internal enum class BurstSaveMode(val value: String, val label: String) {
    OFF("off", "Off"),
    CRAW("craw", "CRAW + photo"),
    CRAW_ONLY("craw_only", "CRAW only");

    /** True when the shutter keeps a `_BURST.craw` archive (either form). */
    val archives: Boolean get() = this != OFF

    companion object {
        /**
         * Parses a stored preference value. RawLens's legacy boolean switch
         * ([KEY_BURST_CRAW_ENABLED], removed after migration) meant
         * burst-only, so `"1"`/`"true"` map to [CRAW_ONLY] here (PhotonCamera
         * maps them to its ZIP form, which RawLens does not offer).
         */
        fun parse(stored: Any?): BurstSaveMode = when (stored?.toString()) {
            CRAW_ONLY.value -> CRAW_ONLY
            CRAW.value -> CRAW
            "1", "true" -> CRAW_ONLY
            else -> OFF
        }

        /** Legacy boolean switch: on meant [CRAW_ONLY], off meant [OFF]. */
        fun fromLegacyBoolean(enabled: Boolean): BurstSaveMode =
            if (enabled) CRAW_ONLY else OFF
    }
}
