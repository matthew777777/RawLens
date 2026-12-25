// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics

/** Full-frame focal length of a lens, from its own size and focal length. */
internal object VfLensFocal {
    fun of(c: CameraCharacteristics): Float? = equivalent(
        c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull(),
        c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width)

    fun equivalent(focalMm: Float?, widthMm: Float?): Float? {
        if (focalMm == null || widthMm == null || focalMm <= 0f || widthMm <= 0f) return null
        return (36f * focalMm / widthMm).takeIf { it.isFinite() && it in 1f..1600f }
    }
}
