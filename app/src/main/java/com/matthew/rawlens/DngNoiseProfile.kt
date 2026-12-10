// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Camera2 raster-order S/O pairs to DNG RGB planes, following Android DngCreator's per-plane
 * loudest-pair selection. Both sides use the same model, variance = S*x + O with x the signal
 * scaled to 0..1 (CaptureResult.SENSOR_NOISE_PROFILE, DNG NoiseProfile), so the numbers are copied
 * unscaled. Until 2026-12-10 they were read as raw codes and divided by white - black again: every
 * DNG said ~1000x too little noise (OnePlus 13 ISO 1597: S 9.6e-7 instead of 9.2e-4).
 * Returns null (the tag is omitted, never fabricated) for null, missized, non-finite or
 * non-positive-slope profiles.
 */
internal object DngNoiseProfile {
    fun toRgb(values: DoubleArray?, sensorPattern: BayerPattern): DoubleArray? {
        if (values == null || values.size !in setOf(6, 8)) return null
        if (values.any { !it.isFinite() } || values.indices.any {
                if (it % 2 == 0) values[it] <= 0.0 else values[it] < 0.0
            }) return null
        // Six-value overrides already describe DNG R/G/B planes.
        if (values.size == 6) return values.copyOf()
        val rgb = DoubleArray(6)
        for (cell in 0..3) {
            val plane = sensorPattern.colorAt(cell and 1, cell shr 1).ordinal
            // Keep the complete pair with the larger slope, including its intercept.
            if (values[cell * 2] > rgb[plane * 2]) {
                rgb[plane * 2] = values[cell * 2]
                rgb[plane * 2 + 1] = values[cell * 2 + 1]
            }
        }
        return rgb
    }
}
