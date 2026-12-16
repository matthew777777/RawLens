// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-FileCopyrightText: PhotonCamera contributors (Converter.java, Parameters.java)
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.params.ColorSpaceTransform
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow

/**
 * PhotonCamera's still colour calibration (`Parameters.fillParameters` +
 * `Converter`), ported 1:1 so a burst CRAW carries the same
 * `sensor_to_intermediate` (sensor -> ProPhoto at the shot's neutral) and
 * `intermediate_to_srgb` matrices PhotonCamera's replay expects. All
 * matrices are 3x3 row-major.
 */
internal object PhotonColor {
    val XYZ_TO_SRGB = floatArrayOf(3.1338561f, -1.6168667f, -0.4906146f, -0.9787684f, 1.9161415f, 0.0334540f,
        0.0719453f, -0.2289914f, 1.4052427f)
    val PROPHOTO_TO_XYZ = floatArrayOf(0.797779f, 0.135213f, 0.031303f, 0.288000f, 0.711900f, 0.000100f,
        0f, 0f, 0.825105f)
    val XYZ_TO_PROPHOTO = floatArrayOf(1.345753f, -0.255603f, -0.051025f, -0.544426f, 1.508096f, 0.020472f,
        0f, 0f, 1.211968f)
    private val D50 = floatArrayOf(0.9642f, 1f, 0.8249f)
    private val IDENTITY = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)

    private val ILLUMINANT_K = mapOf(
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAYLIGHT to 6504,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FLUORESCENT to 4230,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_TUNGSTEN to 2856,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FLASH to 5500,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_FINE_WEATHER to 5500,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_CLOUDY_WEATHER to 6500,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_SHADE to 7500,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAYLIGHT_FLUORESCENT to 6430,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_DAY_WHITE_FLUORESCENT to 5000,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_COOL_WHITE_FLUORESCENT to 4230,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_WHITE_FLUORESCENT to 3450,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_A to 2856,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_B to 4874,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_C to 6774,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D55 to 5503,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D65 to 6504,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D75 to 7504,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D50 to 5003,
        CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_ISO_STUDIO_TUNGSTEN to 3200
    )

    /** `intermediate_to_srgb`: ProPhoto -> sRGB (PhotonCamera's default CCT, no custom profile). */
    fun proPhotoToSrgb(): FloatArray = multiply(XYZ_TO_SRGB, PROPHOTO_TO_XYZ)

    /** `sensor_to_intermediate` at [neutral], or null when the camera has no usable matrices. */
    fun sensorToProPhoto(c: CameraCharacteristics, neutral: FloatArray): FloatArray? {
        val cm1 = rowMajor(c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1)) ?: return null
        val cm2 = rowMajor(c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2)) ?: cm1
        val fm1 = rowMajor(c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1))?.takeIf(::rowsNonZero) ?: IDENTITY.copyOf()
        val fm2 = rowMajor(c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2))?.takeIf(::rowsNonZero) ?: fm1.copyOf()
        val cal1 = rowMajor(c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1)) ?: IDENTITY.copyOf()
        val cal2 = rowMajor(c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2)) ?: cal1.copyOf()
        val ref1 = c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1)
            ?: CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_STANDARD_A
        val ref2 = c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt()
            ?: CameraMetadata.SENSOR_REFERENCE_ILLUMINANT1_D65
        normalizeFm(fm1); normalizeFm(fm2); normalizeFm(cm1); normalizeFm(cm2)
        if (neutral.size != 3 || neutral.any { !it.isFinite() || it <= 0f }) return null
        val factor = runCatching { interpolationFactor(ref1, ref2, cal1, cal2, cm1, cm2, neutral) }.getOrNull() ?: 0.5
        val toXyz = runCatching { cameraToXyzD50(fm1, fm2, cal1, cal2, neutral, factor) }.getOrNull() ?: return null
        return multiply(XYZ_TO_PROPHOTO, toXyz).takeIf { m -> m.all { it.isFinite() } }
    }

    private fun rowMajor(t: ColorSpaceTransform?): FloatArray? =
        t?.let { x -> FloatArray(9) { x.getElement(it % 3, it / 3).toFloat() } }

    private fun rowsNonZero(m: FloatArray) = (0 until 3).all { r -> (0 until 3).sumOf { abs(m[r * 3 + it]).toDouble() } != 0.0 }

    internal fun cameraToXyzD50(fm1: FloatArray, fm2: FloatArray, cal1: FloatArray, cal2: FloatArray,
                                neutral: FloatArray, factor: Double): FloatArray {
        val cc = lerp(cal1, cal2, factor)
        val inv = invert(cc) ?: throw IllegalArgumentException("Cannot invert calibration")
        val ref = map(inv, neutral)
        val n0 = max(ref[0], 1e-6f); val n1 = max(ref[1], 1e-6f); val n2 = max(ref[2], 1e-6f)
        val m = max(max(n0, n1), n2)
        val d = floatArrayOf(m / n0, 0f, 0f, 0f, m / n1, 0f, 0f, 0f, m / n2)
        return multiply(lerp(fm1, fm2, factor), multiply(d, inv))
    }

    internal fun interpolationFactor(ref1: Int, ref2: Int, cal1: FloatArray, cal2: FloatArray,
                                     cm1: FloatArray, cm2: FloatArray, neutral: FloatArray): Double {
        val t1 = ILLUMINANT_K[ref1] ?: throw IllegalArgumentException("Unknown illuminant $ref1")
        val t2 = ILLUMINANT_K[ref2] ?: throw IllegalArgumentException("Unknown illuminant $ref2")
        var f = 0.5
        var old = f
        var diff = Double.MAX_VALUE
        val x1 = multiply(cal1, cm1); val x2 = multiply(cal2, cm2)
        val lower = minOf(t1, t2).toDouble(); val upper = maxOf(t1, t2).toDouble()
        var limit = 30
        while (diff > 0.0001 && limit > 0) {
            val inv = invert(lerp(x1, x2, f)) ?: throw IllegalArgumentException("Singular XYZ->camera")
            val g = map(inv, neutral)
            val sum = g[0].toDouble() + g[1] + g[2]
            val x = if (sum <= 1e-9) 0.3127 else g[0] / sum
            val y = if (sum <= 1e-9) 0.3290 else g[1] / sum
            var denom = y - 0.1858
            if (abs(denom) < 1e-9) denom = if (denom < 0) -1e-9 else 1e-9
            val n = (x - 0.332) / denom
            val cct = -449 * n.pow(3) + 3525 * n.pow(2) - 6823.3 * n + 5520.33
            f = when {
                cct <= lower -> 1.0
                cct >= upper -> 0.0
                else -> (1.0 / cct - 1.0 / upper) / (1.0 / lower - 1.0 / upper)
            }
            if (lower == t1.toDouble()) f = 1.0 - f
            f = (f + old) / 2
            diff = abs(old - f)
            old = f
            limit--
        }
        return f
    }

    private fun normalizeFm(m: FloatArray) {
        val xyz = map(m, floatArrayOf(1f, 1f, 1f))
        val scaled = multiply(floatArrayOf(1f / xyz[0], 0f, 0f, 0f, 1f / xyz[1], 0f, 0f, 0f, 1f / xyz[2]), m)
        multiply(floatArrayOf(D50[0], 0f, 0f, 0f, D50[1], 0f, 0f, 0f, D50[2]), scaled).copyInto(m)
    }

    internal fun invert(m: FloatArray): FloatArray? {
        val a = DoubleArray(9) { m[it].toDouble() }
        val t00 = a[4] * a[8] - a[7] * a[5]; val t01 = a[7] * a[2] - a[1] * a[8]; val t02 = a[1] * a[5] - a[4] * a[2]
        val t10 = a[6] * a[5] - a[3] * a[8]; val t11 = a[0] * a[8] - a[6] * a[2]; val t12 = a[3] * a[2] - a[0] * a[5]
        val t20 = a[3] * a[7] - a[6] * a[4]; val t21 = a[6] * a[1] - a[0] * a[7]; val t22 = a[0] * a[4] - a[3] * a[1]
        val det = a[0] * t00 + a[1] * t10 + a[2] * t20
        if (abs(det) < 1e-9) return null
        return doubleArrayOf(t00, t01, t02, t10, t11, t12, t20, t21, t22).map { (it / det).toFloat() }.toFloatArray()
    }

    private fun map(m: FloatArray, v: FloatArray) = floatArrayOf(
        v[0] * m[0] + v[1] * m[1] + v[2] * m[2],
        v[0] * m[3] + v[1] * m[4] + v[2] * m[5],
        v[0] * m[6] + v[1] * m[7] + v[2] * m[8])

    internal fun multiply(a: FloatArray, b: FloatArray) = FloatArray(9) { i ->
        val r = i / 3; val c = i % 3
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
    }

    private fun lerp(a: FloatArray, b: FloatArray, f: Double) =
        FloatArray(9) { (a[it] * (1.0 - f) + b[it] * f).toFloat() }
}
