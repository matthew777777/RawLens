// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Placeholder ForwardMatrix repair, after rawr (github.com/adityawarmanfw/rawr,
// GPL-3.0) color/DcpProfile.cpp + camera/CameraDeviceSession.cpp.

package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.params.ColorSpaceTransform
import android.util.Log
import android.util.Rational
import java.util.WeakHashMap
import kotlin.math.abs
import kotlin.math.max

/**
 * Some HALs (OPPO Find X9 Ultra, OPPO/OnePlus Snapdragon builds) publish a
 * ForwardMatrix that is just the sRGB primaries in D50 XYZ ("this camera is
 * already sRGB"). Trusting it applies no camera-to-sRGB matrix and every
 * render comes out faded and desaturated. On the X9U logical cameras even the
 * ColorMatrix is sRGB with white balance baked in, while the physical camera
 * behind it carries the real calibration.
 *
 * [of] returns the static colour set every renderer should use: placeholder
 * ForwardMatrices are re-derived from their ColorMatrix; when that only gives
 * the placeholder back, the whole set is borrowed from a camera with the same
 * sensor. Values stay in Camera2 frozen order (see [toImmutableDoubles]).
 */
internal object CameraColorRepair {
    private const val TAG = "CameraColorRepair"

    /** Set once from [RawLensApp]; needed only to borrow from a sibling camera. */
    @Volatile var cameraManager: CameraManager? = null

    data class StaticColor(
        val colorMatrix1: ImmutableDoubleValues?,
        val colorMatrix2: ImmutableDoubleValues?,
        val calibration1: ImmutableDoubleValues?,
        val calibration2: ImmutableDoubleValues?,
        val forwardMatrix1: ImmutableDoubleValues?,
        val forwardMatrix2: ImmutableDoubleValues?,
        val illuminant1: Int?,
        val illuminant2: Int?,
    ) {
        /**
         * A placeholder ForwardMatrix, or none at all next to a ColorMatrix that is itself
         * sRGB with white balance baked in (the renderer would derive the placeholder from it).
         */
        val hasPlaceholder: Boolean
            get() = isPlaceholder(forwardMatrix1) || isPlaceholder(forwardMatrix2) ||
                (forwardMatrix1 == null && colorMatrixIsPlaceholder(colorMatrix1, illuminant1)) ||
                (forwardMatrix2 == null && colorMatrixIsPlaceholder(colorMatrix2, illuminant2))
    }

    private val cache = WeakHashMap<CameraCharacteristics, StaticColor>()

    fun of(chars: CameraCharacteristics): StaticColor = synchronized(cache) {
        cache.getOrPut(chars) { resolve(chars) }
    }

    /**
     * [of] for one frame: a camera whose own matrices are plain sRGB takes the correction the camera reports with the
     * frame, [transform] = COLOR_CORRECTION_TRANSFORM in Camera2 order. Everyone else gets [of].
     */
    fun of(chars: CameraCharacteristics, transform: DoubleArray?): StaticColor {
        val known = of(chars)
        val reported = synchronized(cache) { unresolved.getOrPut(chars) { needsFrame(chars) } }.color ?: return known
        synchronized(cache) { lastFrame?.let { if (it.chars === chars && it.transform.contentEquals(transform)) return it.color } }
        val color = PixelColour.frame(transform)?.let { withCorrection(reported, it) } ?: return known
        synchronized(cache) { lastFrame = LastFrame(chars, checkNotNull(transform), color) }
        return color
    }

    private class LastFrame(val chars: CameraCharacteristics, val transform: DoubleArray, val color: StaticColor)
    private var lastFrame: LastFrame? = null

    private class Unresolved(val color: StaticColor?)
    private val unresolved = WeakHashMap<CameraCharacteristics, Unresolved>()

    private fun needsFrame(chars: CameraCharacteristics): Unresolved {
        val reported = raw(chars)
        val helped = !reported.hasPlaceholder || !repairOwn(reported).hasPlaceholder || borrow(chars) != null
        return Unresolved(reported.takeUnless { helped })
    }

    /** The same set as Camera2 transforms, for code that writes or reads those. */
    class Transforms(
        val colorMatrix1: ColorSpaceTransform?,
        val colorMatrix2: ColorSpaceTransform?,
        val calibration1: ColorSpaceTransform?,
        val calibration2: ColorSpaceTransform?,
        val forwardMatrix1: ColorSpaceTransform?,
        val forwardMatrix2: ColorSpaceTransform?,
        val illuminant1: Int?,
        val illuminant2: Int?,
    )

    /**
     * The correction the camera sent with its latest frame, when that frame needed it ([of] with a transform); for
     * writers that start before they have a frame of their own.
     */
    fun recentTransform(chars: CameraCharacteristics): DoubleArray? =
        synchronized(cache) { lastFrame?.takeIf { it.chars === chars }?.transform?.copyOf() }

    /**
     * Cameras without a placeholder get exactly what the HAL reports, fractions included. [transform] is the
     * correction of one frame, as in [of].
     */
    fun transforms(c: CameraCharacteristics, transform: DoubleArray? = null): Transforms {
        val s = runCatching { if (raw(c).hasPlaceholder) of(c, transform) else null }.getOrNull()
            ?: return Transforms(
                c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1),
                c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2),
                c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1),
                c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2),
                c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1),
                c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2),
                c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1),
                c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt())
        return Transforms(transform(s.colorMatrix1), transform(s.colorMatrix2), transform(s.calibration1),
            transform(s.calibration2), transform(s.forwardMatrix1), transform(s.forwardMatrix2),
            s.illuminant1, s.illuminant2)
    }

    private fun transform(v: ImmutableDoubleValues?): ColorSpaceTransform? = rowMajor(v)?.let { m ->
        ColorSpaceTransform(Array(9) { Rational(Math.round(m[it] * 1_000_000).toInt(), 1_000_000) })
    }

    private fun raw(c: CameraCharacteristics) = StaticColor(
        c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM1).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_COLOR_TRANSFORM2).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM1).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_CALIBRATION_TRANSFORM2).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX1).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_FORWARD_MATRIX2).toImmutableDoubles(),
        c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT1),
        c.get(CameraCharacteristics.SENSOR_REFERENCE_ILLUMINANT2)?.toInt(),
    )

    private fun repairOwn(s: StaticColor): StaticColor = s.copy(
        forwardMatrix1 = repairOne(s.forwardMatrix1, s.colorMatrix1, s.illuminant1),
        forwardMatrix2 = repairOne(s.forwardMatrix2, s.colorMatrix2, s.illuminant2),
    )

    private fun resolve(chars: CameraCharacteristics): StaticColor {
        val reported = raw(chars)
        if (!reported.hasPlaceholder) return reported
        Log.i(TAG, "placeholder colour reported by camera; repairing")
        val own = repairOwn(reported)
        if (!own.hasPlaceholder) {
            Log.i(TAG, "placeholder ForwardMatrix replaced from ColorMatrix")
            return own
        }
        borrow(chars)?.let { return it }
        PixelColour.matrices(android.os.Build.MODEL, chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull())
            ?.let { real -> withCorrection(reported, real) }?.let {
                Log.i(TAG, "plain sRGB matrices replaced by this Pixel's own")
                return it
            }
        Log.w(TAG, "placeholder ForwardMatrix unresolved; colour will be desaturated")
        return own
    }

    /**
     * The colours of an opened DNG. Files from Pixels up to the 7 series carry the same plain sRGB matrices, those of
     * other apps too; newer files of the Pixel 4a carry a real ColorMatrix, but a ForwardMatrix that needs the
     * lookup table beside it, which is not applied here.
     */
    fun ofDng(reported: StaticColor, model: String?, focalMm: Float?): StaticColor {
        if (reported.hasPlaceholder) {
            val own = repairOwn(reported)
            if (!own.hasPlaceholder) return own
            return PixelColour.matrices(model, focalMm)?.let { withCorrection(reported, it) } ?: own
        }
        if (model?.startsWith("Pixel") != true) return reported
        fun forward(fm: ImmutableDoubleValues?, cm: ImmutableDoubleValues?, light: Int?): ImmutableDoubleValues? {
            val derived = forwardFromColorMatrix(rowMajor(cm) ?: return fm, light ?: return fm) ?: return fm
            return if (strength(rowMajor(fm) ?: return fm) < 1.15 && strength(derived) > 1.2) frozen(derived) else fm
        }
        return reported.copy(forwardMatrix1 = forward(reported.forwardMatrix1, reported.colorMatrix1, reported.illuminant1),
            forwardMatrix2 = forward(reported.forwardMatrix2, reported.colorMatrix2, reported.illuminant2))
    }

    /** How much a ForwardMatrix separates the colours: mean diagonal of balanced camera colour to sRGB; 1 = not at all. */
    private fun strength(fm: DoubleArray): Double = mul(checkNotNull(inv(SRGB_D50)), fm).let { (it[0] + it[4] + it[8]) / 3 }

    /**
     * Plain sRGB matrices with the camera's real colour correction put in. The white points they carry are real, and
     * measured per phone: Pixels keep them in the calibration matrix (and a second time in the ColorMatrix, so both
     * together apply the white balance twice), others only in the ColorMatrix.
     */
    internal fun withCorrection(s: StaticColor, real: PixelColour.Matrices): StaticColor? {
        fun one(cm: ImmutableDoubleValues?, cc: ImmutableDoubleValues?, light: Int?): Pair<DoubleArray, DoubleArray>? {
            val white = illuminantWhite(light ?: return null) ?: return null
            val calibration = rowMajor(cc)
            val inCalibration = calibration != null && (abs(calibration[0] - 1) > 0.15 || abs(calibration[8] - 1) > 0.15)
            val neutral = if (inCalibration) doubleArrayOf(calibration!![0], calibration[4], calibration[8])
                else mul(rowMajor(cm) ?: return null, white)
            if (neutral.any { !it.isFinite() || it <= 0.05 }) return null
            val forward = mul(SRGB_D50, if (light in LAMPS) real.lamp else real.daylight)
            val matrix = mul(DoubleArray(9).also { for (i in 0..2) it[i * 4] = neutral[i] / neutral[1] },
                mul(inv(forward) ?: return null, adaptToD50(white) ?: return null))
            return matrix to forward
        }
        val first = one(s.colorMatrix1, s.calibration1, s.illuminant1) ?: return null
        val second = one(s.colorMatrix2, s.calibration2, s.illuminant2)
        val none = frozen(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        return StaticColor(frozen(first.first), second?.let { frozen(it.first) }, none, second?.let { none },
            frozen(first.second), second?.let { frozen(it.second) }, s.illuminant1, s.illuminant2.takeIf { second != null })
    }

    /** Warm reference lights: tungsten, standard light A, studio tungsten. */
    private val LAMPS = setOf(3, 17, 24)

    private fun borrow(chars: CameraCharacteristics): StaticColor? {
        val manager = cameraManager ?: return null
        val ids = LinkedHashSet<String>()
        runCatching { ids += chars.physicalCameraIds }
        runCatching { ids += manager.cameraIdList }
        for (id in ids) {
            val donor = runCatching { manager.getCameraCharacteristics(id) }.getOrNull() ?: continue
            if (donor === chars || !sameSensor(chars, donor)) continue
            val color = repairOwn(raw(donor))
            if (color.hasPlaceholder || color.forwardMatrix1 == null) continue
            Log.i(TAG, "placeholder colour borrowed from camera $id")
            return color
        }
        return null
    }

    /** Same pixel array and same first focal length (rawr sameSensor). */
    private fun sameSensor(a: CameraCharacteristics, b: CameraCharacteristics): Boolean {
        val pa = a.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE) ?: return false
        val pb = b.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE) ?: return false
        if (pa != pb) return false
        val fa = a.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return false
        val fb = b.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return false
        return abs(fa - fb) <= 0.01f * max(fa, fb)
    }

    // sRGB -> XYZ(D50), Bradford-adapted primaries (row-major).
    private val SRGB_D50 = doubleArrayOf(
        0.4360747, 0.3850649, 0.1430804,
        0.2225045, 0.7168786, 0.0606169,
        0.0139322, 0.0971045, 0.7141733)

    private fun rowMajor(v: ImmutableDoubleValues?): DoubleArray? {
        val f = v?.toDoubleArray() ?: return null
        if (f.size != 9 || f.any { !it.isFinite() }) return null
        return DoubleArray(9) { i -> f[(i % 3) * 3 + i / 3] }
    }

    private fun frozen(rowMajor: DoubleArray) =
        ImmutableDoubleValues(DoubleArray(9) { i -> rowMajor[(i % 3) * 3 + i / 3] })

    /** HALs quantise the placeholder to 1/64 steps (max error ~0.004). */
    fun isPlaceholder(v: ImmutableDoubleValues?): Boolean = isPlaceholderRm(rowMajor(v))

    private fun isPlaceholderRm(m: DoubleArray?): Boolean =
        m != null && m.indices.all { abs(m[it] - SRGB_D50[it]) <= 0.01 }

    private fun colorMatrixIsPlaceholder(cm: ImmutableDoubleValues?, illuminant: Int?): Boolean {
        val cmRm = rowMajor(cm) ?: return false
        return isPlaceholderRm(forwardFromColorMatrix(cmRm, illuminant ?: return false))
    }

    private fun repairOne(fm: ImmutableDoubleValues?, cm: ImmutableDoubleValues?, illuminant: Int?): ImmutableDoubleValues? {
        if (!isPlaceholder(fm)) return fm
        val cmRm = rowMajor(cm) ?: return fm
        val derived = forwardFromColorMatrix(cmRm, illuminant ?: return fm) ?: return fm
        // A ColorMatrix that is itself sRGB-with-WB gives the placeholder back: no repair.
        return if (isPlaceholderRm(derived)) fm else frozen(derived)
    }

    private fun illuminantWhite(id: Int): DoubleArray? = when (id) {
        17 -> doubleArrayOf(1.09850, 1.0, 0.35585)
        18 -> doubleArrayOf(0.99072, 1.0, 0.85223)
        19 -> doubleArrayOf(0.98074, 1.0, 1.18232)
        20 -> doubleArrayOf(0.95682, 1.0, 0.92149)
        1, 21 -> doubleArrayOf(0.95047, 1.0, 1.08883)
        22 -> doubleArrayOf(0.94972, 1.0, 1.22638)
        23 -> doubleArrayOf(0.96422, 1.0, 0.82521)
        else -> SceneLinearColorProcessor.ILLUMINANT_KELVIN[id]?.let { k ->
            val t = k.toDouble()
            val x = -0.2661239e9 / (t * t * t) - 0.2343589e6 / (t * t) + 0.8776956e3 / t + 0.179910
            val y = -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867
            doubleArrayOf(x / y, 1.0, (1 - x - y) / y)
        }
    }

    /** ForwardMatrix implied by a ColorMatrix: camera neutral lands on D50 via Bradford. */
    private fun forwardFromColorMatrix(cm: DoubleArray, illuminant: Int): DoubleArray? {
        val white = illuminantWhite(illuminant) ?: return null
        val adapt = adaptToD50(white) ?: return null
        val cameraToXyz = inv(cm) ?: return null
        val neutral = mul(cm, white)
        val diag = DoubleArray(9).also { for (i in 0..2) it[i * 4] = neutral[i] }
        return mul(adapt, mul(cameraToXyz, diag)).takeIf { m -> m.all(Double::isFinite) }
    }

    /** Bradford: colours seen in the light [white] as they look in D50. */
    private fun adaptToD50(white: DoubleArray): DoubleArray? {
        val bradford = doubleArrayOf(.8951, .2664, -.1614, -.7502, 1.7135, .0367, .0389, -.0685, 1.0296)
        val bradfordInv = inv(bradford) ?: return null
        val from = mul(bradford, white)
        val to = mul(bradford, doubleArrayOf(0.96422, 1.0, 0.82521))
        val scale = DoubleArray(9).also { for (i in 0..2) it[i * 4] = to[i] / from[i] }
        return mul(bradfordInv, mul(scale, bradford))
    }

    private fun mul(a: DoubleArray, b: DoubleArray): DoubleArray = if (b.size == 3)
        DoubleArray(3) { r -> a[r * 3] * b[0] + a[r * 3 + 1] * b[1] + a[r * 3 + 2] * b[2] }
    else DoubleArray(9) { i -> val r = i / 3; val c = i % 3
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c] }

    private fun inv(m: DoubleArray): DoubleArray? {
        val det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
            m[2] * (m[3] * m[7] - m[4] * m[6])
        if (!(abs(det) > 1e-12)) return null
        return doubleArrayOf(
            (m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
            (m[5] * m[6] - m[3] * m[8]) / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
            (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det)
    }
}
