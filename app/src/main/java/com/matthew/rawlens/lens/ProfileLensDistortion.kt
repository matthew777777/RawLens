// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Build
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/**
 * Lens distortion calibrations for lenses whose camera reports none (Camera2 LENS_DISTORTION all
 * zero), attached to profile lenses ([DeviceLensProfiles.Lens.distortion]). Ported from rawr (a3nu
 * fork 9a5daa8, GPL-3): OPPO Find X9 Ultra 14 mm ultra-wide (camera 3, also its 50 MP H0.6 still),
 * OpenCV rational model on a 4096x3072 frame; vivo X200 Ultra ultra-wide from rawr #206.
 *
 * The DNG gets a DNG 1.6 WarpRectilinear2 opcode (id 14). The coefficients were fitted offline
 * in rawr to the rational model (max error < 1 px, checked here 2026-12-18); the ordinary
 * WarpRectilinear (r^2 powers) cannot follow this lens (60 px off at the corners).
 */
object ProfileLensDistortion {
    /** OpenCV rational model in pixel indices on a [width] x [height] frame. */
    typealias Rational = LensDistortion

    val OPPO_X9U_UW = Rational(
        4096, 3072, 1653.182373, 1651.603638, 2072.093506, 1555.526367,
        doubleArrayOf(-1.523303199, 0.898303035, -0.000230226, -0.000239175,
            -0.139561295, -1.505052822, 0.867703991, -0.126302408),
        doubleArrayOf(1.0, 0.0, 0.34683923899668195, -4.895417050027339,
            20.401719714752705, -23.02816741922891, -52.73939360910571,
            132.86825891301498, 2.220097927308937, -157.8718511064727,
            -35.28041885766229, 171.04407074078966, 87.31353925803705,
            -226.59108599551539, 86.12676914376544),
        doubleArrayOf(-0.0003601921248923189, -0.0003754972915047538),
    )

    /**
     * vivo X200 Ultra 14 mm ultra-wide (camera 4, also its 50 MP H14 still): rawr #206 (2acf16a, GPL-3)
     * rational calibration on 4096x3072; WarpRectilinear2 coefficients fitted here 2026-12-20
     * (least squares on a 257x193 grid, max error 0.06 px).
     */
    val VIVO_X200U_UW = Rational(
        4096, 3072, 1698.182744, 1696.500137, 2042.360233, 1548.313918,
        doubleArrayOf(-0.051307, 0.015171, 0.000123, 0.000357, 0.0, 0.0, -0.023536, 0.014256),
        doubleArrayOf(0.999857793462, 0.00802151773594, -0.292766405522, 2.02405304397,
            -13.9458079138, 63.820818562, -191.250822862, 377.404927507,
            -459.432845139, 244.069268467, 181.416462568, -447.438892089,
            368.077738692, -149.625335744, 25.0830792696),
        doubleArrayOf(0.000186645787953, 0.000540849175114),
    )

    /**
     * The calibration of the lens behind settings key [lensKey] (a camera ID, or a profile virtual
     * lens such as H0.6 on camera 3), from the phone's device profiles; null = none.
     */
    fun forCamera(lensKey: String?, model: String? = Build.MODEL, device: String? = Build.DEVICE): Rational? {
        val wanted = lensKey?.removePrefix(VirtualLens.READOUT_PREFIX) ?: return null
        val own = model?.let { DeviceLensProfiles.matching(it, device) }.orEmpty().flatMap(DeviceLensProfiles::plans)
            .firstOrNull { (_, key) -> key.removePrefix(VirtualLens.READOUT_PREFIX) == wanted }?.first
        return if (own != null) own.distortion
            else (LensRecipe.stored[VirtualLens.settingsKeyOf(wanted)] ?: LensRecipe.stored[wanted])?.distortion
    }

    /** Corrected normalized UV -> distorted UV (pixel centres at (i + 0.5) / size), any resolution. */
    fun sourceUv(cal: Rational, u: Double, v: Double): Pair<Double, Double> {
        val (x, y) = cal.sourcePixel(u * cal.width - 0.5, v * cal.height - 0.5)
        return (x + 0.5) / cal.width to (y + 0.5) / cal.height
    }

    /** Inverse of [sourceUv] (distorted -> corrected UV), by fixed-point iteration (rawr correctedUv). */
    fun correctedUv(cal: Rational, u: Double, v: Double): Pair<Double, Double> {
        var x = u; var y = v
        repeat(20) {
            val (su, sv) = sourceUv(cal, x, y)
            x += u - su; y += v - sv
        }
        return x to y
    }

    /** [width] x [height] has the calibration frame's aspect to within half a pixel (rawr scaledTo). */
    fun fits(cal: Rational, width: Int, height: Int): Boolean {
        if (width <= 0 || height <= 0) return false
        val sx = width.toDouble() / cal.width
        val sy = height.toDouble() / cal.height
        return abs(sx - sy) * max(cal.width, cal.height) <= 0.5 * max(sx, sy)
    }

    /**
     * OpcodeList3 bytes (one WarpRectilinear2) for a frame of [frameWidth] x [frameHeight] whose
     * retained rectangle is [active]. Null when the frame aspect differs from the calibration or
     * the crop is more than a sliver (the fitted coefficients assume the full-frame radius).
     */
    fun opcodeList(cal: Rational, frameWidth: Int, frameHeight: Int, active: RawCrop): ByteArray? {
        if (frameWidth <= 0 || frameHeight <= 0 || active.width <= 0 || active.height <= 0) return null
        if (!fits(cal, frameWidth, frameHeight)) return null
        val sx = frameWidth.toDouble() / cal.width
        val sy = frameHeight.toDouble() / cal.height
        val margin = 0.005
        if (active.left < 0 || active.top < 0 ||
            active.left.toLong() + active.width > frameWidth || active.top.toLong() + active.height > frameHeight ||
            frameWidth - active.width > frameWidth * margin || frameHeight - active.height > frameHeight * margin) return null
        // Continuous coordinates: the pixel edge scales, not the index.
        val cx = (cal.cx + 0.5) * sx - active.left
        val cy = (cal.cy + 0.5) * sy - active.top
        if (cx <= 0 || cy <= 0 || cx >= active.width || cy >= active.height) return null
        if (hypot(cx, cy) <= 0) return null
        val size = 4 + 15 * 8 + 2 * 8 + 2 * 8 + 2 * 8 + 4
        return ByteBuffer.allocate(4 + 16 + size).order(ByteOrder.BIG_ENDIAN).apply {
            putInt(1) // opcode count
            putInt(14).putInt(0x01060000).putInt(1).putInt(size) // WarpRectilinear2, optional
            putInt(1) // one plane for all colours
            cal.warpKr.forEach { putDouble(it) }
            cal.warpKt.forEach { putDouble(it) }
            putDouble(0.0).putDouble(1.0) // valid radius range
            putDouble(cx / active.width).putDouble(cy / active.height)
            putInt(0) // ordinary (not reciprocal) radial
        }.array()
    }
}

/**
 * The lens correction the RAW viewfinder is drawing right now (null = none, e.g. ISP preview), so
 * taps and sensor-space overlays use the picture the user sees. Set by the controller per frame.
 */
object VfLensWarp {
    @Volatile var current: ProfileLensDistortion.Rational? = null

    /** Corrected (displayed) sensor UV -> UV in the RAW frame: taps, metering, focus regions. */
    fun toSource(u: Float, v: Float): Pair<Float, Float> {
        val cal = current ?: return u to v
        val (su, sv) = ProfileLensDistortion.sourceUv(cal, u.toDouble(), v.toDouble())
        return su.toFloat().coerceIn(0f, 1f) to sv.toFloat().coerceIn(0f, 1f)
    }

    private var mapKey: Triple<ProfileLensDistortion.Rational, Int, Int>? = null
    private var map: IntArray? = null

    /**
     * For a [cols] x [rows] grid of RAW-frame cells (zebra / false-colour assist): which source
     * cell each corrected cell shows, nearest; null when no correction is drawn.
     */
    @Synchronized fun cellMap(cols: Int, rows: Int): IntArray? {
        val cal = current ?: return null
        if (cols <= 0 || rows <= 0) return null
        val key = Triple(cal, cols, rows)
        if (mapKey != key) {
            map = IntArray(cols * rows) { i ->
                val (su, sv) = ProfileLensDistortion.sourceUv(cal, (i % cols + 0.5) / cols, (i / cols + 0.5) / rows)
                val c = (su * cols).toInt().coerceIn(0, cols - 1)
                val r = (sv * rows).toInt().coerceIn(0, rows - 1)
                r * cols + c
            }
            mapKey = key
        }
        return map
    }

    /** RAW-frame UV -> where it shows in the corrected picture: faces, spot meter, zebras. */
    fun toCorrected(u: Float, v: Float): Pair<Float, Float> {
        val cal = current ?: return u to v
        return ProfileLensDistortion.correctedUv(cal, u.toDouble(), v.toDouble())
            .let { (cu, cv) -> cu.toFloat() to cv.toFloat() }
    }
}
