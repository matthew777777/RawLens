// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Detects HALs that already flatten RAW yet still return a full lens-shading map (realme RMX5011): applying
 * that map corrects vignetting twice, so corners come out white. Nothing in the metadata says so; the RAW does.
 *
 * Per capture: green-channel medians of the RAW centre and four corner boxes give the RAW's own falloff R
 * (corner / centre); the map's green gains at the same places give the falloff a still-vignetted RAW would
 * show, 1 / Gc. s = -ln R / ln Gc is ~1 when the RAW carries the vignetting the map undoes and ~0 when the
 * RAW is already flat. One scene's content dominates a single s, so each lens keeps a running mean; after
 * [MIN_SAMPLES] captures with mean s below [FLAT_S] that lens's map is dropped ([apply]). Natural scenes
 * tend to be darker toward the corners, which pushes s UP, i.e. towards keeping the map (the safe side).
 */
internal object LensShadingAuto {
    private const val TAG = "LensShadingAuto"
    private const val PREFS = "lens_shading_auto"
    private const val KEY_PER_LENS = "per_lens"
    private const val MIN_SAMPLES = 8
    private const val FLAT_S = 0.35
    private const val MIN_MAP_FALLOFF = 1.3f   // weaker maps cannot tell the two cases apart

    @Volatile private var prefs: SharedPreferences? = null
    /**
     * Settings key of the lens being opened (RawCameraController): [LensShadingStrength.apply] drops its map
     * when pre-shaded. Lenses sharing a camera ID (an in-sensor crop next to the full lens) read out different
     * parts of the image circle, so evidence is kept per lens: a crop looks flat and must not clear the map of
     * the full lens.
     */
    @Volatile var currentLens: String? = null

    private data class Entry(val cameraId: String, val sinceNs: Long, val lens: String)
    private val entries = ArrayDeque<Entry>()

    /** Frames of [cameraId] from sensor time [sinceNs] on come from [lens] (saves can outlive a lens switch). */
    @Synchronized fun record(cameraId: String, sinceNs: Long, lens: String) {
        entries.addLast(Entry(cameraId, sinceNs, lens))
        while (entries.size > 64) entries.removeFirst()
    }

    /** Lens a frame was shot with; the camera ID itself when unknown. */
    @Synchronized fun lensOf(cameraId: String, timestampNs: Long?): String =
        entries.lastOrNull { it.cameraId == cameraId && timestampNs != null && it.sinceNs <= timestampNs }?.lens ?: cameraId

    fun init(context: Context) {
        val p = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        if (!p.getBoolean(KEY_PER_LENS, false)) {
            // Evidence used to be per camera ID: forget it where several lenses were mixed.
            p.edit().apply {
                VirtualLensStore(context).all().map { it.baseCameraId }.distinct().forEach { id ->
                    listOf("n", "sum", "sum2", "flat").forEach { remove("$id.$it") }
                }
            }.putBoolean(KEY_PER_LENS, true).apply()
        }
        prefs = p
    }

    /** True once [lens] (settings key) is known to deliver pre-shaded RAW. */
    fun preShaded(lens: String): Boolean = prefs?.getBoolean("$lens.flat", false) == true

    /** For logs: what is known about [lens]. */
    fun describe(lens: String): String {
        val p = prefs ?: return "unknown"
        val n = p.getInt("$lens.n", 0)
        return "preShaded=${preShaded(lens)} samples=$n mean=${if (n > 0) p.getFloat("$lens.sum", 0f) / n else 0f}"
    }

    /** One line with the HAL map as returned: green gain in the centre and corners, and its range. */
    fun logMap(source: String, lens: String, map: android.hardware.camera2.params.LensShadingMap, detail: String) {
        val r = map.rowCount; val c = map.columnCount
        val gains = FloatArray(map.gainFactorCount).also { map.copyGainFactors(it, 0) }
        if (r < 1 || c < 1 || gains.size < r * c * 4) return
        fun g(y: Int, x: Int) = gains[(y * c + x) * 4 + 1]
        Log.i(TAG, "%s lens %s %dx%d green centre=%.3f corners=%.3f/%.3f/%.3f/%.3f min=%.3f max=%.3f %s %s".format(
            java.util.Locale.US, source, lens, c, r, g(r / 2, c / 2), g(0, 0), g(0, c - 1), g(r - 1, 0), g(r - 1, c - 1),
            gains.min(), gains.max(), detail, describe(lens)))
    }

    /** Identity gains for a pre-shaded lens (in place), else unchanged. */
    fun apply(lens: String, gains: FloatArray): FloatArray {
        if (preShaded(lens)) gains.fill(1f)
        return gains
    }

    /**
     * One capture's evidence. [gains] = the HAL map as returned (rows x cols x 4: R, Geven, Godd, B), [plane] =
     * 16-bit RAW (pixelStride 2), [cfa] = SENSOR_INFO_COLOR_FILTER_ARRANGEMENT.
     */
    fun observe(
        lens: String, gains: FloatArray, rows: Int, cols: Int,
        plane: ByteBuffer, rowStride: Int, pixelStride: Int, width: Int, height: Int,
        cfa: Int, black: Float, white: Float
    ) {
        val p = prefs ?: return
        if (pixelStride != 2 || rows < 2 || cols < 2 || gains.size < rows * cols * 4 || width < 64 || height < 64 || cfa !in 0..3) return
        // settled either way: no more sampling (flat, or 20 captures clearly using the map)
        if (p.getBoolean("$lens.flat", false)) return
        val done = p.getInt("$lens.n", 0)
        if (done >= 20 && p.getFloat("$lens.sum", 0f) / done > 0.6f) return
        fun mapG(nx: Float, ny: Float): Float {
            val x = nx * (cols - 1); val y = ny * (rows - 1)
            val x0 = x.toInt().coerceIn(0, cols - 1); val y0 = y.toInt().coerceIn(0, rows - 1)
            val x1 = minOf(x0 + 1, cols - 1); val y1 = minOf(y0 + 1, rows - 1)
            val tx = x - x0; val ty = y - y0
            fun g(r: Int, c: Int) = 0.5f * (gains[(r * cols + c) * 4 + 1] + gains[(r * cols + c) * 4 + 2])
            return (g(y0, x0) * (1 - tx) + g(y0, x1) * tx) * (1 - ty) + (g(y1, x0) * (1 - tx) + g(y1, x1) * tx) * ty
        }
        // green sites: RGGB / BGGR at (x + y) odd, GRBG / GBRG at (x + y) even
        val greenParity = if (cfa == 0 || cfa == 3) 1 else 0
        val buf = plane.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val range = (white - black).coerceAtLeast(1f)
        fun boxMedian(cx: Float, cy: Float): Float {
            val bw = (0.08f * width).toInt(); val bh = (0.08f * height).toInt()
            val x0 = (cx * width - bw / 2).toInt().coerceIn(0, width - bw); val y0 = (cy * height - bh / 2).toInt().coerceIn(0, height - bh)
            val step = maxOf(2, minOf(bw, bh) / 24) and 1.inv()
            val v = ArrayList<Float>(700)
            var y = y0
            while (y < y0 + bh) {
                var x = x0 + ((y + x0 + greenParity) and 1)   // x + y has the green parity
                while (x < x0 + bw) {
                    val idx = y * rowStride + x * 2
                    if (idx + 1 < buf.limit()) v += ((buf.getShort(idx).toInt() and 0xffff) - black) / range
                    x += step
                }
                y += step
            }
            if (v.size < 16) return Float.NaN
            v.sort()
            return v[v.size / 2]
        }
        val centre = boxMedian(0.5f, 0.5f)
        if (!(centre in 0.05f..0.8f)) return
        val gC = mapG(0.5f, 0.5f)
        var sumLogR = 0.0; var sumLogG = 0.0; var n = 0
        for ((cx, cy) in listOf(0.08f to 0.08f, 0.92f to 0.08f, 0.08f to 0.92f, 0.92f to 0.92f)) {
            val m = boxMedian(cx, cy)
            if (!(m in 0.01f..0.9f)) continue
            val gc = mapG(cx, cy) / gC
            if (gc < MIN_MAP_FALLOFF) continue
            sumLogR += ln((m / centre).toDouble()); sumLogG += ln(gc.toDouble()); n++
        }
        if (n < 2) return
        val s = (-sumLogR / sumLogG).coerceIn(-1.0, 2.0)
        val k = p.getInt("$lens.n", 0) + 1
        val sum = p.getFloat("$lens.sum", 0f) + s.toFloat()
        val sum2 = p.getFloat("$lens.sum2", 0f) + (s * s).toFloat()
        val mean = sum / k
        val se = sqrt(maxOf(sum2 / k - mean * mean, 0f) / k)
        val flat = k >= MIN_SAMPLES && mean < FLAT_S && mean + 2 * se < 0.6f
        p.edit().putInt("$lens.n", k).putFloat("$lens.sum", sum).putFloat("$lens.sum2", sum2)
            .putBoolean("$lens.flat", flat).apply()
        Log.i(TAG, "lens $lens: s %.2f (corners %d) -> mean %.2f +- %.2f over %d%s".format(
            s, n, mean, se, k, if (flat) ": RAW already shaded, HAL map dropped" else ""))
    }
}
