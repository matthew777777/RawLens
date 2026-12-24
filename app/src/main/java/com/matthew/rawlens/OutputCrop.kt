// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import java.nio.ByteBuffer
import kotlin.math.roundToInt

/**
 * Crop mode (per lens): frame the lens as a longer focal length, e.g. a 23 mm main as 28 / 35 / 50 mm.
 * The viewfinder is centre-scaled, JPEG and JPEG XL are cropped, and DNGs keep the whole sensor with
 * DefaultCropOrigin / DefaultCropSize, so editors open them framed and the rest stays recoverable.
 *
 * Each frame is cropped as it was framed when it was exposed: the controller records the crop per camera from
 * a sensor timestamp on ([record]); savers look it up from the frame's metadata ([factor]). Frames without a
 * record (imported or offline bursts) are never cropped.
 */
internal object OutputCrop {
    /** Equivalent focal lengths offered, in mm (the switcher's width-based equivalent). */
    val CHOICES = intArrayOf(28, 35, 40, 50, 75, 90, 105, 135, 200, 300, 400, 600, 800)
    private const val PREFS = "rawlens_output_crop"

    /** Saved choice for a lens settings key, 0 = off. */
    fun savedMm(context: Context, settingsKey: String?): Int = settingsKey?.let {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getInt(it, 0)
    } ?: 0

    fun save(context: Context, settingsKey: String, mm: Int) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().apply {
            if (mm <= 0) remove(settingsKey) else putInt(settingsKey, mm)
        }.apply()
    }

    private const val KEY_FRAME_LINES = "frame_lines"

    /**
     * Viewfinder style (all lenses): false = Fill (the view is zoomed to the photo), true = frame lines (whole view,
     * outside the photo dimmed, as on a rangefinder). The saved photo is the same either way.
     */
    fun frameLines(context: Context): Boolean =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_FRAME_LINES, false)

    fun setFrameLines(context: Context, on: Boolean) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_FRAME_LINES, on).apply()
    }

    /** Tightest crop on any lens, as a factor of the lens itself (past it too few pixels are left). */
    const val MAX_FACTOR = 4f

    /** Longest crop pinch reaches on a [nativeMm] lens, in mm. */
    fun maxMm(nativeMm: Float): Int = (nativeMm * MAX_FACTOR).toInt()

    /** Any whole-mm crop from just past the lens itself ([choices]' threshold) to [maxMm]; presets are only stops. */
    fun valid(mm: Int, nativeMm: Float): Boolean =
        nativeMm.isFinite() && nativeMm > 0f && mm >= nativeMm * 1.08f && mm <= maxMm(nativeMm)

    /** Choices longer than the lens itself ([nativeMm]) up to [maxMm]; a few percent tighter does not count. */
    fun choices(nativeMm: Float): List<Int> =
        if (!nativeMm.isFinite() || nativeMm <= 0f) emptyList()
        else CHOICES.filter { it >= nativeMm * 1.08f && it <= maxMm(nativeMm) }

    /** Crop factor for [mm] on a [nativeMm] lens; 1 = none. */
    fun factorFor(mm: Int, nativeMm: Float): Float =
        if (mm <= 0 || !nativeMm.isFinite() || nativeMm <= 0f) 1f else (mm / nativeMm).coerceIn(1f, MAX_FACTOR)

    private data class Entry(val cameraId: String, val sinceNs: Long, val factor: Float)
    private val entries = ArrayDeque<Entry>()

    /** Frames of [cameraId] from sensor time [sinceNs] on are framed with [factor]. */
    @Synchronized fun record(cameraId: String, sinceNs: Long, factor: Float) {
        entries.addLast(Entry(cameraId, sinceNs, factor))
        while (entries.size > 64) entries.removeFirst()
    }

    @Synchronized fun factor(cameraId: String?, timestampNs: Long): Float =
        entries.lastOrNull { it.cameraId == cameraId && it.sinceNs <= timestampNs }?.factor ?: 1f

    /** An explicit [RawFrameMetadata.outputCrop] wins over the registry (root and synthesized-metadata paths). */
    fun factor(metadata: RawFrameMetadata): Float =
        if (metadata.outputCrop > 0f) metadata.outputCrop else factor(metadata.cameraId, metadata.timestampNanos)

    @Synchronized internal fun clearForTest() = entries.clear()

    /** Centred crop `[x, y, w, h]` of [w]x[h] by [factor], on a [align]-pixel grid (CFA phase); null = none. */
    fun rect(w: Int, h: Int, factor: Float, align: Int = 4): IntArray? {
        if (factor <= 1.001f || w <= 0 || h <= 0) return null
        fun size(n: Int) = ((n / factor / align).roundToInt() * align).coerceIn(align, n)
        val cw = size(w); val ch = size(h)
        val x = (w - cw) / 2 / align * align
        val y = (h - ch) / 2 / align * align
        return intArrayOf(x, y, cw, ch)
    }

    /** DefaultCropOrigin / DefaultCropSize inside an active area of [w]x[h] (replaces any written before). */
    fun tagDng(fields: TiffFields, metadata: RawFrameMetadata, w: Int, h: Int) {
        val r = rect(w, h, factor(metadata)) ?: return
        fields.drop(50719)
        fields.drop(50720)
        fields.longs(50719, r[0], r[1])
        fields.longs(50720, r[2], r[3])
    }

    /** Cropped copy of [bitmap], or [bitmap] itself without a crop. */
    fun crop(bitmap: Bitmap, factor: Float): Bitmap {
        val r = rect(bitmap.width, bitmap.height, factor, align = 2) ?: return bitmap
        return Bitmap.createBitmap(bitmap, r[0], r[1], r[2], r[3])
    }

    /** The developed JPEG cropped (gain map in step); the caller recycles what is not in [developed]. */
    fun crop(developed: DevelopedJpeg, factor: Float): DevelopedJpeg {
        val bitmap = crop(developed.bitmap, factor)
        if (bitmap === developed.bitmap) return developed
        return developed.copy(bitmap = bitmap, gainmap = developed.gainmap?.let { crop(it, factor) })
    }

    /** Takes [developed]: returns it, or a cropped copy (and closes the original). */
    fun crop(developed: DevelopedJxl, factor: Float): DevelopedJxl {
        val r = rect(developed.width, developed.height, factor, align = 2) ?: return developed
        val out = HdrPlusVulkan.allocBuffer(r[2].toLong() * r[3] * 8)
        try {
            copyRows(developed.halfRgba, developed.width, r, 8, out)
        } catch (failure: Throwable) {
            HdrPlusVulkan.freeBuffer(out)
            throw failure
        }
        developed.close()
        return DevelopedJxl(out, r[2], r[3], developed.settings)
    }

    /** Pure buffer row copy for tests: [src] w x h x [bytes]-per-pixel -> crop of [r]. */
    internal fun copyRows(src: ByteBuffer, w: Int, r: IntArray, bytes: Int, dst: ByteBuffer) {
        val s = src.duplicate(); val d = dst.duplicate()
        for (y in 0 until r[3]) {
            val at = ((r[1] + y) * w + r[0]) * bytes
            s.limit(at + r[2] * bytes).position(at)
            d.position(y * r[2] * bytes)
            d.put(s)
        }
    }
}
