// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import android.util.Half
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Frame / info-card look for saved JPEG + JXL (darktable framing + phone "watermark" cards). */
enum class FrameStyle(val label: String) {
    OFF("Off"),
    WHITE("Plain border"),
    CLASSIC("Info strip"),
    GALLERY("Gallery"),
    POSTCARD("Postcard"),
    OVERLAY("Text on photo")
}

/** Shot facts printed on the card. Any null field is left out. */
data class FrameInfo(
    val title: String,
    val make: String,
    val focal35: Int?,
    val aperture: Float?,
    val exposureNanos: Long?,
    val iso: Int?,
    val gps: GpsLocation?,
    val timeMillis: Long
)

/**
 * darktable "framing"-style border and info cards on the final JPEG / JXL. Output is written
 * upright (EXIF orientation 1) so the card's bottom is the picture's bottom. Not applied with
 * Ultra HDR (the gain map must match the base image). The DNG is never touched.
 */
internal object FrameBorder {
    const val KEY_STYLE = "frame_style"
    const val KEY_PERCENT = "frame_border_percent"
    const val KEY_SHOW_GPS = "frame_show_gps"
    const val KEY_SHOW_DATE = "frame_show_date"
    const val KEY_DARK = "frame_dark"
    const val KEY_TITLE = "frame_title"
    const val MAX_PERCENT = 20f

    data class Prefs(
        val style: FrameStyle, val percent: Float, val showGps: Boolean,
        val showDate: Boolean, val dark: Boolean, val title: String
    ) {
        val active: Boolean get() = style != FrameStyle.OFF && (style != FrameStyle.WHITE || percent > 0f)
    }

    fun prefs(context: Context): Prefs {
        val p = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        val pct = p.getFloat(KEY_PERCENT, 0f).takeIf(Float::isFinite)?.coerceIn(0f, MAX_PERCENT) ?: 0f
        // Older builds only had the slider: a non-zero slider meant a plain white border.
        val style = p.getString(KEY_STYLE, null)?.let { s -> FrameStyle.entries.firstOrNull { it.name == s } }
            ?: if (pct > 0f) FrameStyle.WHITE else FrameStyle.OFF
        return Prefs(
            style, pct, p.getBoolean(KEY_SHOW_GPS, false), p.getBoolean(KEY_SHOW_DATE, true),
            p.getBoolean(KEY_DARK, false), p.getString(KEY_TITLE, "").orEmpty().trim()
        )
    }

    fun active(context: Context): Boolean = prefs(context).active

    /** Plain border needs a width: picking it with the slider at 0 gives it a visible one. */
    const val DEFAULT_PLAIN_PERCENT = 3f

    fun setStyle(context: Context, style: FrameStyle) {
        val p = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        val edit = p.edit().putString(KEY_STYLE, style.name)
        if (style == FrameStyle.WHITE && p.getFloat(KEY_PERCENT, 0f) <= 0f) edit.putFloat(KEY_PERCENT, DEFAULT_PLAIN_PERCENT)
        edit.apply()
    }

    // ---- shot info --------------------------------------------------------------------------

    fun info(
        context: Context, metadata: RawFrameMetadata, gps: GpsLocation?, timeMillis: Long,
        sourceCamera: Pair<String?, String?>?, prefs: Prefs
    ): FrameInfo {
        val make = (sourceCamera?.first ?: Build.MANUFACTURER).orEmpty()
        val title = prefs.title.ifEmpty {
            sourceCamera?.second?.takeIf { it.isNotBlank() } ?: deviceName()
        }
        return FrameInfo(
            title = title, make = make,
            focal35 = metadata.focalLengthMm?.let { focal35(context, metadata, it) },
            aperture = metadata.aperture, exposureNanos = metadata.exposureTimeNanos,
            iso = metadata.sensitivityIso, gps = if (prefs.showGps) gps else null,
            timeMillis = timeMillis
        )
    }

    private fun deviceName(): String {
        val market = runCatching {
            Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
                .let { m -> listOf("ro.product.marketname", "ro.vendor.product.marketname", "ro.product.vendor.marketname")
                    .map { m.invoke(null, it) as? String }.firstOrNull { !it.isNullOrBlank() } }
        }.getOrNull()
        if (!market.isNullOrBlank()) return market
        val m = Build.MODEL.orEmpty()
        val brand = Build.MANUFACTURER.orEmpty().replaceFirstChar { it.titlecase(Locale.US) }
        return if (m.startsWith(brand, ignoreCase = true)) m else "$brand $m"
    }

    /** 35 mm-equivalent focal length from the sensor's physical diagonal. */
    private fun focal35(context: Context, metadata: RawFrameMetadata, focal: Float): Int? = runCatching {
        val cm = context.getSystemService(CameraManager::class.java)
        val id = metadata.activePhysicalCameraId?.takeIf { it.isNotEmpty() } ?: metadata.cameraId
        val size = cm.getCameraCharacteristics(id).get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            ?: return@runCatching null
        val diag = sqrt(size.width * size.width + size.height * size.height)
        if (diag <= 0f) null else (focal * 43.27f / diag).roundToInt()
    }.getOrNull()

    private fun shutter(n: Long): String =
        if (n >= 500_000_000L) String.format(Locale.US, "%.1fs", n / 1e9).replace(".0s", "s")
        else "1/${(1e9 / n).roundToInt()}s"

    private fun fnum(f: Float) = "f/" + String.format(Locale.US, if (f >= 10f) "%.0f" else "%.2f", f)
        .trimEnd('0').trimEnd('.')

    private fun dms(v: Double, pos: Char, neg: Char): String {
        val a = abs(v); val d = a.toInt(); val mf = (a - d) * 60; val m = mf.toInt()
        val s = ((mf - m) * 60).roundToInt().coerceAtMost(59)
        return "$d°${"%02d".format(m)}'${"%02d".format(s)}\"${if (v >= 0) pos else neg}"
    }

    private fun gpsLine(g: GpsLocation) = "${dms(g.latitude, 'N', 'S')}  ${dms(g.longitude, 'E', 'W')}"
    private fun dateLine(t: Long) = SimpleDateFormat("yyyy.MM.dd  HH:mm", Locale.US).format(Date(t))

    private fun paramParts(i: FrameInfo): List<Pair<String, String>> = buildList {
        i.focal35?.let { add("FL" to "${it}mm") }
        i.aperture?.let { add("Aperture" to fnum(it)) }
        i.exposureNanos?.takeIf { it > 0 }?.let { add("Shutter" to shutter(it)) }
        i.iso?.let { add("ISO" to "$it") }
    }

    private fun paramLine(i: FrameInfo) =
        paramParts(i).joinToString("   ") { (k, v) -> if (k == "ISO") "ISO$v" else v }

    // ---- layout -----------------------------------------------------------------------------

    private class Span(val text: String, val paint: Paint)
    private class Line(val spans: List<Span>, val align: Paint.Align, val baseline: Float, val x: Float)

    private class Layout(
        val outW: Int, val outH: Int, val photo: Rect, val bg: Int, val lines: List<Line>
    ) {
        fun drawText(c: Canvas) {
            for (l in lines) {
                val total = l.spans.sumOf { it.paint.measureText(it.text).toDouble() }.toFloat()
                var x = when (l.align) {
                    Paint.Align.CENTER -> l.x - total / 2
                    Paint.Align.RIGHT -> l.x - total
                    else -> l.x
                }
                for (s in l.spans) {
                    s.paint.textAlign = Paint.Align.LEFT
                    c.drawText(s.text, x, l.baseline, s.paint)
                    x += s.paint.measureText(s.text)
                }
            }
        }
    }

    private fun paint(size: Float, color: Int, tf: Typeface, spacing: Float = 0f, shadow: Boolean = false) =
        Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
            textSize = size; this.color = color; typeface = tf; letterSpacing = spacing
            if (shadow) setShadowLayer(size * 0.25f, 0f, size * 0.06f, 0x99000000.toInt())
        }

    private fun layout(w: Int, h: Int, p: Prefs, info: FrameInfo): Layout {
        val short = min(w, h).toFloat()
        val long = max(w, h)
        val u = short * 0.036f
        var b = if (p.percent <= 0f) 0 else (long * p.percent / 100f).roundToInt().coerceAtLeast(1)
        if (p.style != FrameStyle.WHITE && p.style != FrameStyle.OVERLAY) b = max(b, (short * 0.025f).roundToInt())
        val dark = p.dark
        val bg = if (dark) 0xFF101010.toInt() else Color.WHITE
        val ink = if (dark) 0xFFEDEDED.toInt() else 0xFF161616.toInt()
        val sub = if (dark) 0xFFA8A8A8.toInt() else 0xFF5A5A5A.toInt()
        val accent = if (dark) 0xFFFF6B6B.toInt() else 0xFFC0242B.toInt()
        val bold = Typeface.create("sans-serif-medium", Typeface.BOLD)
        val regular = Typeface.create("sans-serif", Typeface.NORMAL)
        val light = Typeface.create("sans-serif-light", Typeface.NORMAL)
        val serifItalic = Typeface.create(Typeface.SERIF, Typeface.BOLD_ITALIC)
        val params = paramLine(info)
        val gps = info.gps?.let(::gpsLine)
        val date = if (p.showDate) dateLine(info.timeMillis) else null

        fun stack(top: Float, cx: Float, items: List<Pair<String, Paint>>, gap: Float): Pair<List<Line>, Float> {
            var y = top
            val out = ArrayList<Line>()
            for ((t, pt) in items) {
                y += pt.textSize
                out += Line(listOf(Span(t, pt)), Paint.Align.CENTER, y, cx)
                y += gap
            }
            return out to (y - gap)
        }

        when (p.style) {
            FrameStyle.OFF, FrameStyle.WHITE ->
                return Layout(w + 2 * b, h + 2 * b, Rect(b, b, b + w, b + h), bg, emptyList())

            FrameStyle.CLASSIC -> {
                val items = buildList {
                    add(info.title to paint(u * 1.0f, ink, bold))
                    if (params.isNotEmpty()) add(params to paint(u * 0.62f, sub, regular, 0.04f))
                    gps?.let { add(it to paint(u * 0.55f, sub, regular, 0.04f)) }
                    date?.let { add(it to paint(u * 0.55f, sub, regular, 0.06f)) }
                }
                val outW = w + 2 * b
                val (lines, end) = stack(h + b + u * 1.3f, outW / 2f, items, u * 0.45f)
                return Layout(outW, (end + u * 1.3f).roundToInt(), Rect(b, b, b + w, b + h), bg, lines)
            }

            FrameStyle.GALLERY -> {
                val side = max(b, (short * 0.012f).roundToInt())
                val top = max(b, (u * 3.4f).roundToInt())
                val outW = w + 2 * side
                val lines = ArrayList<Line>()
                if (info.make.isNotBlank()) {
                    val mp = paint(u * 0.95f, ink, serifItalic, 0.3f)
                    lines += Line(listOf(Span(info.make.uppercase(Locale.US), mp)), Paint.Align.CENTER,
                        top / 2f + mp.textSize * 0.36f, outW / 2f)
                }
                var y = top + h + u * 1.5f + u * 0.95f
                lines += Line(listOf(Span(info.title, paint(u * 0.95f, ink, regular))), Paint.Align.CENTER, y, outW / 2f)
                val parts = paramParts(info)
                if (parts.isNotEmpty()) {
                    y += u * 0.95f + u * 0.6f
                    val lab = paint(u * 0.52f, sub, light)
                    val v = paint(u * 0.52f, ink, regular)
                    val spans = ArrayList<Span>()
                    parts.forEachIndexed { k, (key, value) ->
                        if (k > 0) spans += Span("      ", v)
                        spans += Span("$key  ", lab); spans += Span(value, v)
                    }
                    lines += Line(spans, Paint.Align.CENTER, y, outW / 2f)
                }
                listOfNotNull(gps, date).joinToString("     ").takeIf { it.isNotEmpty() }?.let {
                    y += u * 0.5f + u * 0.5f
                    lines += Line(listOf(Span(it, paint(u * 0.46f, sub, light, 0.05f))), Paint.Align.CENTER, y, outW / 2f)
                }
                return Layout(outW, (y + u * 1.5f).roundToInt(), Rect(side, top, side + w, top + h), bg, lines)
            }

            FrameStyle.POSTCARD -> {
                val top = max(b, (u * 2.2f).roundToInt())
                val outW = w + 2 * b
                val lines = ArrayList<Line>()
                date?.let {
                    val dp = paint(u * 0.55f, ink, regular, 0.08f)
                    lines += Line(listOf(Span(it, dp)), Paint.Align.RIGHT, top / 2f + dp.textSize * 0.36f, (b + w).toFloat())
                }
                val items = buildList {
                    if (params.isNotEmpty()) add(params to paint(u * 0.6f, accent, regular, 0.06f))
                    gps?.let { add(it to paint(u * 0.55f, ink, regular, 0.04f)) }
                    add(info.title to paint(u * 0.95f, ink, bold))
                }
                val (body, end) = stack(top + h + u * 1.4f, outW / 2f, items, u * 0.5f)
                lines += body
                return Layout(outW, (end + u * 1.4f).roundToInt(), Rect(b, top, b + w, top + h), bg, lines)
            }

            FrameStyle.OVERLAY -> {
                val white = Color.WHITE
                val items = buildList {
                    add(info.title to paint(u * 0.8f, white, bold, shadow = true))
                    if (params.isNotEmpty()) add(params to paint(u * 0.5f, white, regular, 0.04f, true))
                    gps?.let { add(it to paint(u * 0.46f, white, regular, 0.04f, true)) }
                    date?.let { add(it to paint(u * 0.46f, white, regular, 0.06f, true)) }
                }
                val gap = u * 0.35f
                val height = items.sumOf { it.second.textSize.toDouble() }.toFloat() + gap * (items.size - 1)
                val (lines, _) = stack(h - u * 1.6f - height, w / 2f, items, gap)
                return Layout(w, h, Rect(0, 0, w, h), bg, lines)
            }
        }
    }

    // ---- orientation ------------------------------------------------------------------------

    private fun swaps(o: Int) = o in 5..8

    /** Matrix mapping stored pixels to upright display pixels for EXIF orientation [o]. */
    private fun orientMatrix(o: Int, w: Float, h: Float) = Matrix().apply {
        val v = when (o) {
            2 -> floatArrayOf(-1f, 0f, w, 0f, 1f, 0f)
            3 -> floatArrayOf(-1f, 0f, w, 0f, -1f, h)
            4 -> floatArrayOf(1f, 0f, 0f, 0f, -1f, h)
            5 -> floatArrayOf(0f, 1f, 0f, 1f, 0f, 0f)
            6 -> floatArrayOf(0f, -1f, h, 1f, 0f, 0f)
            7 -> floatArrayOf(0f, -1f, h, -1f, 0f, w)
            8 -> floatArrayOf(0f, 1f, 0f, -1f, 0f, w)
            else -> floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f)
        }
        setValues(floatArrayOf(v[0], v[1], v[2], v[3], v[4], v[5], 0f, 0f, 1f))
    }

    /** Stored pixel index for upright pixel (dx, dy). */
    private fun srcIndex(o: Int, dx: Int, dy: Int, w: Int, h: Int): Int {
        val (sx, sy) = when (o) {
            2 -> (w - 1 - dx) to dy
            3 -> (w - 1 - dx) to (h - 1 - dy)
            4 -> dx to (h - 1 - dy)
            5 -> dy to dx
            6 -> dy to (h - 1 - dx)
            7 -> (w - 1 - dy) to (h - 1 - dx)
            8 -> (w - 1 - dy) to dx
            else -> dx to dy
        }
        return sy * w + sx
    }

    // ---- JPEG -------------------------------------------------------------------------------

    /** Framed upright bitmap, or the input when the frame is off. Caller writes orientation 1. */
    fun apply(bitmap: Bitmap, orientation: Int, prefs: Prefs, info: FrameInfo): Bitmap {
        if (!prefs.active) return bitmap
        val dw = if (swaps(orientation)) bitmap.height else bitmap.width
        val dh = if (swaps(orientation)) bitmap.width else bitmap.height
        val l = layout(dw, dh, prefs, info)
        val out = Bitmap.createBitmap(
            l.outW, l.outH, bitmap.config ?: Bitmap.Config.ARGB_8888, bitmap.hasAlpha(),
            bitmap.colorSpace ?: android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.SRGB)
        )
        val c = Canvas(out)
        c.drawColor(l.bg)
        val m = orientMatrix(orientation, bitmap.width.toFloat(), bitmap.height.toFloat())
        m.postTranslate(l.photo.left.toFloat(), l.photo.top.toFloat())
        c.drawBitmap(bitmap, m, Paint(Paint.FILTER_BITMAP_FLAG))
        l.drawText(c)
        return out
    }

    // ---- JXL (RGBA half, display-encoded) ---------------------------------------------------

    private fun pq(linear: Float): Float {
        val m1 = 0.1593017578125; val m2 = 78.84375; val c1 = 0.8359375; val c2 = 18.8515625; val c3 = 18.6875
        val y = linear.toDouble().coerceIn(0.0, 1.0).pow(m1)
        return ((c1 + c2 * y) / (1 + c3 * y)).pow(m2).toFloat()
    }

    /** 8-bit sRGB code -> encoded half for the JXL buffer (SDR as-is, PQ at 203 nit white). */
    private fun codeTable(pqOut: Boolean) = ShortArray(256) { i ->
        val e = i / 255f
        val v = if (!pqOut) e else {
            val lin = if (e <= 0.04045f) e / 12.92f else ((e + 0.055f) / 1.055f).pow(2.4f)
            pq(lin * 203f / 10000f)
        }
        Half.toHalf(v)
    }

    /**
     * Upright RGBA half frame with border + text. Returns null when off; otherwise a buffer from
     * [allocate] and its size. Caller writes orientation 1.
     */
    fun applyHalfRgba(
        src: ByteBuffer, width: Int, height: Int, orientation: Int, pqOut: Boolean,
        prefs: Prefs, info: FrameInfo?, allocate: (Int) -> ByteBuffer
    ): Triple<ByteBuffer, Int, Int>? {
        if (!prefs.active || info == null) return null
        val dw = if (swaps(orientation)) height else width
        val dh = if (swaps(orientation)) width else height
        val l = layout(dw, dh, prefs, info)
        val ow = l.outW; val oh = l.outH; val ph = l.photo
        val out = allocate(Math.multiplyExact(ow * oh, 8)).order(ByteOrder.LITTLE_ENDIAN)
        val dst = out.asShortBuffer()
        val s = src.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val table = codeTable(pqOut)
        val one = Half.toHalf(1f)
        val bgR = table[Color.red(l.bg)]; val bgG = table[Color.green(l.bg)]; val bgB = table[Color.blue(l.bg)]

        // Text rows: rendered strip by strip (bounded memory), composited over bg / photo.
        val textRows = BooleanArray(oh)
        for (ln in l.lines) {
            val size = ln.spans.maxOf { it.paint.textSize }
            val y0 = (ln.baseline - size * 1.4f).toInt().coerceAtLeast(0)
            val y1 = (ln.baseline + size * 0.6f).toInt().coerceAtMost(oh)
            for (y in y0 until y1) textRows[y] = true
        }
        val stripH = 256
        var strip: Bitmap? = null
        var stripPx: IntArray? = null
        var stripY = -1

        val row = ShortArray(ow * 4)
        for (y in 0 until oh) {
            if (textRows[y] && (stripY < 0 || y >= stripY + stripH)) {
                stripY = y
                val bm = strip ?: Bitmap.createBitmap(ow, stripH, Bitmap.Config.ARGB_8888).also { strip = it }
                bm.eraseColor(Color.TRANSPARENT)
                val c = Canvas(bm); c.translate(0f, -y.toFloat()); l.drawText(c)
                val px = stripPx ?: IntArray(ow * stripH).also { stripPx = it }
                bm.getPixels(px, 0, ow, 0, 0, ow, stripH)
            }
            val inStrip = textRows[y] && stripY >= 0 && y < stripY + stripH
            val inPhotoRow = y >= ph.top && y < ph.bottom
            for (x in 0 until ow) {
                val o = x * 4
                if (inPhotoRow && x >= ph.left && x < ph.right) {
                    val si = srcIndex(orientation, x - ph.left, y - ph.top, width, height) * 4
                    row[o] = s.get(si); row[o + 1] = s.get(si + 1); row[o + 2] = s.get(si + 2)
                } else {
                    row[o] = bgR; row[o + 1] = bgG; row[o + 2] = bgB
                }
                row[o + 3] = one
                if (inStrip) {
                    val c = stripPx!![(y - stripY) * ow + x]
                    val a = (c ushr 24) / 255f
                    if (a > 0f) for (k in 0..2) {
                        val ch = when (k) { 0 -> Color.red(c); 1 -> Color.green(c); else -> Color.blue(c) }
                        val under = Half.toFloat(row[o + k]); val over = Half.toFloat(table[ch])
                        row[o + k] = Half.toHalf(under + (over - under) * a)
                    }
                }
            }
            dst.put(row)
        }
        strip?.recycle()
        out.rewind()
        return Triple(out, ow, oh)
    }
}
