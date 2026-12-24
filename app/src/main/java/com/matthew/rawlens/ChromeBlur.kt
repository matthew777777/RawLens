// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.AttributeSet
import android.view.PixelCopy
import android.view.SurfaceView
import android.view.View

/**
 * Optional live blur behind the top bar, the capture controls and the quick panel
 * (Settings, General, Viewfinder). One small copy of whichever preview surface is showing is
 * blurred on a worker and shared by every bar, so it works the same with the ISP, RAW GPU
 * and BGU viewfinders and adds nothing to their render passes.
 *
 * Off during a take: the recording keeps the whole GPU, and the bars turn solid.
 */
internal class ChromeBlur(
    private val root: View,
    private val picture: View,
    private val source: () -> SurfaceView?,
    private val blocked: () -> Boolean,
    private val onActiveChanged: (Boolean) -> Unit,
) {
    private val main = Handler(Looper.getMainLooper())
    private var thread: HandlerThread? = null
    private var worker: Handler? = null
    private var enabled = false
    private var resumed = false
    private var generation = 0
    private var failures = 0
    private val targets = ArrayList<View>()

    // Owned by the one copy in flight.
    private var grab: Bitmap? = null
    private var pixels = IntArray(0)
    private var scratch = IntArray(0)
    private val ring = arrayOfNulls<Bitmap>(3)
    private var ringAt = 0

    /** Newest blurred picture; null = draw the solid bars. */
    var frame: Bitmap? = null
        private set

    private val tick = Runnable { request() }

    fun addTarget(view: View) { targets += view }

    fun setEnabled(value: Boolean) { enabled = value; update() }
    fun setResumed(value: Boolean) { resumed = value; update() }

    private fun update() {
        generation++
        main.removeCallbacks(tick)
        if (enabled && resumed) {
            if (thread == null) {
                thread = HandlerThread("ChromeBlur", android.os.Process.THREAD_PRIORITY_DEFAULT).also { it.start() }
                worker = Handler(thread!!.looper)
            }
            failures = 0
            main.post(tick)
        } else {
            thread?.quitSafely()
            thread = null
            worker = null
            // A copy still in flight keeps the old buffers; the next start makes new ones.
            grab = null
            pixels = IntArray(0)
            scratch = IntArray(0)
            ring.fill(null)
            show(null)
        }
    }

    private fun request() {
        val handler = worker ?: return
        val view = if (blocked()) null else source()
        if (view == null || picture.width <= 0 || picture.height <= 0) {
            show(null)
            main.postDelayed(tick, IDLE_MS)
            return
        }
        val w = (picture.width / SCALE).coerceIn(8, MAX_EDGE)
        val h = (w.toLong() * picture.height / picture.width).toInt().coerceIn(8, MAX_EDGE * 2)
        val into = grab?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { grab = it }
        if (pixels.size != w * h) { pixels = IntArray(w * h); scratch = IntArray(w * h) }
        val px = pixels
        val tmp = scratch
        ringAt = (ringAt + 1) % ring.size
        val out = ring[ringAt]?.takeIf { it.width == w && it.height == h }
            ?: Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).also { ring[ringAt] = it }
        val sigma = SIGMA_DP * root.resources.displayMetrics.density * w / picture.width
        val run = generation
        try {
            PixelCopy.request(view, into, { result ->
                val ok = result == PixelCopy.SUCCESS
                if (ok) {
                    into.getPixels(px, 0, w, 0, 0, w, h)
                    ChromeBlurMath.blurAndScrim(px, tmp, w, h, ChromeBlurMath.boxRadius(sigma))
                    out.setPixels(px, 0, w, 0, 0, w, h)
                }
                main.post { if (run == generation) finish(if (ok) out else null) }
            }, handler)
        } catch (_: IllegalArgumentException) {
            finish(null)   // The surface went away between the check and the copy.
        }
    }

    private fun finish(result: Bitmap?) {
        if (result != null) {
            failures = 0
            if (!blocked()) show(result)
        } else if (++failures >= MAX_FAILURES) show(null)
        main.postDelayed(tick, if (result != null) INTERVAL_MS else IDLE_MS)
    }

    private fun show(next: Bitmap?) {
        val changed = (frame == null) != (next == null)
        if (next == null && !changed) return
        frame = next
        if (changed) onActiveChanged(next != null)
        for (view in targets) if (view.isShown) view.invalidate()
    }

    private val rootAt = IntArray(2)
    private val viewAt = IntArray(2)
    private val matrix = Matrix()

    /** Points [paint] at the part of the picture that [area] of [view] shows. False without a frame. */
    fun prepare(paint: Paint, view: View, area: RectF): Boolean {
        val image = frame ?: return false
        root.getLocationInWindow(rootAt)
        view.getLocationInWindow(viewAt)
        val x = (viewAt[0] - rootAt[0]).toFloat()
        val y = (viewAt[1] - rootAt[1]).toFloat()
        val (dx, dy) = ChromeBlurMath.shift(
            ChromeBlurMath.Box(x + area.left, y + area.top, x + area.right, y + area.bottom),
            ChromeBlurMath.Box(picture.left.toFloat(), picture.top.toFloat(), picture.right.toFloat(), picture.bottom.toFloat()),
            root.width.toFloat(), root.height.toFloat())
        matrix.setScale(picture.width.toFloat() / image.width, picture.height.toFloat() / image.height)
        matrix.postTranslate(picture.left - dx - x, picture.top - dy - y)
        paint.shader = BitmapShader(image, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP).apply { setLocalMatrix(matrix) }
        return true
    }

    private companion object {
        const val SCALE = 8
        const val MAX_EDGE = 192
        /** PhotonCamera's two passes over a 32 dp kernel blur by about this much. */
        const val SIGMA_DP = 24f
        /** Every new blur redraws the whole window: 10 a second is enough for a picture this soft. */
        const val INTERVAL_MS = 100L
        const val IDLE_MS = 250L
        const val MAX_FAILURES = 4
    }
}

/** Bar background: the live blur, or [solid] while there is none. */
internal class ChromeBlurDrawable(
    private val blur: ChromeBlur,
    private val view: View,
    private val solid: Drawable,
    private val radius: Float = 0f,
    /** Hairline: 0 none, or the picture-facing side as a [android.view.Gravity] edge; -1 all round. */
    private val line: Int = 0,
) : Drawable() {
    private val density = view.resources.displayMetrics.density
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = density
        color = 0x26FFFFFF
    }
    private val area = RectF()

    override fun onBoundsChange(bounds: Rect) { solid.bounds = bounds }

    // The view takes its padding from the background: without this the wrapped plate loses
    // its inner margins and the quick tiles run into its edges.
    override fun getPadding(padding: Rect) = solid.getPadding(padding)

    override fun draw(canvas: Canvas) {
        area.set(bounds)
        if (!blur.prepare(fill, view, area)) {
            fill.shader = null
            solid.draw(canvas)
            return
        }
        canvas.drawRoundRect(area, radius, radius, fill)
        val half = stroke.strokeWidth / 2f
        when (line) {
            -1 -> { area.inset(half, half); canvas.drawRoundRect(area, radius, radius, stroke) }
            android.view.Gravity.TOP -> canvas.drawLine(area.left, area.top + half, area.right, area.top + half, stroke)
            android.view.Gravity.BOTTOM -> canvas.drawLine(area.left, area.bottom - half, area.right, area.bottom - half, stroke)
            android.view.Gravity.LEFT -> canvas.drawLine(area.left + half, area.top, area.left + half, area.bottom, stroke)
        }
    }

    override fun setAlpha(alpha: Int) { fill.alpha = alpha; solid.alpha = alpha }
    override fun setColorFilter(filter: ColorFilter?) { fill.colorFilter = filter; solid.colorFilter = filter }
    @Deprecated("Deprecated in Java")
    override fun getOpacity() = PixelFormat.TRANSLUCENT
}

/** Blur in the empty areas left and right of a picture narrower than the screen (16:9). */
class ChromeGutterView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    internal var blur: ChromeBlur? = null
    internal var picture: View? = null
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val area = RectF()

    override fun onDraw(canvas: Canvas) {
        val blur = blur ?: return
        val box = picture ?: return
        area.set(0f, box.top.toFloat(), box.left.toFloat(), box.bottom.toFloat())
        if (!area.isEmpty && blur.prepare(paint, this, area)) canvas.drawRect(area, paint)
        area.set(box.right.toFloat(), box.top.toFloat(), width.toFloat(), box.bottom.toFloat())
        if (!area.isEmpty && blur.prepare(paint, this, area)) canvas.drawRect(area, paint)
    }
}

internal const val KEY_CHROME_BLUR = "chrome_blur"

internal fun MainActivity.chromeBlurEnabled() = lensPreferences().getBoolean(KEY_CHROME_BLUR, false)

internal fun MainActivity.setChromeBlur(enabled: Boolean) {
    lensPreferences().edit().putBoolean(KEY_CHROME_BLUR, enabled).apply()
    chromeBlur?.setEnabled(enabled)
}

/** Builds the blur and gives the bars their switchable backgrounds. [source] = the surface on show. */
internal fun MainActivity.bindChromeBlur(source: () -> SurfaceView?) {
    val panel = findViewById<View>(R.id.controlPanel)
    val bar = findViewById<View>(R.id.topBar)
    val picture = findViewById<View>(R.id.viewfinder)
    val gutters = findViewById<ChromeGutterView>(R.id.chromeGutters)
    val exposure = findViewById<View>(R.id.exposureControls)
    val blur = ChromeBlur(panel.parent as View, picture, source,
        blocked = { videoRecording || recordingTools.isPreviewSleeping },
        // The exposure strip lets the blur through; it is solid on solid bars.
        onActiveChanged = { on -> exposure.background?.mutate()?.alpha = if (on) 128 else 255 })
    chromeBlur = blur
    gutters.blur = blur
    gutters.picture = picture
    fun back(view: View, radius: Float, line: Int) {
        view.background = ChromeBlurDrawable(blur, view, view.background, radius, line)
        blur.addTarget(view)
    }
    back(bar, 0f, android.view.Gravity.BOTTOM)
    back(panel, 0f, android.view.Gravity.TOP)
    back(quickPanel, dp(20).toFloat(), -1)
    blur.addTarget(gutters)
    blur.setEnabled(chromeBlurEnabled())
}
