// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.util.AttributeSet
import android.view.View
import kotlin.math.sqrt

/** Live RGB histogram of the sensor mosaic: linear RAW matches the DNG, the display-curved
 * variant predicts the developed JPEG and follows the capture format. Drawn as solid
 * smooth channel shapes that add up to white, with a dot at the bright end when highlights
 * clip, see [ScopeStyle]. The vertical scale is soft (square root; long-press: linear).
 * Tapping is handled by the host. */
class HistogramView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    private val bins = Array(3) { IntArray(ScopeSampler.BINS) }
    private val curves = Array(3) { FloatArray(ScopeSampler.BINS) }
    private val clipped = BooleanArray(3)
    private val fillPath = Path()
    private val plate = ScopePlate(resources.displayMetrics.density)
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        xfermode = PorterDuffXfermode(PorterDuff.Mode.ADD)
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var agxSelected = false

    /** Square-root vertical scale (default): small areas stay visible; long-press for linear. */
    var softScale = true
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    /** Source selection follows the capture format; stale queued frames are rejected. */
    fun setAgxApplied(agx: Boolean) {
        if (agxSelected == agx) return
        agxSelected = agx
        bins.forEach { it.fill(0) }
        curves.forEach { it.fill(0f) }
        clipped.fill(false)
        invalidate()
    }

    fun update(histogram: RgbHistogram) {
        if (histogram.agxApplied != agxSelected) return
        bins[RED] = histogram.red.copyOf()
        bins[GREEN] = histogram.green.copyOf()
        bins[BLUE] = histogram.blue.copyOf()
        for (channel in 0..2) {
            if (curves[channel].size != bins[channel].size) curves[channel] = FloatArray(bins[channel].size)
            ScopeStyle.histogramCurve(bins[channel], curves[channel])
            clipped[channel] = ScopeStyle.isClipped(bins[channel])
        }
        invalidate()
    }

    // Sized to the bottom-left thirds cell (wrap_content in the layout hands
    // the root width down as AT_MOST), so the scope never covers a grid line.
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val parentWidth = MeasureSpec.getSize(widthMeasureSpec)
        val marginStart = (layoutParams as? android.view.ViewGroup.MarginLayoutParams)?.marginStart ?: 0
        val w = ScopeStyle.slotWidthPx(parentWidth, marginStart, resources.displayMetrics.density)
        setMeasuredDimension(w, (w * ScopeStyle.ASPECT).toInt())
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (width <= 0 || height <= 0) return
        plate.draw(canvas, width.toFloat(), height.toFloat(), levels = false)
        val plot = plate.plot
        var peak = 0f
        for (curve in curves) for (value in curve) peak = maxOf(peak, value)
        if (peak <= 0f) return
        // Added up in a layer of their own, so the picture behind cannot tint the colours.
        canvas.save()
        plate.clipToPlot(canvas)
        canvas.saveLayer(plot, null)
        for (channel in 0..2) {
            val curve = curves[channel]
            fillPath.rewind()
            fillPath.moveTo(plot.left, plot.bottom)
            for (bin in curve.indices) {
                val level = (curve[bin] / peak).let { if (softScale) sqrt(it) else it }
                fillPath.lineTo(
                    plot.left + plot.width() * bin / (curve.size - 1),
                    plot.bottom - level * plot.height()
                )
            }
            fillPath.lineTo(plot.right, plot.bottom)
            fillPath.close()
            fillPaint.color = ScopeStyle.PRIMARIES[channel]
            canvas.drawPath(fillPath, fillPaint)
        }
        canvas.restore()
        canvas.restore()
        if (clipped.any { it }) {
            val density = resources.displayMetrics.density
            val radius = ScopeStyle.CLIP_DOT_DP * density / 2f
            dotPaint.color = ScopeStyle.mix(clipped)
            canvas.drawCircle(plot.right - 3f * radius, plot.top + 3f * radius, radius, dotPaint)
        }
    }

    private companion object {
        const val RED = 0
        const val GREEN = 1
        const val BLUE = 2
    }
}
