// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/** Live RGB waveform of the sensor mosaic: horizontal position follows the frame columns,
 * vertical position is level (black bottom, white top). Linear RAW matches the DNG, the
 * display-curved variant predicts the developed JPEG and follows the capture format. Drawn like
 * RawTherapee's: fine threads of pure colour over dashed level lines, see [ScopeStyle].
 * Tapping is handled by the host. */
class WaveformView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    private var columns = ScopeSampler.WAVE_COLUMNS
    private var levels = ScopeSampler.WAVE_LEVELS
    private val density = Array(3) { IntArray(columns * levels) }
    private var raster = createRaster()
    private var pixels = IntArray(raster.width * raster.height)
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val plate = ScopePlate(resources.displayMetrics.density)

    private var agxSelected = false

    /** Source selection follows the capture format; stale queued frames are rejected. */
    fun setAgxApplied(agx: Boolean) {
        if (agxSelected == agx) return
        agxSelected = agx
        density.forEach { it.fill(0) }
        raster.eraseColor(Color.TRANSPARENT)
        invalidate()
    }

    fun update(waveform: RgbWaveform) {
        if (waveform.agxApplied != agxSelected) return
        if (waveform.columns != columns || waveform.levels != levels) {
            columns = waveform.columns
            levels = waveform.levels
            raster = createRaster()
            pixels = IntArray(raster.width * raster.height)
        }
        density[RED] = waveform.red.copyOf()
        density[GREEN] = waveform.green.copyOf()
        density[BLUE] = waveform.blue.copyOf()
        composeRaster()
        invalidate()
    }

    private fun composeRaster() {
        ScopeStyle.paintWaveform(density, columns, levels, pixels)
        raster.setPixels(pixels, 0, raster.width, 0, 0, raster.width, raster.height)
    }

    private fun createRaster(): Bitmap = Bitmap.createBitmap(
        columns, levels, Bitmap.Config.ARGB_8888
    )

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
        plate.draw(canvas, width.toFloat(), height.toFloat(), levels = true)
        canvas.save()
        plate.clipToPlot(canvas)
        canvas.drawBitmap(raster, null, plate.plot, bitmapPaint)
        canvas.restore()
    }

    private companion object {
        const val RED = 0
        const val GREEN = 1
        const val BLUE = 2
    }
}
