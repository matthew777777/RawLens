// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF

/** Backdrop of both scopes: see-through dark plate with a hairline frame. */
internal class ScopePlate(private val density: Float) {
    /** Where the trace goes; valid after [draw]. */
    val plot = RectF()
    private val bounds = RectF()
    private val plotShape = Path()
    private val platePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = ScopeStyle.PLATE }
    private val framePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 0f
        color = ScopeStyle.FRAME
    }

    private val dashPaint = Paint(framePaint).apply {
        pathEffect = DashPathEffect(FloatArray(2) { ScopeStyle.DASH_DP * density }, 0f)
    }

    /** [levels]: dashed level lines (waveform) instead of thirds (histogram). */
    fun draw(canvas: Canvas, width: Float, height: Float, levels: Boolean) {
        bounds.set(0f, 0f, width, height)
        val radius = ScopeStyle.CORNER_DP * density
        canvas.drawRoundRect(bounds, radius, radius, platePaint)
        val inset = ScopeStyle.INSET_DP * density
        plot.set(inset, inset, maxOf(width - inset, inset), maxOf(height - inset, inset))
        // Same centre as the plate's corner, so the two curves run side by side.
        val inner = maxOf(radius - inset, 0f)
        plotShape.rewind()
        plotShape.addRoundRect(plot, inner, inner, Path.Direction.CW)
        canvas.drawPath(plotShape, framePaint)
        if (levels) for (quarter in 1..3) {
            val y = plot.top + plot.height() * quarter / 4f
            canvas.drawLine(plot.left, y, plot.right, y, dashPaint)
        } else for (third in 1..2) {
            val x = plot.left + plot.width() * third / 3f
            canvas.drawLine(x, plot.top, x, plot.bottom, framePaint)
        }
    }

    /** Keeps the trace inside the round corners; call after [draw], between save and restore. */
    fun clipToPlot(canvas: Canvas) {
        canvas.clipPath(plotShape)
    }
}
