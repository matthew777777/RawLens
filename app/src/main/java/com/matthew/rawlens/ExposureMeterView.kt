// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Leica M11-style light meter: ◄ −3 … 0 … +3 ► scale with a gold index.
 * [deviationEv] is how far the metered RAW level sits from middle grey;
 * the end arrow lights up past ±3 EV (red when highlights clip).
 */
class ExposureMeterView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {
    /** Null = no reading yet: scale only, no index. */
    var deviationEv: Float? = null
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    var clipped = false
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    private val density = resources.displayMetrics.density
    private val tick = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = context.getColor(R.color.text_secondary)
        strokeWidth = density
        strokeCap = Paint.Cap.ROUND
    }
    private val index = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = context.getColor(R.color.accent)
        strokeWidth = 2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val arrow = Paint(Paint.ANTI_ALIAS_FLAG)
    private val path = Path()

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        setMeasuredDimension(
            resolveSize((92 * density).roundToInt(), widthMeasureSpec),
            resolveSize((16 * density).roundToInt(), heightMeasureSpec))
    }

    override fun onDraw(canvas: Canvas) {
        val h = height.toFloat()
        val cy = h / 2f
        val arrowW = 5f * density
        val left = arrowW + 4f * density
        val right = width - arrowW - 4f * density
        val step = (right - left) / 18f // thirds of a stop over ±3 EV
        for (i in 0..18) {
            val x = left + i * step
            val major = i % 3 == 0
            val half = if (i == 9) 4.5f * density else if (major) 3.5f * density else 2f * density
            tick.alpha = if (major) 255 else 150
            canvas.drawLine(x, cy - half, x, cy + half, tick)
        }
        val ev = deviationEv
        val under = ev != null && ev < -3f
        val over = clipped || (ev != null && ev > 3f)
        drawArrow(canvas, arrowW, cy, pointLeft = true, lit = under, danger = false)
        drawArrow(canvas, width - arrowW, cy, pointLeft = false, lit = over, danger = clipped)
        if (ev != null && abs(ev) <= 3f) {
            val x = left + (ev.coerceIn(-3f, 3f) + 3f) / 6f * (right - left)
            canvas.drawLine(x, 1.5f * density, x, h - 1.5f * density, index)
        }
    }

    private fun drawArrow(canvas: Canvas, tipX: Float, cy: Float, pointLeft: Boolean, lit: Boolean, danger: Boolean) {
        val w = 5f * density
        val half = 3.5f * density
        path.rewind()
        if (pointLeft) {
            path.moveTo(tipX - w, cy); path.lineTo(tipX, cy - half); path.lineTo(tipX, cy + half)
        } else {
            path.moveTo(tipX + w, cy); path.lineTo(tipX, cy - half); path.lineTo(tipX, cy + half)
        }
        path.close()
        arrow.color = context.getColor(when {
            danger -> R.color.danger
            lit -> R.color.accent
            else -> R.color.text_muted
        })
        arrow.alpha = if (lit || danger) 255 else 110
        canvas.drawPath(path, arrow)
    }

    companion object {
        /** 18 % grey sits log2(1/0.18) ≈ 2.47 EV under RAW white. */
        const val MIDDLE_GREY_BELOW_WHITE_EV = 2.47f
    }
}
