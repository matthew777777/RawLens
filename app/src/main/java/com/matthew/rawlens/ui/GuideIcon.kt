// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.drawable.Drawable

/**
 * A small 3:4 frame with [guide] in it (null = empty frame), as the picture shows it with the phone
 * at [degrees].
 */
internal class GuideIcon(private val guide: CompositionGuide?, private val degrees: Int, density: Float) : Drawable() {
    private val sideways = degrees % 180 == 90
    private val tall = (if (sideways) 26f else 20f) * density
    private val wide = tall * 0.75f
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = density
    }

    override fun getIntrinsicWidth() = (if (sideways) tall else wide).toInt()
    override fun getIntrinsicHeight() = (if (sideways) wide else tall).toInt()

    override fun draw(canvas: Canvas) {
        canvas.save()
        canvas.translate(bounds.exactCenterX(), bounds.exactCenterY())
        // The guide lies on the portrait screen; the strip is turned by -degrees over it.
        canvas.rotate(degrees.toFloat())
        canvas.translate(-wide / 2f, -tall / 2f)
        canvas.clipRect(0f, 0f, wide, tall)
        val alpha = line.alpha
        guide?.polylines(wide, tall)?.forEach { points ->
            for (i in 0..points.size - 4 step 2) canvas.drawLine(points[i], points[i + 1], points[i + 2], points[i + 3], line)
        }
        line.alpha = alpha / 2
        canvas.drawRect(0f, 0f, wide, tall, line)
        line.alpha = alpha
        canvas.restore()
    }

    override fun setTint(tintColor: Int) { line.color = tintColor; invalidateSelf() }
    override fun setAlpha(alpha: Int) { line.alpha = alpha; invalidateSelf() }
    override fun setColorFilter(filter: ColorFilter?) { line.colorFilter = filter }
    @Deprecated("Deprecated in Java") override fun getOpacity() = PixelFormat.TRANSLUCENT
}
