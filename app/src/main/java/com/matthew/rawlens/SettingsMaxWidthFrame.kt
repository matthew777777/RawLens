// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.view.View
import android.widget.FrameLayout

/**
 * Centres its child at no more than [maxWidthDp] wide, so Settings reads as one
 * column on tablets and in landscape instead of rows stretched across the screen
 * (rawr uses the same 720 dp limit).
 */
internal class SettingsMaxWidthFrame(context: Context, maxWidthDp: Int = 720) : FrameLayout(context) {
    private val maxWidthPx = (maxWidthDp * resources.displayMetrics.density).toInt()

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
        val width = measuredWidth
        val childWidth = minOf(width, maxWidthPx)
        for (index in 0 until childCount) {
            val child = getChildAt(index)
            if (child.visibility == GONE) continue
            child.measure(MeasureSpec.makeMeasureSpec(childWidth, MeasureSpec.EXACTLY),
                MeasureSpec.makeMeasureSpec(measuredHeight, MeasureSpec.EXACTLY))
        }
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        for (index in 0 until childCount) {
            val child: View = getChildAt(index)
            if (child.visibility == GONE) continue
            val x = (width - child.measuredWidth) / 2
            child.layout(x, 0, x + child.measuredWidth, child.measuredHeight)
        }
    }
}
