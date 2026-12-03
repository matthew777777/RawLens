// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.Rect
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.SeekBar
import com.google.android.material.slider.Slider
import kotlin.math.abs

/**
 * Settings host with a swipe-back gesture: a quick right swipe from anywhere goes back
 * one step (sub-page → page → camera). A touch that starts on a slider or another
 * horizontal control belongs to that control and is never taken.
 */
internal class SettingsSwipeBackLayout(context: Context, private val onBack: () -> Unit) : FrameLayout(context) {
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val minDistance = 72f * resources.displayMetrics.density
    private var downX = 0f
    private var downY = 0f
    private var tracking = false
    private var taken = false

    override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = ev.x
                downY = ev.y
                taken = false
                tracking = !startsOnHorizontalControl(this, ev.rawX.toInt(), ev.rawY.toInt())
            }
            MotionEvent.ACTION_MOVE -> if (tracking && !taken) {
                val dx = ev.x - downX
                val dy = ev.y - downY
                if (abs(dy) > touchSlop && abs(dy) > abs(dx)) tracking = false // vertical scroll
                else if (dx > touchSlop && dx > abs(dy) * 2f) taken = true
            }
            MotionEvent.ACTION_POINTER_DOWN -> tracking = false
        }
        return taken
    }

    override fun onTouchEvent(ev: MotionEvent): Boolean {
        if (!taken) return ev.actionMasked == MotionEvent.ACTION_DOWN && tracking
        when (ev.actionMasked) {
            MotionEvent.ACTION_MOVE -> translationX = (ev.x - downX).coerceAtLeast(0f) * 0.35f
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                val dx = ev.x - downX
                val quick = ev.eventTime - ev.downTime < 600L
                animate().translationX(0f).setDuration(120L).start()
                taken = false
                tracking = false
                if (ev.actionMasked == MotionEvent.ACTION_UP && dx > minDistance && quick) {
                    performHapticFeedback(android.view.HapticFeedbackConstants.CLOCK_TICK)
                    onBack()
                }
            }
        }
        return true
    }

    private fun startsOnHorizontalControl(view: View, x: Int, y: Int): Boolean {
        if (!view.isShown) return false
        val bounds = Rect()
        val location = IntArray(2)
        view.getLocationOnScreen(location)
        bounds.set(location[0], location[1], location[0] + view.width, location[1] + view.height)
        if (!bounds.contains(x, y)) return false
        if (view is Slider || view is SeekBar || view is HorizontalScrollView) return true
        if (view is ViewGroup) for (i in 0 until view.childCount) {
            if (startsOnHorizontalControl(view.getChildAt(i), x, y)) return true
        }
        return false
    }
}
