// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.view.MotionEvent

/**
 * Watches activity touches, before any view, for the flick that pulls a panel over the capture
 * controls up or pushes it back down. A matched flick is used up: the views that saw its start
 * get a cancel, so nothing is pressed by a swipe.
 */
internal class PanelSwipe(
    private val distancePx: Float,
    /** Direction a touch starting here may flick: true = up, false = down, null = not from here. */
    private val from: (MotionEvent) -> Boolean?,
    private val onSwipe: () -> Unit,
) {
    private var downX = 0f
    private var downY = 0f
    private var up: Boolean? = null
    private var swallowing = false

    fun handle(event: MotionEvent, cancelViews: (MotionEvent) -> Unit): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                swallowing = false
                downX = event.x
                downY = event.y
                up = from(event)
            }
            MotionEvent.ACTION_POINTER_DOWN -> up = null
            MotionEvent.ACTION_MOVE -> up?.let {
                if (!LookPanelSwipe.matches(event.x - downX, event.y - downY, distancePx,
                        event.eventTime - event.downTime, it)) return@let
                up = null
                swallowing = true
                val cancel = MotionEvent.obtain(event).apply { action = MotionEvent.ACTION_CANCEL }
                cancelViews(cancel)
                cancel.recycle()
                onSwipe()
            }
        }
        val used = swallowing
        if (event.actionMasked == MotionEvent.ACTION_UP || event.actionMasked == MotionEvent.ACTION_CANCEL) {
            up = null
            swallowing = false
        }
        return used
    }
}
