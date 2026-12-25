// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.view.MotionEvent

/**
 * Watches activity touches, before any view, for the flick that pulls a panel over the capture
 * controls up or pushes it back down. After [claimPx] the touch belongs to the swipe: the views
 * that saw its start get a cancel, so nothing is pressed even when the finger stops too early.
 */
internal class PanelSwipe(
    private val distancePx: Float,
    private val claimPx: Float,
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
                fun moved(distance: Float) = LookPanelSwipe.matches(event.x - downX, event.y - downY,
                    distance, event.eventTime - event.downTime, it)
                if (!swallowing && moved(claimPx)) {
                    swallowing = true
                    val cancel = MotionEvent.obtain(event).apply { action = MotionEvent.ACTION_CANCEL }
                    cancelViews(cancel)
                    cancel.recycle()
                }
                if (moved(distancePx)) {
                    up = null
                    onSwipe()
                }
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
