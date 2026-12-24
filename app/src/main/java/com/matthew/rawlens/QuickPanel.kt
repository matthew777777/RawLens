// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.view.HapticFeedbackConstants
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator

// Quick controls: a panel above the capture controls in the style of the look panel. Text turns
// with the phone, tiles and tabs stay where they are.

private const val QUICK_SLIDE_DP = 12

internal fun MainActivity.wireQuickPanel() {
    for (tab in QuickTab.entries) findViewById<View>(tab.tab).pressable().setOnClickListener {
        if (photoQuickTab == tab) return@setOnClickListener
        it.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        photoQuickTab = tab
        layoutQuickControlRows()
    }
}

internal fun MainActivity.toggleQuickControls() {
    if (quickPanelOpen) hideQuickControls() else showQuickControls()
}

internal fun MainActivity.showQuickControls() {
    hideManualControl()
    quickPanelOpen = true
    updateQuickControls()
    findViewById<View>(R.id.quickButton).isSelected = true
    quickPanel.animate().cancel()
    // A panel caught while closing comes back from where it is.
    if (quickPanel.visibility != View.VISIBLE) {
        quickPanel.alpha = 0f
        quickPanel.translationY = dp(QUICK_SLIDE_DP).toFloat()
        quickPanel.visibility = View.VISIBLE
    }
    quickPanel.animate().alpha(1f).translationY(0f).setDuration(180L)
        .setInterpolator(DecelerateInterpolator(1.8f)).withEndAction(null).start()
    quickPanel.post { updateOverlayStack() }
    armQuickAutoHide()
}

internal fun MainActivity.hideQuickControls() {
    if (!quickPanelOpen) return
    quickPanelOpen = false
    disarmQuickAutoHide()
    findViewById<View>(R.id.quickButton).isSelected = false
    quickPanel.animate().cancel()
    quickPanel.animate().alpha(0f).translationY(dp(QUICK_SLIDE_DP).toFloat()).setDuration(120L)
        .setInterpolator(DecelerateInterpolator(1.8f))
        .withEndAction { if (!quickPanelOpen) quickPanel.visibility = View.GONE }.start()
    updateOverlayStack()
}

/** Turns every text of the panel with the phone. */
internal fun MainActivity.turnQuickPanel() {
    fun turn(view: View) {
        (view as? RotatingContent)?.contentRotation = controlRotationDegrees
        if (view is ViewGroup) for (i in 0 until view.childCount) turn(view.getChildAt(i))
    }
    turn(quickPanel)
    styleQuickTabs()
}

internal fun MainActivity.styleQuickTabs() {
    for (tab in QuickTab.entries) findViewById<LookText>(tab.tab)
        .stylePanelTab(tab == photoQuickTab, deviceOrientationDegreesForUi())
}
