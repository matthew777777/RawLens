// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.os.Build
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets

/**
 * Lets the window turn with the phone while Settings covers the camera, so its pages, dialogs,
 * menus and the keyboard are all upright. The camera screen itself stays portrait: it keeps its
 * size and place underneath (no surface is resized), hidden while the window lies on its side.
 */
internal class SettingsTurn(private val activity: MainActivity) {
    private data class Size(val orientation: Int, val width: Int, val height: Int)

    /** Window the camera screen was built for, and the window now. */
    private var home: Size? = null
    private var now: Size? = null
    private var open = false
    private var frozen: View? = null
    private val giveUp = Runnable { if (!open && now != home && !activity.isFinishing && !activity.isDestroyed) activity.recreate() }

    private fun size(config: Configuration) = Size(config.orientation, config.screenWidthDp, config.screenHeightDp)

    /** The activity's real configuration, before [StableUiScale] rescales it. */
    fun created(config: Configuration) {
        home = size(config)
        now = home
    }

    fun settingsOpened() {
        activity.window.decorView.removeCallbacks(giveUp)
        open = true
        freeze()
        activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_SENSOR
    }

    fun settingsClosed() {
        if (!open) return
        open = false
        activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        if (now == home) release()
        // Large screens may ignore the request: build the camera screen for the window as it is.
        else activity.window.decorView.postDelayed(giveUp, GIVE_UP_MS)
    }

    fun configurationChanged(config: Configuration) {
        now = size(config)
        when {
            open -> frozen?.alpha = if (now?.orientation == home?.orientation) 1f else 0f
            now == home -> {
                activity.window.decorView.removeCallbacks(giveUp)
                release()
            }
            // On the way back from Settings: giveUp decides.
            frozen != null -> Unit
            // As without configChanges in the manifest.
            else -> activity.recreate()
        }
    }

    private fun freeze() {
        if (frozen != null) return
        val root = activity.findViewById<ViewGroup>(android.R.id.content).getChildAt(0) ?: return
        if (root.width == 0 || root.height == 0) return
        frozen = root
        root.layoutParams = root.layoutParams.apply { width = root.width; height = root.height }
        // The camera hole moves with the window; the top bar must not follow it.
        root.setOnApplyWindowInsetsListener { _, insets -> consumed(insets) }
    }

    private fun release() {
        val root = frozen ?: return
        frozen = null
        root.setOnApplyWindowInsetsListener(null)
        root.layoutParams = root.layoutParams.apply {
            width = ViewGroup.LayoutParams.MATCH_PARENT
            height = ViewGroup.LayoutParams.MATCH_PARENT
        }
        root.alpha = 1f
        root.requestApplyInsets()
    }

    @Suppress("DEPRECATION")
    private fun consumed(insets: WindowInsets): WindowInsets =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) WindowInsets.CONSUMED
        else insets.consumeSystemWindowInsets().consumeStableInsets().consumeDisplayCutout()

    private companion object {
        const val GIVE_UP_MS = 1_500L
    }
}
