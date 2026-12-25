// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Space
import kotlin.math.roundToInt

/**
 * Layout for square and squat screens (Unihertz Titan, unfolded foldables, tablets on their
 * side). Bars above and below a 3:4 picture leave it a stamp there, so the picture takes the
 * whole height and the controls stand beside it in a rail under the right thumb.
 *
 * Decided from the screen's shape alone, not a device list. Pure math, unit-tested.
 */
internal object SquareLayout {
    /** Two 48 dp targets side by side plus edges. */
    const val MIN_RAIL_DP = 120
    const val MAX_RAIL_DP = 176
    /** What the rail's rows need, stacked. */
    const val MIN_HEIGHT_DP = 488
    /** Typical top bar + bottom panel of the normal layout. */
    private const val STACKED_CHROME_DP = 60 + 280
    /** The rail must make the picture clearly larger to be worth another layout. */
    private const val MIN_GAIN = 1.25f

    data class Plan(val railPx: Int, val pictureAreaPx: Int)

    /** The rail layout for this screen, or null for the normal one. */
    fun plan(rootW: Int, rootH: Int, density: Float): Plan? {
        if (rootW <= 0 || rootH < MIN_HEIGHT_DP * density) return null
        val minRail = (MIN_RAIL_DP * density).roundToInt()
        val beside = minOf(rootW - minRail, rootH * 3 / 4)
        if (beside <= 0) return null
        val freeH = (rootH - STACKED_CHROME_DP * density).coerceAtLeast(0f)
        val stacked = minOf(rootW.toFloat(), freeH * 3f / 4f)
        // Same shape, so areas compare as the squares of the widths.
        if (beside.toFloat() * beside < MIN_GAIN * stacked * stacked) return null
        val rail = (rootW - beside).coerceIn(minRail, (MAX_RAIL_DP * density).roundToInt())
        return Plan(rail, rootW - rail)
    }

    /** Largest picture in [areaW] x [areaH], as width to height. */
    fun picture(areaW: Int, areaH: Int, wide: Boolean): Pair<Int, Int> {
        val long = if (wide) 16 else 4
        val short = if (wide) 9 else 3
        val w = minOf(areaW, areaH * short / long)
        return w to minOf(areaH, (w * long + short - 1) / short)
    }
}

/** Height the controls take from the bottom of the picture area; 0 with the side rail. */
internal fun MainActivity.bottomChromePx(): Int =
    if (squareRailPx > 0) 0 else findViewById<View>(R.id.controlPanel).height

/** Moves the controls into the rail, once per activity (a new screen shape recreates it). */
internal fun MainActivity.buildSquareRail(panel: LinearLayout, plan: SquareLayout.Plan) {
    if (squareRailPx == plan.railPx) return
    val first = squareRailPx == 0
    squareRailPx = plan.railPx
    panel.minimumHeight = 0
    panel.layoutParams = FrameLayout.LayoutParams(plan.railPx, ViewGroup.LayoutParams.MATCH_PARENT, Gravity.RIGHT)
    findViewById<View>(R.id.topBar).let { bar ->
        bar.layoutParams = (bar.layoutParams as FrameLayout.LayoutParams).apply {
            width = plan.pictureAreaPx
            gravity = Gravity.TOP or Gravity.LEFT
        }
    }
    findViewById<View>(R.id.videoToolRail).let { rail ->
        rail.layoutParams = (rail.layoutParams as FrameLayout.LayoutParams).apply {
            width = plan.pictureAreaPx
            gravity = Gravity.TOP or Gravity.LEFT
        }
    }
    if (!first) return

    val match = ViewGroup.LayoutParams.MATCH_PARENT
    val wrap = ViewGroup.LayoutParams.WRAP_CONTENT
    fun detach(view: View): View { (view.parent as? ViewGroup)?.removeView(view); return view }
    fun row() = LinearLayout(this).apply { gravity = Gravity.CENTER; clipChildren = false }
    fun spring() = Space(this).apply { layoutParams = LinearLayout.LayoutParams(match, 0, 1f) }
    val lens = findViewById<View>(R.id.captureInfoRow)
    val exposure = findViewById<LinearLayout>(R.id.exposureControls)
    val captureRow = findViewById<View>(R.id.capturePanel)
    val modes = findViewById<LinearLayout>(R.id.modeSwitcher)

    // ISO | SS, WB | AF, EV | quick controls.
    val cells = listOf(R.id.isoControl, R.id.shutterControl, R.id.wbControl, R.id.focusControl,
        R.id.evControl, R.id.quickButton).map { detach(findViewById(it)) }
    exposure.orientation = LinearLayout.VERTICAL
    for (pair in cells.chunked(2)) exposure.addView(row().apply {
        for (cell in pair) addView(cell, LinearLayout.LayoutParams(0, match, 1f))
    }, LinearLayout.LayoutParams(match, dp(44)))

    // The old capture row stays attached but hidden: its leftovers keep their wiring.
    val gallery = row().apply {
        // Not the new row's own findViewById: it is still empty.
        val slot = detach(this@buildSquareRail.findViewById(R.id.captureGallerySlot))
        slot.findViewById<View>(R.id.galleryThumb).layoutParams = FrameLayout.LayoutParams(dp(48), dp(48), Gravity.CENTER)
        addView(slot, LinearLayout.LayoutParams(dp(48), dp(48)))
        addView(detach(this@buildSquareRail.findViewById(R.id.lkrResChip)), LinearLayout.LayoutParams(dp(48), dp(48)).apply { marginStart = dp(8) })
    }
    val shutter = findViewById<View>(R.id.shutter).parent as View
    val shutterSize = resources.getDimensionPixelSize(R.dimen.shutter_ring_size)
    detach(shutter)
    detach(modeButton)
    modeButton.translationX = 0f
    captureRow.visibility = View.GONE

    modes.layoutParams = LinearLayout.LayoutParams(match, dp(44)).apply { topMargin = dp(4) }
    for (i in 0 until modes.childCount) modes.getChildAt(i).layoutParams = LinearLayout.LayoutParams(0, match, 1f)
    findViewById<View>(R.id.lensScroll).layoutParams = LinearLayout.LayoutParams(0, wrap, 1f)
    lens.setPadding(0, 0, 0, dp(4))
    lens.minimumHeight = 0

    panel.removeAllViews()
    panel.gravity = Gravity.CENTER_HORIZONTAL
    panel.setPadding(dp(6), dp(6), dp(6), dp(6))
    panel.addView(lens)
    panel.addView(exposure)
    panel.addView(spring())
    panel.addView(gallery, LinearLayout.LayoutParams(match, dp(48)))
    panel.addView(spring())
    panel.addView(shutter, LinearLayout.LayoutParams(shutterSize, shutterSize))
    panel.addView(spring())
    panel.addView(modeButton, LinearLayout.LayoutParams(wrap, wrap))
    panel.addView(spring())
    panel.addView(modes)
    panel.addView(captureRow)
    // The top bar lies on the picture here: shade it instead of covering it.
    val bar = findViewById<View>(R.id.topBar)
    val shade = android.graphics.drawable.GradientDrawable(
        android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xB3000000.toInt(), 0x40000000))
    val side = android.graphics.drawable.ColorDrawable(getColor(R.color.surface))
    val blur = chromeBlur
    bar.background = if (blur == null) shade else ChromeBlurDrawable(blur, bar, shade)
    panel.background = if (blur == null) side else ChromeBlurDrawable(blur, panel, side, line = Gravity.LEFT)
}
