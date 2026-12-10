// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.TextView

/**
 * The viewfinder's top stack: one info pill ("LK-R • JPEG • 50 MP • 4:3") with the
 * status pill under it. It sits on the user's top edge of the viewfinder and
 * turns with the phone, so in landscape it runs along the short side the user
 * reads as "top", like rawr's info capsule.
 *
 * The old top-bar labels (format badge, feature tags, sensor and DNG info) are
 * still written by their owners; they are hidden and the pill mirrors them.
 */
internal fun MainActivity.bindTopInfoStack() {
    val stack = findViewById<View>(R.id.vfTopStack) ?: return
    val pill = findViewById<TextView>(R.id.infoPill)
    findViewById<View>(R.id.captureHeaderMetadataRow)?.visibility = View.GONE
    val watcher = object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
        override fun afterTextChanged(s: Editable?) = refreshInfoPill()
    }
    listOf(R.id.rawBadge, R.id.featureTags, R.id.sensorInfo, R.id.dngInfo).forEach {
        findViewById<TextView>(it)?.addTextChangedListener(watcher)
    }
    // Tapping the pill does what tapping the old badge did: switch capture format.
    pill.setOnClickListener { findViewById<View>(R.id.rawStatusGroup)?.performClick() }
    pill.setOnLongClickListener { toggleDevelopedFormat(it); true }
    val relayout = View.OnLayoutChangeListener { _, l, t, r, b, ol, ot, or_, ob ->
        if (l != ol || t != ot || r != or_ || b != ob) stack.post { placeTopInfoStack() }
    }
    // The stack's own size never enters the placement (placeTopInfoStack), so pill text / width
    // changes need no re-placement; only the viewfinder box and the top bar move the anchor.
    findViewById<View>(R.id.viewfinder)?.addOnLayoutChangeListener(relayout)
    findViewById<View>(R.id.topBar)?.addOnLayoutChangeListener(relayout)
    refreshInfoPill()
}

internal fun MainActivity.refreshInfoPill() {
    val pill = findViewById<TextView>(R.id.infoPill) ?: return
    fun text(id: Int) = findViewById<TextView>(id)?.text?.toString().orEmpty()
    val parts = buildList {
        val tags = text(R.id.featureTags)
        if (tags.isNotBlank()) addAll(tags.split(" · "))
        addAll(text(R.id.rawBadge).split(" · ", " • "))
        add(text(R.id.sensorInfo))
        add(text(R.id.dngInfo).removePrefix("· "))
    }.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
    val shown = parts.joinToString(" • ")
    if (pill.text.toString() != shown) pill.text = shown
    // Top bar (portrait): one line per group like the old labels, not one " • " run cut off
    // after two lines ("LK-R • ETTR • JPEG • 546…", user 2026-12-09).
    fun group(vararg ids: Int) = ids.flatMap { text(it).removePrefix("· ").split(" · ", " • ") }
        .map { it.trim() }.filter { it.isNotEmpty() }.distinct().joinToString(" • ")
    val barLines = listOf(group(R.id.featureTags), group(R.id.rawBadge), group(R.id.sensorInfo, R.id.dngInfo))
        .filter { it.isNotEmpty() }.joinToString("\n")
    findViewById<TextView>(R.id.topInfoText)?.let { if (it.text.toString() != barLines) it.text = barLines }
    placeTopInfoStack()
    pill.contentDescription = "$shown. Tap to change capture format, hold to switch JPEG and JXL"
}

/**
 * Seats the stack on the user's top edge of the viewfinder for [deviceOrientationDegreesForUi].
 *
 * Nothing here reads the stack's own size, so the pills never move when their text, width or
 * visibility changes (status messages, merge dots, ZSL, zoom labels): the stack gets a fixed
 * width W (the length of the edge it sits on) and centres its children itself; its pivot is
 * its top centre (W / 2, 0), and that point is pinned to the anchor on the edge. The rotation
 * then turns the stack about the anchor, so its height (one pill or two) only grows away from
 * the edge. The viewfinder is read from its layout box: LK-R SR zoom centre-scales the
 * viewfinder views (applyLkrPreviewZoom), and the drawn box moved the pill (OnePlus 13,
 * 2026-12-09: 1x centred, 1.5x left, 2x clipped). The anchor only moves when the layout
 * really changes (phone orientation, 4:3 <-> 16:9 viewport, top bar height).
 */
internal fun MainActivity.placeTopInfoStack() {
    val stack = findViewById<View>(R.id.vfTopStack) ?: return
    val vf = findViewById<View>(R.id.viewfinder) ?: return
    val parent = stack.parent as? View ?: return
    // Visibility first: in portrait both pills can be hidden (zero-width stack), and
    // the landscape pill must still appear.
    val degrees = deviceOrientationDegreesForUi()
    val pill = findViewById<TextView>(R.id.infoPill)
    val barText = findViewById<TextView>(R.id.topInfoText)
    val hasText = !pill?.text.isNullOrEmpty()
    // Portrait: the info sits in the top bar, left of the camera cutout; only the
    // status pill floats, centred under the bar. Landscape / upside down: the info
    // becomes a pill on the user's top edge of the viewfinder.
    val portrait = degrees == 0
    // Video: the stats box (timecode, spec, audio) already carries the same info and turns
    // with the phone, so it is the only island; the pill sat on top of it in landscape and
    // the bar text repeated it in portrait (user 2026-12-09).
    val video = isVideoMode
    barText?.visibility = if (portrait && !video) View.VISIBLE else View.INVISIBLE
    val pillVisibility = if (!portrait && hasText && !video) View.VISIBLE else View.GONE
    if (pill != null && pill.visibility != pillVisibility) pill.visibility = pillVisibility
    if (parent.width == 0 || vf.width == 0 || vf.height == 0) return
    // Viewfinder layout box in the stack's parent (no view transforms).
    val p = IntArray(2).also(parent::getLocationInWindow)
    val v = IntArray(2).also { (vf.parent as? View)?.getLocationInWindow(it) }
    val left = (v[0] - p[0] + vf.left).toFloat()
    val right = left + vf.width
    val topBar = findViewById<View>(R.id.topBar)
    val barBottom = if (topBar != null && topBar.visibility == View.VISIBLE) topBar.bottom.toFloat() else 0f
    val top = maxOf((v[1] - p[1] + vf.top).toFloat(), barBottom)
    val bottom = (v[1] - p[1] + vf.top + vf.height).toFloat()
    val gap = dp(8).toFloat()
    // Edge length along the user's top: the screen width upright / upside down, the visible
    // viewfinder height on its side.
    val edge = (if (degrees == 90 || degrees == 270) bottom - top else right - left).toInt().coerceAtLeast(1)
    val lp = stack.layoutParams as? android.widget.FrameLayout.LayoutParams
    if (lp != null && (lp.width != edge || lp.gravity != (android.view.Gravity.TOP or android.view.Gravity.LEFT))) {
        lp.width = edge
        lp.gravity = android.view.Gravity.TOP or android.view.Gravity.LEFT   // layout left = 0, also in RTL
        stack.layoutParams = lp
    }
    // Anchor = where the stack's top centre goes; rotation (-degrees) turns its top toward the edge.
    val (ax, ay) = when (degrees) {
        90 -> (left + gap) to (top + bottom) / 2f
        270 -> (right - gap) to (top + bottom) / 2f
        180 -> (left + right) / 2f to (bottom - gap)
        else -> (left + right) / 2f to (top + gap)
    }
    stack.pivotX = edge / 2f
    stack.pivotY = 0f
    stack.translationX = ax - edge / 2f
    stack.translationY = ay
    stack.rotation = (-degrees).toFloat()
}
