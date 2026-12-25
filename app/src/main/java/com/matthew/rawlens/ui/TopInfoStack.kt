// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.TextView

/**
 * The viewfinder's top stack holds the status pill on the user's top edge of the viewfinder
 * and turns with the phone. The capture info itself ([TopInfoView]: format and merge, each a button
 * that opens its choices at the top of this stack)
 * sits in the top bar in every orientation; the info pill ("LK-R • JPEG • 50 MP • 4:3") only
 * shows when the bar has no room for it.
 *
 * The old top-bar labels (format badge, feature tags, sensor and DNG info) are
 * still written by their owners; they are hidden and these views mirror them.
 */
internal fun MainActivity.bindTopInfoStack() {
    val stack = findViewById<View>(R.id.vfTopStack) ?: return
    val pill = findViewById<TextView>(R.id.infoPill)
    findViewById<View>(R.id.captureHeaderMetadataRow)?.visibility = View.GONE
    // The right column keeps its width for the photo tool row drawn over it (placeToolRail).
    findViewById<View>(R.id.headerMeterGroup)?.visibility = View.INVISIBLE
    val watcher = object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
        override fun afterTextChanged(s: Editable?) = refreshInfoPill()
    }
    listOf(R.id.rawBadge, R.id.featureTags, R.id.sensorInfo, R.id.dngInfo).forEach {
        findViewById<TextView>(it)?.addTextChangedListener(watcher)
    }
    val info = findViewById<TopInfoView>(R.id.topInfo)
    info.onSlot = ::togglePhotoStrip
    info.onSlotHeld = { slot -> (slot == TopInfoSlot.FORMAT).also { if (it) toggleDevelopedFormat(info) } }
    findViewById<HudOptionStrip>(R.id.photoStrip).onClosed = {
        topStripOwner = null
        info.markOpen(null)
        markOpenTool(null)
        stack.translationZ = 0f
    }
    pill.setOnClickListener { togglePhotoStrip(TopInfoSlot.FORMAT) }
    pill.setOnLongClickListener { toggleDevelopedFormat(it); true }
    val relayout = View.OnLayoutChangeListener { _, l, t, r, b, ol, ot, or_, ob ->
        if (l != ol || t != ot || r != or_ || b != ob) stack.post { placeTopInfoStack() }
    }
    // The stack's own size never enters the placement (placeTopInfoStack), so pill text / width
    // changes need no re-placement; only the viewfinder box and the top bar move the anchor.
    findViewById<View>(R.id.viewfinder)?.addOnLayoutChangeListener(relayout)
    findViewById<View>(R.id.topBar)?.addOnLayoutChangeListener(relayout)
    // The photo tool row sits over this column; it moves when the cutout split resizes it.
    findViewById<View>(R.id.headerMeterGroup)?.addOnLayoutChangeListener { v, l, _, r, _, ol, _, or_, _ ->
        if (l != ol || r != or_) v.post { placeToolRail(); placeTopInfoStack() }
    }
    refreshInfoPill()
}

/** Opens the choices of a photo cell, or closes them on a second tap. */
private fun MainActivity.togglePhotoStrip(slot: TopInfoSlot) = toggleTopStrip(slot) {
    if (isVideoMode) emptyList() else if (slot == TopInfoSlot.FORMAT) photoFormatOptions() else photoMergeOptions()
}

/** The guide lines, from the GRID tool or its quick tile, in photo and video. */
internal fun MainActivity.toggleGuideStrip() = toggleTopStrip(HudTool.GRID) {
    fun icon(guide: CompositionGuide?) = { GuideIcon(guide, deviceOrientationDegreesForUi(), resources.displayMetrics.density) }
    listOf(HudOption("Off", !gridEnabled, icon(null)) { selectGuide(null) }) + CompositionGuide.entries.map { guide ->
        HudOption(guide.shortLabel, gridEnabled && guide == compositionGuide, icon(guide), guide.label) { selectGuide(guide) }
    }
}

/** [owner] is the button: a [TopInfoSlot] or a [HudTool]. */
private fun MainActivity.toggleTopStrip(owner: Enum<*>, choices: () -> List<HudOption>) {
    val again = topStripOwner == owner
    closePhotoStrip()
    if (again) return
    val options = choices()
    if (options.isEmpty()) return
    closeFloatingPanels()
    if (isVideoMode) closeVideoStrip()
    topStripOwner = owner
    findViewById<TopInfoView>(R.id.topInfo).markOpen(owner as? TopInfoSlot)
    markOpenTool(owner as? HudTool)
    // Over the scope, which otherwise lies above this stack.
    findViewById<View>(R.id.vfTopStack).translationZ = 1f
    findViewById<HudOptionStrip>(R.id.photoStrip).open(options)
}

internal fun MainActivity.closePhotoStrip() = findViewById<HudOptionStrip>(R.id.photoStrip).close()

private fun MainActivity.photoFormatOptions(): List<HudOption> {
    val choices = DevelopedFormat.entries.flatMap { developed ->
        listOf(CaptureFormat.JPEG to developed, CaptureFormat.JPEG_DNG to developed)
    }.map { (format, developed) ->
        HudOption(developed.badgeLabel(format.includesDng).replace(" + ", "+"),
            captureFormat == format && developedFormat == developed) { selectPhotoFormat(format, developed) }
    }
    return choices + HudOption("DNG", captureFormat == CaptureFormat.DNG_ONLY) {
        selectPhotoFormat(CaptureFormat.DNG_ONLY, developedFormat)
    }
}

private fun MainActivity.photoMergeOptions(): List<HudOption> {
    val hdrPlus = hdrPlusSettings.enabled
    val sharp = mfsrSettings.enabled
    // Same rule as the quick tiles: the dual RAW test takes the shutter, a merge can only be turned off.
    if (dualRawEnabled && !hdrPlus && !sharp) {
        setStatus("MERGES UNAVAILABLE")
        return emptyList()
    }
    return listOf(HudOption("Off", !hdrPlus && !sharp) { turnMergesOff() }) +
        if (dualRawEnabled) emptyList() else listOf(
            HudOption("HDR+", hdrPlus) { toggleHdrPlus() },
            HudOption(MfsrSettings.SHORT_NAME, mfsrSettings.isOn(MfsrEngine.MFSR)) { toggleSharpMerge(MfsrEngine.MFSR) },
            HudOption(MfsrSettings.LKR_SHORT_NAME, mfsrSettings.isOn(MfsrEngine.LKR)) { toggleSharpMerge(MfsrEngine.LKR) })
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
    findViewById<TopInfoView>(R.id.topInfo)?.show(
        TopInfoCells.of(text(R.id.rawBadge), text(R.id.featureTags)))
    placeTopInfoStack()
    pill.contentDescription = "$shown. Tap to choose the capture format, hold to switch JPEG and JXL"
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
    // Visibility first: with both pills hidden the stack has no width, and the info pill
    // must still be able to appear.
    val degrees = deviceOrientationDegreesForUi()
    val pill = findViewById<TextView>(R.id.infoPill)
    // Video: the HUD already carries the same info and turns with the phone, so the cells and
    // the pill stay away (user 2026-12-09); status messages sit below the HUD's top bar.
    if (isVideoMode && topStripOwner is TopInfoSlot) closePhotoStrip()
    val inBar = placeTopInfo(degrees, !isVideoMode)
    val laidOut = findViewById<View>(R.id.topBar).width > 0
    val pillVisibility = if (laidOut && !inBar && !isVideoMode && !pill?.text.isNullOrEmpty()) View.VISIBLE else View.GONE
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
    val gap = (dp(8) + videoHudTopPx()).toFloat()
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
    placeVideoHud()
}

/** Seats the capture info in the top bar's left column. False when there is no room for it. */
private fun MainActivity.placeTopInfo(degrees: Int, wanted: Boolean): Boolean {
    val info = findViewById<TopInfoView>(R.id.topInfo) ?: return false
    val bar = findViewById<View>(R.id.topBar)
    val column = findViewById<View>(R.id.headerSensorGroup)
    val height = bar.height - bar.paddingTop - bar.paddingBottom
    val fits = wanted && bar.visibility == View.VISIBLE && column.width >= dp(64) && height >= dp(44)
    info.visibility = if (fits) View.VISIBLE else View.GONE
    if (!fits) return false
    info.contentRotation = -degrees.toFloat()
    val b = IntArray(2).also(bar::getLocationInWindow)
    val c = IntArray(2).also(column::getLocationInWindow)
    // From the settings button on: the column itself starts after an empty strip.
    val end = c[0] - b[0] + column.width
    val gear = findViewById<View>(R.id.settingsButton).right
    val start = if (gear in 1..c[0] - b[0]) gear else c[0] - b[0]
    val width = end - start
    val left = bar.left + start
    val top = bar.top + bar.paddingTop
    val lp = info.layoutParams as android.widget.FrameLayout.LayoutParams
    if (lp.width != width || lp.height != height || lp.leftMargin != left || lp.topMargin != top) {
        lp.width = width
        lp.height = height
        lp.leftMargin = left
        lp.topMargin = top
        info.layoutParams = lp
    }
    return true
}
