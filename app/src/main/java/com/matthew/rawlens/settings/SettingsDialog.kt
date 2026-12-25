// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.PowerManager
import android.net.Uri
import android.hardware.SensorManager
import android.os.Bundle
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.KeyEvent
import android.view.OrientationEventListener
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.TextView
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.Button
import android.widget.ProgressBar
import android.widget.ImageButton
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ScrollView
import android.graphics.Typeface
import android.graphics.Color
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.drawable.ColorDrawable
import android.text.InputType
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import java.io.File
import java.util.Locale
import android.os.Build
import android.os.SystemClock

// The Settings screen shell (category list, page header, back navigation) around the Settings*Tab pages.

/** [showSettings] page index for the category list itself. */
internal const val SETTINGS_ROOT = -1

/** [showSettings] index of Lenses: not a page, the list row opens lens discovery itself. */
internal const val SETTINGS_LENSES_TAB = 7

/** Page index of Remosaic (Quad Bayer, 4x4 and full-size RAW). */
internal const val SETTINGS_REMOSAIC_TAB = 10

/**
 * Fullscreen Settings. Opens on the category list, like system settings: a row per
 * page, tap to open it, back to return. [initialTab] opens one page directly (see
 * [SETTINGS_VIDEO_TAB]); the settings button uses that for Video in video mode and
 * Exposure in PROGRAM. Back from such a page still leads to the category list.
 */
internal const val KEY_PAUSE_CAMERA_IN_SETTINGS = "settings_pause_camera"

internal fun MainActivity.pauseCameraInSettings(): Boolean =
    lensPreferences().getBoolean(KEY_PAUSE_CAMERA_IN_SETTINGS, true)

/** Closes the camera behind Settings when the switch is on; a recording keeps it (recorder owns it). */
internal fun MainActivity.pauseCameraForSettings() {
    if (pauseCameraInSettings() && !videoRecording && videoRecorder == null && encodedVideoRecorder == null) {
        // Off the UI thread: a full-size session takes ~0.5 s to close (OnePlus 13 50 MP, 2026-12-10).
        pendingPauseStops++
        controller.stopAsync {
            pendingPauseStops--
            startCameraWhenReady()
        }
    }
}

internal fun MainActivity.showSettings(initialTab: Int = SETTINGS_ROOT) {
    settingsDialog?.dismiss()
    val container = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(getColor(R.color.surface))
    }
    val backButton = RawLensUi.iconButton(this, R.drawable.ic_arrow_back, "Back")
    val titleView = TextView(this).apply {
        textSize = 26f
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        letterSpacing = -0.01f
        setTextColor(getColor(R.color.text_primary))
        maxLines = 1
        isAccessibilityHeading = true
        setPadding(dp(12), 0, dp(4), 0)
    }
    val header = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(0, dp(12), 0, dp(4))
        addView(backButton, LinearLayout.LayoutParams(dp(48), dp(48)))
        addView(titleView, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
    }
    container.addView(header, LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))

    val search = EditText(this).apply {
        hint = "Search settings"
        setSingleLine()
        // On its side the keyboard would otherwise cover the results with its own text field.
        imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_SEARCH or
            android.view.inputmethod.EditorInfo.IME_FLAG_NO_EXTRACT_UI
        setTextColor(getColor(R.color.text_primary))
        setHintTextColor(getColor(R.color.text_muted))
        textSize = 16f
        background = android.graphics.drawable.GradientDrawable().apply {
            cornerRadius = dp(28).toFloat()
            setColor(getColor(R.color.accent_soft))
        }
        setPadding(dp(20), dp(12), dp(20), dp(12))
        minimumHeight = dp(52)
    }
    /** Upright under the title; on its side, where height is short, beside it. */
    fun placeSearch(wide: Boolean) {
        val place = if (wide) header else container
        if (search.parent === place) return
        val focused = search.hasFocus()
        (search.parent as? ViewGroup)?.removeView(search)
        header.setPadding(0, dp(if (wide) 4 else 12), 0, dp(4))
        val params = if (wide) LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.4f)
            else LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        params.setMargins(dp(4), dp(4), dp(4), dp(4))
        place.addView(search, if (wide) header.childCount else 1, params)
        if (focused) search.requestFocus()
    }
    placeSearch(false)

    // Name and one-line summary per page, in page-index order.
    val pageInfo = listOf(
        "General" to "Shutter, viewfinder, gestures, location",
        "Photo" to "File type, JPEG look, DNG files",
        "Video" to "Codec, resolution, frame rate, sound, stabilisation",
        "Exposure" to "Shutter limits, auto exposure, HDR brackets",
        "Burst & ZSL" to "Zero shutter lag, motion data, offline merges",
        "Multi-frame" to "HDR+, MFSR v2 and LK-R v2: several shots merged into one",
        "Noise & detail" to "Noise reduction and sharpening",
        "Lenses" to "",
        "Advanced" to "Diagnostics, app log, backup & reset",
        "About" to "Version, licences, updates",
        "Remosaic" to "Quad Bayer, 50 MP and 200 MP photos",
    )
    val pageIcons = listOf(
        R.drawable.ic_tune, R.drawable.ic_set_photo, R.drawable.ic_set_video, R.drawable.ic_set_exposure,
        R.drawable.ic_set_burst, R.drawable.ic_set_merge, R.drawable.ic_set_denoise, R.drawable.ic_set_lenses,
        R.drawable.ic_set_debug, R.drawable.ic_set_about, R.drawable.ic_set_remosaic,
    )
    // In the order users look for things (app basics, what you shoot, how it is merged
    // and processed, lenses, diagnostics, About), split into titled cards.
    val pageGroups = listOf(
        "Capture" to listOf(0, 1, 2, 4),
        "Processing" to listOf(SETTINGS_REMOSAIC_TAB, 5, 3, 6),
        "Camera & app" to listOf(SETTINGS_LENSES_TAB, 8, 9),
    )
    // Page handles: the Settings*Tab pages identify themselves by these when they
    // report that they have filled the content column. They are never displayed.
    val allTabs = pageInfo.map { (name, _) -> Button(this).apply { text = name } }
    val jpegTab = allTabs[1]
    // A page's sub-page (see SettingsKit.collapseRange) takes over the content area.
    var subTitle: String? = null
    var subBody: View? = null
    var pageTitle: CharSequence = ""
    var pageScrollY = 0
    lateinit var closeSubPage: () -> Unit
    lateinit var subPageStillValid: () -> Boolean
    fun markActive(active: Button) {
        pageTitle = active.text
        if (subTitle == null) titleView.text = pageTitle
        // The page rebuilt itself; if it no longer offers the open sub-page, leave it.
        else titleView.post { if (subTitle != null && !subPageStillValid()) closeSubPage() }
    }
    val content = SettingsCardColumn(this).apply { setPadding(0, 0, 0, dp(24)) }
    val kit = SettingsKit(this, content) { button, active -> styleSettingsButton(button, active) }
    fun polish() = kit.polish()
    val settingsScroll = ScrollView(this).apply {
        isVerticalScrollBarEnabled = false
        isHorizontalScrollBarEnabled = false
        scrollIndicators = 0
        isFillViewport = true
        // Scrolled rows dissolve under the header instead of being sliced by it.
        isVerticalFadingEdgeEnabled = true
        setFadingEdgeLength(dp(20))
        addView(LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            addView(content)
        })
    }
    val subHost = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(16), 0, dp(16), dp(24))
        visibility = View.GONE
    }
    (settingsScroll.getChildAt(0) as LinearLayout).addView(subHost)
    closeSubPage = {
        subHost.removeAllViews()
        subHost.visibility = View.GONE
        content.visibility = View.VISIBLE
        subTitle = null
        subBody = null
        titleView.text = pageTitle
        settingsScroll.post { settingsScroll.scrollTo(0, pageScrollY) }
    }
    subPageStillValid = { subBody != null && kit.subPages[subTitle] === subBody }
    kit.openSubPageTitle = { subTitle }
    kit.openSubPage = { title, body ->
        val refresh = subTitle == title
        if (!refresh) pageScrollY = settingsScroll.scrollY
        subHost.removeAllViews()
        (body.parent as? ViewGroup)?.removeView(body)
        subHost.addView(body)
        subTitle = title
        subBody = body
        content.visibility = View.GONE
        subHost.visibility = View.VISIBLE
        titleView.text = title
        if (!refresh) {
            settingsScroll.scrollTo(0, 0)
            content.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
    }
    container.addView(settingsScroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

    // The activity theme, not a dialog theme: a real fullscreen window like the camera itself.
    val dialog = android.app.Dialog(this, R.style.Theme_RawLens)
    var currentTab = SETTINGS_ROOT
    val page = SettingsPage(content, kit, ::markActive, allTabs)
    page.dialog = dialog
    fun showGeneralTab() = showGeneralSettings(page)
    lateinit var photoTab: PhotoSettingsTab
    fun showJpegTab() {
        photoTab.show()
        addDngFileRows(kit)
        markActive(jpegTab)
        polish()
        kit.collapseSection("DNG files", "DNG files", "Writer, compression, embedded preview")
    }
    val photoHost = object : PhotoSettingsTab.Host {
        override val controller: RawCameraController get() = this@showSettings.controller
        override var developedFormat: DevelopedFormat
            get() = this@showSettings.developedFormat
            set(value) { this@showSettings.developedFormat = value }
        override fun jpegOutputSettings() = this@showSettings.jpegOutputSettings()
        override fun jxlOutputSettings() = this@showSettings.jxlOutputSettings()
        override fun lensPreferences() = this@showSettings.lensPreferences()
        override fun setStatus(message: String) = this@showSettings.setStatus(message)
        override fun showPhotoLutSettings() = this@showSettings.showPhotoLutSettings()
        override fun refreshCaptureFormatControl() = this@showSettings.refreshCaptureFormatControl()
        override fun clearTabStatusViews() {
            rawZslSettingsStatus = null
            sidecarSettingsStatus = null
        }
        override fun reshow() {
            currentTab = 1
            showJpegTab()
        }
        override fun applyPhotoOutputSettings(settings: JpegOutputSettings) =
            this@showSettings.applyPhotoOutputSettings(settings)
        override fun onMonoChanged(mono: MonoSettings) = this@showSettings.updateQuickControls()
    }
    photoTab = PhotoSettingsTab(kit, photoHost)
    lateinit var remosaicTab: RemosaicSettingsTab
    fun showRemosaicTab() {
        remosaicTab.show()
        markActive(allTabs[SETTINGS_REMOSAIC_TAB])
    }
    remosaicTab = RemosaicSettingsTab(kit, object : PhotoSettingsTab.Host by photoHost {
        override fun reshow() {
            currentTab = SETTINGS_REMOSAIC_TAB
            showRemosaicTab()
        }
    })
    val tabPages: List<() -> Unit> = listOf(
        { showGeneralTab() },
        { showJpegTab() },
        { showVideoSettings(page) },
        { showExposureSettings(page) },
        { showBurstSettings(page) },
        { showMergeSettings(page) },
        { showDenoiseSettings(page) },
        { },
        { showDebugSettings(page) },
        { showAboutSettings(page) },
        { showRemosaicTab() }
    )
    // Opened straight onto a page (swipe from the camera, video/PROGRAM page): back from
    // that page returns to the camera in one step instead of detouring via the list.
    val directTab = if (initialTab != SETTINGS_ROOT && initialTab != SETTINGS_LENSES_TAB) initialTab else null
    lateinit var goTab: (Int) -> Unit
    /** Opens the page of a search result, scrolls to the setting and blinks it once. */
    fun openHit(hit: SettingsSearch.Hit) {
        getSystemService(android.view.inputmethod.InputMethodManager::class.java)
            ?.hideSoftInputFromWindow(search.windowToken, 0)
        search.clearFocus()
        goTab(hit.page)
        if (hit.wholePage || hit.page == SETTINGS_LENSES_TAB) return
        val row = SettingsSearch.locate(content, hit) ?: kit.subPages.entries.toList().firstNotNullOfOrNull { (title, body) ->
            SettingsSearch.locate(body, hit)?.also { kit.openSubPage?.invoke(title, body) }
        }
        if (row == null) {
            android.widget.Toast.makeText(this, Localization.text("This setting depends on your lens, format or mode."),
                android.widget.Toast.LENGTH_SHORT).show()
            return
        }
        settingsScroll.post {
            if (!row.isShown || currentTab != hit.page) return@post
            val place = Rect()
            row.getDrawingRect(place)
            settingsScroll.offsetDescendantRectToMyCoords(row, place)
            settingsScroll.scrollTo(0, (place.top - dp(48)).coerceAtLeast(0))
            val shown = row.alpha
            row.animate().alpha(shown * 0.35f).setDuration(120).withEndAction {
                row.animate().alpha(shown).setDuration(320).start()
            }.start()
        }
    }
    /** Category list: grouped cards, a row per page with its icon, name and summary. */
    fun showRoot() {
        rawZslSettingsStatus = null
        sidecarSettingsStatus = null
        content.removeAllViews()
        titleView.text = "Settings"
        if (search.text.isNotBlank()) {
            val hits = SettingsSearch.find(search.text.toString(), pageInfo.map { it.first }, Localization::text)
            content.addView(kit.sectionTitle(if (hits.isEmpty()) "No matching settings" else "Results"))
            hits.forEach { hit ->
                content.addView(kit.navRow(hit.title, if (hit.wholePage) null else pageInfo[hit.page].first,
                    pageIcons[hit.page]) { openHit(hit) })
            }
            return
        }
        pageGroups.forEach { (group, pages) ->
            content.addView(kit.sectionTitle(group))
            pages.forEach { index ->
                val (name, pageSummary) = pageInfo[index]
                val summary = if (index != SETTINGS_LENSES_TAB) pageSummary else {
                    val count = selectedLensIds().size
                    "$count RAW lens${if (count == 1) "" else "es"} enabled"
                }
                content.addView(kit.navRow(name, summary, pageIcons[index]) { goTab(index) },
                    LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
            }
        }
    }
    goTab = { index ->
        if (index == SETTINGS_LENSES_TAB) {
            // Lenses has no page of its own: the row opens lens discovery over the list.
            content.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            showLensDiscovery(firstRun = false)
        } else {
            val target = if (index in tabPages.indices) index else SETTINGS_ROOT
            val changed = target != currentTab
            if (changed || subTitle != null) {
                if (subTitle != null) closeSubPage()
                kit.subPages.clear()
                pageScrollY = 0
            }
            currentTab = target
            search.visibility = if (target == SETTINGS_ROOT) View.VISIBLE else View.GONE
            val inset = if (target == SETTINGS_ROOT) 0 else dp(16)
            content.setPadding(inset, 0, inset, dp(24))
            if (target == SETTINGS_ROOT) showRoot() else tabPages[target]()
            backButton.contentDescription =
                if (target == SETTINGS_ROOT || target == directTab) "Close settings" else "Back"
            settingsScroll.scrollTo(0, 0)
            if (changed) content.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
    }
    // One back rule everywhere: a sub-page returns to its page, a page to the list,
    // and the list closes Settings.
    fun goBack() {
        when {
            subTitle != null -> closeSubPage()
            currentTab == SETTINGS_ROOT && search.text.isNotEmpty() -> search.text.clear()
            currentTab == SETTINGS_ROOT || currentTab == directTab -> dialog.dismiss()
            else -> goTab(SETTINGS_ROOT)
        }
    }
    backButton.setOnClickListener { goBack() }
    search.addTextChangedListener(object : android.text.TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
        override fun afterTextChanged(s: android.text.Editable?) {
            if (currentTab != SETTINGS_ROOT) return
            showRoot()
            settingsScroll.scrollTo(0, 0)
        }
    })
    // targetSdk 36+: Android 16 no longer sends KEYCODE_BACK (predictive back), so the
    // callback carries the same rule there; the key listener stays for Android 10-12.
    if (android.os.Build.VERSION.SDK_INT >= 33) dialog.onBackInvokedDispatcher.registerOnBackInvokedCallback(
        android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT) { goBack() }
    dialog.setOnKeyListener { _, keyCode, event ->
        if (keyCode == KeyEvent.KEYCODE_BACK && (currentTab != SETTINGS_ROOT || subTitle != null || search.text.isNotEmpty())) {
            if (event.action == KeyEvent.ACTION_UP && !event.isCanceled) goBack()
            true
        } else false
    }
    goTab(if (initialTab == SETTINGS_LENSES_TAB) SETTINGS_ROOT else initialTab)
    settingsDialog = dialog
    // Settings covers the viewfinder, so close the camera while it is open (battery).
    // A recording keeps the camera: the recorder owns it.
    pauseCameraForSettings()
    // A take keeps the window still.
    if (!videoRecording && videoRecorder == null && encodedVideoRecorder == null) settingsTurn.settingsOpened()
    dialog.setOnDismissListener {
        rawZslSettingsStatus = null
        sidecarSettingsStatus = null
        // A replacement Settings (reopen) keeps the camera closed.
        if (settingsDialog === dialog) {
            settingsDialog = null
            settingsTurn.settingsClosed()
            startCameraWhenReady()
        }
    }
    container.setPadding(dp(12), 0, dp(12), 0)
    // Swipe right anywhere = back (sliders and horizontal rows keep their touches).
    val swipeHost = SettingsSwipeBackLayout(this) { goBack() }.apply {
        setBackgroundColor(getColor(R.color.surface))
        addView(SettingsMaxWidthFrame(context).apply {
            addView(container, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        }, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
    }
    swipeHost.addOnLayoutChangeListener { v, l, t, r, b, ol, ot, or_, ob ->
        if (r - l != or_ - ol || b - t != ob - ot) v.post { placeSearch(v.width > v.height * 5 / 4) }
    }
    RawLensUi.showFullscreen(dialog, swipeHost)
    if (initialTab == SETTINGS_LENSES_TAB) goTab(SETTINGS_LENSES_TAB)
    // Coming back from lens discovery: the Lenses row shows the saved selection.
    dialog.window?.decorView?.viewTreeObserver?.addOnWindowFocusChangeListener { focused ->
        if (focused && currentTab == SETTINGS_ROOT && dialog.isShowing) showRoot()
    }
}

internal fun MainActivity.rawZslSettingsText(status: RawZslStatus): String {
    val state = when (status.state) {
        RawZslState.OFF -> "OFF"
        RawZslState.WARMING_UP -> "WARMING UP"
        RawZslState.ACTIVE -> "ACTIVE"
        RawZslState.FALLBACK -> "UNAVAILABLE — NORMAL RAW FALLBACK"
    }
    return "Status: $state\n${status.detail}"
}
