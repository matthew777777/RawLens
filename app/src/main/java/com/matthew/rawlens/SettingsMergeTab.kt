// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale

/**
 * Settings -> Merge: every burst-merge engine in one place (MFSR, LK-R,
 * HDR+). MFSR / HDR+ sections moved verbatim from Settings -> Burst, which
 * keeps the capture side (offline merges, ZSL ring, sidecars).
 */
internal fun MainActivity.showMergeSettings(p: SettingsPage) {
    val content = p.content
    fun sectionTitle(text: String): TextView = p.kit.sectionTitle(text)
    fun sectionDesc(text: String): TextView = p.kit.sectionDesc(text)
    fun settingsButton(label: String, active: Boolean = false): Button = p.kit.settingsButton(label, active)
    fun settingsCheck(label: String, checked: Boolean): SettingsSwitch = p.kit.settingsCheck(label, checked)
    val mergeTab = p.tabs[5]
        content.removeAllViews()
        content.addView(sectionTitle("MFSR v2"))
        content.addView(sectionDesc(
            "Auto, Program and Manual capture a fresh burst; ZSL merges buffered frames. " +
                "Wronski supplement S.3 high-frequency artefact rejection for the " +
                "sharp merge (live tile and offline merges). S.3 off gives 1:1 " +
                "parity with the IPOL reference, which has no S.3."
        ))
        content.addView(settingsButton("MFSR v2 output").apply {
            fun refresh() { text = "MFSR v2 output: ${mfsrSettings.mfsrv2Output.label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("MFSR v2 output", mfsrSettings.mfsrv2Output, { it.label }) { picked ->
                    applyMfsrSettings(mfsrSettings.copy(mfsrv2Output = picked))
                    refresh()
                }
            }
        })
        content.addView(sectionDesc(
            "Auto: full detail, with a safer merge where fine patterns would show a checker. " +
                "RGB: full detail everywhere. CFA RAW: a clean Bayer RAW at sensor size, without 2×. " +
                "A burst that cannot be merged this way (a 32-bit phone, too little free memory) uses LK-R v2."
        ))
        val v2Prefs = Mfsrv2Tuning.prefs(this)
        val v2LabBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        content.addView(settingsCheck("Show MFSR v2 Lab", v2Prefs.getBoolean(Mfsrv2Tuning.KEY_SHOW_LAB, false)).apply {
            setOnCheckedChangeListener { _, checked ->
                v2Prefs.edit().putBoolean(Mfsrv2Tuning.KEY_SHOW_LAB, checked).apply()
                v2LabBox.visibility = if (checked) View.VISIBLE else View.GONE
            }
        })
        v2LabBox.visibility = if (v2Prefs.getBoolean(Mfsrv2Tuning.KEY_SHOW_LAB, false)) View.VISIBLE else View.GONE
        content.addView(v2LabBox)
        buildMfsrv2Lab(p, v2LabBox)
        // One 2x switch for both engines, the same flag as the round MP button in the viewfinder.
        content.addView(settingsCheck("2× super-resolution", mfsrSettings.superResolution2x).apply {
            setOnCheckedChangeListener { _, checked ->
                if (checked != mfsrSettings.superResolution2x) {
                    if (applyMfsrSettings(mfsrSettings.withSuperResolution2x(checked))) {
                        setStatus(if (checked) "2× SUPER-RESOLUTION • ON" else "2× SUPER-RESOLUTION • OFF")
                        updateLkrZoomChip()
                    } else {
                        isChecked = mfsrSettings.superResolution2x
                    }
                }
            }
        })
        content.addView(sectionDesc(
            "Off (default): output at the sensor size. On: super-resolution at 2× " +
                "(a 12.5 MP sensor gives 50 MP). Same as the round MP button in the viewfinder."
        ))
        content.addView(sectionTitle("Panorama"))
        content.addView(settingsButton("Panorama merge").apply {
            fun current() = PanoramaEngine.from(lensPreferences().getString(PanoramaEngine.PREF, null))
            fun refresh() { text = "Panorama merge: ${current().label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("Panorama merge", current(), { it.label }) { picked ->
                    lensPreferences().edit().putString(PanoramaEngine.PREF, picked.name).apply()
                    refresh()
                }
            }
        })
        content.addView(sectionDesc(
            "How the burst of every shot is merged before stitching. HDR+ is faster. MFSR v2 is slower. " +
                "The DNG keeps the full size; a very large JPEG or JPEG XL is made smaller to fit the memory."
        ))
        content.addView(settingsCheck("Keep panorama bursts", lensPreferences().getBoolean(PanoramaEngine.PREF_KEEP, false)).apply {
            setOnCheckedChangeListener { _, checked -> lensPreferences().edit().putBoolean(PanoramaEngine.PREF_KEEP, checked).apply() }
        })
        content.addView(sectionDesc("Off (default): the RAW bursts are deleted once the panorama is saved. They stay when it fails."))
        content.addView(sectionTitle("LK-R Lite v2"))
        content.addView(sectionDesc(
            "RawLens adaptation of Lucas–Kanade Reloaded (Lecouat et al., 2021), at 1x and 2x. " +
                "A learned demosaic starts the picture, then every frame is checked against it: " +
                "moving things drop out, fine still detail stays. Noise removal follows the noise measured in each burst. " +
                "Own quick tile (LK-R v2); same shutter, ZSL and save path as MFSR v2."
        ))
        val labPrefs = LkrTuning.prefs(this)
        val labBox = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        content.addView(settingsCheck("Rebuild blown highlights", mfsrSettings.lkrHighlightRecovery).apply {
            setOnCheckedChangeListener { _, checked ->
                if (checked != mfsrSettings.lkrHighlightRecovery &&
                    !applyMfsrSettings(mfsrSettings.copy(lkrHighlightRecovery = checked))) {
                    isChecked = mfsrSettings.lkrHighlightRecovery
                }
            }
        })
        content.addView(sectionDesc("Rebuilds blown lamps, bulbs and sky from the neighbouring unclipped colour. Off keeps the old neutral white."))
        content.addView(settingsCheck("Quad sensor: merge original samples", mfsrSettings.lkrBlockCfa).apply {
            setOnCheckedChangeListener { _, checked ->
                if (checked != mfsrSettings.lkrBlockCfa &&
                    !applyMfsrSettings(mfsrSettings.copy(lkrBlockCfa = checked))) {
                    isChecked = mfsrSettings.lkrBlockCfa
                }
            }
        })
        content.addView(sectionDesc("Lenses whose RAW is a Quad (2x2) or 4x4 colour mosaic, such as in-sensor crop zooms: LK-R v2 fits the sensor's own samples instead of a converted Bayer copy (fewer stripes and false colour). Off merges the converted copy. No effect on normal Bayer lenses."))
        content.addView(sectionDesc("Full-size (50 MP) lenses merge automatically with LK-R v2 (any block) or MFSR v2 (Bayer frames, e.g. POCO F7 H1x): takes several photos and merges them in the background, so you can keep shooting while earlier ones finish. Turn the merge engine off for single 50 MP photos. HDR+ takes single photos on full-size lenses."))
        content.addView(settingsButton("Exposure bracketing (HDR)").apply {
            fun refresh() { text = "Exposure bracketing (HDR): ${mfsrSettings.lkrHdr.label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("Exposure bracketing (HDR)", mfsrSettings.lkrHdr, { it.label }) { picked ->
                    applyMfsrSettings(mfsrSettings.copy(lkrHdr = picked))
                    refresh()
                }
            }
        })
        content.addView(sectionDesc(
            "Auto: when the moment you press shows blown highlights, the last frames of the burst are " +
                "taken 2 EV darker (and one 1.5 EV brighter when the shadows need it) and merged with " +
                "the ZSL frames: highlights keep detail, the JPEG / Ultra HDR is tone-mapped. On: always. " +
                "Off: a normal burst. Same frame count, same merge time."
        ))
        content.addView(settingsCheck("Burst around shutter press", mfsrSettings.lkrMiddleReference).apply {
            setOnCheckedChangeListener { _, checked ->
                if (checked != mfsrSettings.lkrMiddleReference &&
                    !applyMfsrSettings(mfsrSettings.copy(lkrMiddleReference = checked))) {
                    isChecked = mfsrSettings.lkrMiddleReference
                }
            }
        })
        content.addView(sectionDesc(
            "On (default): the burst is taken around the shutter press (half before, half " +
                "after, up to 0.3 s after) and the sharpest of the three middle frames is the " +
                "reference, so moving subjects keep more frames. Off: frames before the press " +
                "only, reference = sharpest of the newest three."
        ))
        content.addView(settingsCheck("Show LK-R Lite v2 Lab",
            labPrefs.getBoolean(LkrTuning.KEY_SHOW_LAB, false)).apply {
            setOnCheckedChangeListener { _, checked ->
                labPrefs.edit().putBoolean(LkrTuning.KEY_SHOW_LAB, checked).apply()
                labBox.visibility = if (checked) View.VISIBLE else View.GONE
            }
        })
        labBox.visibility = if (labPrefs.getBoolean(LkrTuning.KEY_SHOW_LAB, false)) View.VISIBLE else View.GONE
        content.addView(labBox)
        buildLkrLab(p, labBox)
        content.addView(sectionTitle("HDR+ merge"))
        content.addView(sectionDesc(
            "HDR+ takes a burst of RAW frames on one shutter press and merges them into a " +
                "single photo. Combining the aligned frames lowers noise, so shadows are " +
                "cleaner and more of the scene's dynamic range is usable than in one frame.\n\n" +
                "There is no strength to set: the merge measures the noise and the motion in each burst " +
                "and leaves out what moved.\n\n" +
                "Auto, Program and Manual capture a fresh burst; ZSL merges the frames " +
                "already buffered."
        ))
        content.addView(settingsCheck("Merge exposure brackets", hdrPlusSettings.brackets).apply {
            setOnCheckedChangeListener { _, checked ->
                if (applyHdrPlusSettings(hdrPlusSettings.copy(brackets = checked))) {
                    setStatus(if (checked) "HDR+ BRACKETS ON" else "HDR+ BRACKETS OFF")
                } else {
                    isChecked = hdrPlusSettings.brackets
                }
            }
        })
        content.addView(sectionDesc(
            "Off (default): every HDR+ burst is merged as one exposure. On: when the frames were shot at " +
                "different exposures, the darkest is the reference and the brighter ones clean its shadows."
        ))
        p.markActive(mergeTab)
        p.kit.polish()
        // The switches people change on this page; the MFSR and LK-R expert switches
        // keep their sub-pages. HDR+ is short (one switch) and stays.
        p.kit.hoist("Main options", 0, "2× super-resolution", "MFSR v2 output:", "Exposure bracketing (HDR):", "Rebuild blown highlights")
        p.kit.collapseSection("MFSR v2", "MFSR v2 expert", "What each output gives, Lab")
        p.kit.collapseSection("LK-R Lite v2", "LK-R Lite v2 expert", "Quad sensor, reference frame, Lab")
}

/**
 * LK-R Lite v2 Lab rows: one slider (or switch) per [LkrTuning.Entry]. Values start at
 * the native code defaults; a changed value is stored and applies to the next
 * LK-R merge (live and offline). "Reset" forgets every override.
 */
/** MFSR v2 Lab: one slider or switch per [Mfsrv2Tuning.Entry]; same layout as the LK-R Lite v2 Lab. */
private fun MainActivity.buildMfsrv2Lab(p: SettingsPage, box: LinearLayout) {
    val prefs = Mfsrv2Tuning.prefs(this)
    box.addView(p.kit.sectionDesc("Changes apply to the next MFSR v2 merge. CFA RAW output uses only the alignment switches."))
    val refreshers = ArrayList<() -> Unit>()
    for (e in Mfsrv2Tuning.Entry.entries) {
        if (e.isSwitch) {
            val sw = p.kit.settingsCheck(e.label, Mfsrv2Tuning.value(prefs, e) >= .5f)
            sw.setOnCheckedChangeListener { _, checked -> Mfsrv2Tuning.set(prefs, e, if (checked) 1f else 0f) }
            box.addView(sw)
            refreshers += { sw.isChecked = Mfsrv2Tuning.value(prefs, e) >= .5f }
        } else {
            var current = Mfsrv2Tuning.value(prefs, e)
            fun labelText() = "${e.label}: ${Mfsrv2Tuning.format(e, current)}" +
                if (e.switchFor(current) != null) " • changed (default ${Mfsrv2Tuning.format(e, e.default)})" else ""
            fun progressOf(v: Float) = Math.round((v - e.min) / e.step)
            val label = TextView(this).apply {
                text = labelText()
                setTextColor(getColor(R.color.text_primary))
                textSize = 14f
                setPadding(dp(12), dp(8), dp(12), 0)
            }
            box.addView(label)
            val slider = SettingsSlider(this).apply {
                max = progressOf(e.max)
                progress = progressOf(current)
                setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                    override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                        current = e.min + progress * e.step
                        label.text = labelText()
                    }
                    override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                    override fun onStopTrackingTouch(seekBar: SettingsSlider) = Mfsrv2Tuning.set(prefs, e, current)
                })
            }
            box.addView(slider)
            refreshers += {
                current = Mfsrv2Tuning.value(prefs, e)
                slider.progress = progressOf(current)
                label.text = labelText()
            }
        }
        box.addView(TextView(this).apply {
            text = e.help
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
            setPadding(dp(12), 0, dp(12), dp(6))
        })
    }
    box.addView(p.kit.settingsButton("Reset MFSR v2 Lab to defaults").apply {
        setOnClickListener {
            Mfsrv2Tuning.resetAll(prefs)
            refreshers.forEach { it() }
            setStatus("MFSR V2 LAB • DEFAULTS")
        }
    })
}

private fun MainActivity.buildLkrLab(p: SettingsPage, box: LinearLayout) {
    val prefs = LkrTuning.prefs(this)
    box.addView(p.kit.sectionDesc(
        "Defaults are the tuned values in code. Changes apply to the next LK-R v2 merge; " +
            "a value set back to its default follows future code updates again."
    ))
    val defaults = LkrTuning.defaults()
    if (defaults == null) {
        box.addView(p.kit.sectionDesc("LK-R v2 library unavailable on this build."))
        return
    }
    val refreshers = ArrayList<() -> Unit>()
    for (e in LkrTuning.Entry.entries) {
        fun labelText(v: Float): String {
            val d = defaults[e.index]
            val mark = if (LkrTuning.isOverridden(prefs, e)) " • changed (default ${LkrTuning.format(e, d)})" else ""
            return "${e.label}: ${LkrTuning.format(e, v)}$mark"
        }
        when (e.kind) {
            LkrTuning.Kind.SWITCH -> {
                val sw = p.kit.settingsCheck(e.label, (LkrTuning.value(prefs, e) ?: 0f) >= .5f)
                sw.setOnCheckedChangeListener { _, checked -> LkrTuning.set(prefs, e, if (checked) 1f else 0f) }
                box.addView(sw)
                refreshers += { sw.isChecked = (LkrTuning.value(prefs, e) ?: 0f) >= .5f }
            }
            else -> {
                val steps = Math.round((e.max - e.min) / e.step)
                fun toProgress(v: Float) = Math.round((v.coerceIn(e.min, e.max) - e.min) / e.step)
                fun fromProgress(pr: Int) = e.min + pr * e.step
                var current = LkrTuning.value(prefs, e) ?: e.min
                val label = TextView(this).apply {
                    text = labelText(current)
                    setTextColor(getColor(R.color.text_primary))
                    textSize = 14f
                    setPadding(dp(12), dp(8), dp(12), 0)
                }
                box.addView(label)
                val slider = SettingsSlider(this).apply {
                    max = steps
                    progress = toProgress(current)
                    setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                        override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                            current = fromProgress(progress)
                            label.text = labelText(current)
                        }
                        override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                        override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                            LkrTuning.set(prefs, e, current)
                            label.text = labelText(current)
                        }
                    })
                }
                box.addView(slider)
                refreshers += {
                    current = LkrTuning.value(prefs, e) ?: e.min
                    slider.progress = toProgress(current)
                    label.text = labelText(current)
                }
            }
        }
        box.addView(TextView(this).apply {
            text = e.help
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
            setPadding(dp(12), 0, dp(12), dp(6))
        })
    }
    box.addView(p.kit.settingsButton("Reset LK-R Lite v2 Lab to defaults").apply {
        setOnClickListener {
            LkrTuning.resetAll(prefs)
            refreshers.forEach { it() }
            setStatus("LK-R LITE V2 LAB • DEFAULTS")
        }
    })
}
