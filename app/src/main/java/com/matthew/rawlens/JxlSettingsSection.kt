// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.widget.Button
import android.widget.TextView

internal fun SettingsKit.showJxlSettings(
    initial: JxlOutputSettings,
    setStatus: (String) -> Unit = {},
    applySettings: (JxlOutputSettings) -> Boolean,
) {
    val kit = this
    var currentJxlSettings = initial
    var refreshDependentControls: () -> Unit = {}
    fun applyJxlOutputSettings(settings: JxlOutputSettings): Boolean {
        val resolved = settings.resolved()
        if (!applySettings(resolved)) return false
        currentJxlSettings = resolved
        refreshDependentControls()
        return true
    }
    if (!NativeJxlEncoder.isAvailable()) {
        kit.content.addView(kit.sectionDesc("The JXL encoder is unavailable in this build."))
    }
    kit.content.addView(Button(activity).apply {
        fun refresh() {
            text = "HDR transfer: ${currentJxlSettings.hdrTransfer.label}"
        }
        refresh()
        setOnClickListener { kit.chooseEnum("HDR transfer", currentJxlSettings.hdrTransfer, { it.label }) { picked ->
            if (applyJxlOutputSettings(currentJxlSettings.copy(hdrTransfer = picked))) {
                refresh()
                setStatus("JXL TRANSFER • ${currentJxlSettings.hdrTransfer.label}")
            }
        } }
    })
    kit.content.addView(kit.sectionDesc("SDR is the classic still. HDR PQ keeps scene highlights above SDR white as true HDR (ST2084, 10+ bit, needs an HDR display); the AgX look stays shared."))
    kit.content.addView(kit.sectionDesc("Stills carry EXIF/XMP: Ultra HDR gainmaps apply to JPEG output only, and the AgX photo look below is shared."))
    // Declared pixel-type-first: the depth cycler below toggles its
    // visibility (darktable shows it for 16-bit only).
    val pixelTypeButton = Button(activity).apply {
        fun refresh() {
            text = "JXL pixel type: ${currentJxlSettings.pixelType.label}"
        }
        refresh()
        visibility =
            if (currentJxlSettings.bitDepth == JxlBitDepth.BIT_16) Button.VISIBLE
            else Button.GONE
        setOnClickListener { kit.chooseEnum("JXL pixel type", currentJxlSettings.pixelType, { it.label }) { picked ->
            if (applyJxlOutputSettings(currentJxlSettings.copy(pixelType = picked))) {
                refresh()
                setStatus("JXL PIXEL TYPE • ${currentJxlSettings.pixelType.label}")
            }
        } }
    }
    val depthButton = Button(activity).apply {
        fun refresh() {
            text = "JXL bit depth: ${currentJxlSettings.bitDepth.label}"
        }
        refresh()
        setOnClickListener { kit.chooseEnum("JXL bit depth", currentJxlSettings.bitDepth, { it.label }) { picked ->
            if (applyJxlOutputSettings(currentJxlSettings.copy(bitDepth = picked))) {
                refresh()
                pixelTypeButton.visibility =
                    if (currentJxlSettings.bitDepth == JxlBitDepth.BIT_16) Button.VISIBLE
                    else Button.GONE
                setStatus("JXL DEPTH • ${currentJxlSettings.bitDepth.label}")
            }
        } }
    }
    kit.content.addView(depthButton)
    kit.content.addView(pixelTypeButton)
    kit.content.addView(kit.sectionDesc("Pixel type applies to 16-bit only (darktable parity): unsigned integer, or half-precision float. 32-bit is always float."))
    fun jxlQualityLabel(quality: Int): String =
        if (currentJxlSettings.copy(quality = quality).isLossless) "JXL quality: lossless" else "JXL quality: $quality%"
    var jxlQuality = currentJxlSettings.quality.coerceIn(
        JxlOutputSettings.MIN_QUALITY, JxlOutputSettings.MAX_QUALITY
    )
    val jxlQualityLabel = TextView(activity).apply {
        text = jxlQualityLabel(jxlQuality)
        setTextColor(activity.getColor(R.color.text_primary))
        textSize = 14f
        setPadding(kit.dp(12), kit.dp(8), kit.dp(12), 0)
    }
    refreshDependentControls = {
        depthButton.text = "JXL bit depth: ${currentJxlSettings.bitDepth.label}"
        pixelTypeButton.text = "JXL pixel type: ${currentJxlSettings.pixelType.label}"
        pixelTypeButton.visibility = if (currentJxlSettings.bitDepth == JxlBitDepth.BIT_16) Button.VISIBLE else Button.GONE
        jxlQualityLabel.text = jxlQualityLabel(jxlQuality)
    }
    kit.content.addView(jxlQualityLabel)
    kit.content.addView(SettingsSlider(activity).apply {
        max = JxlOutputSettings.MAX_QUALITY - JxlOutputSettings.MIN_QUALITY
        progress = jxlQuality - JxlOutputSettings.MIN_QUALITY
        setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
            override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                jxlQuality = progress + JxlOutputSettings.MIN_QUALITY
                jxlQualityLabel.text = jxlQualityLabel(jxlQuality)
            }
            override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
            override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                if (applyJxlOutputSettings(currentJxlSettings.copy(quality = jxlQuality))) {
                    setStatus(
                        if (currentJxlSettings.isLossless) "JXL QUALITY • LOSSLESS"
                        else "JXL QUALITY • $jxlQuality%"
                    )
                } else {
                    jxlQuality = currentJxlSettings.quality
                    seekBar.progress = jxlQuality - JxlOutputSettings.MIN_QUALITY
                }
            }
        })
    })
    fun addJxlSlider(
        title: String,
        maximum: Int,
        initial: Int,
        format: (Int) -> String,
        update: (JxlOutputSettings, Int) -> JxlOutputSettings,
        status: (Int) -> String
    ) {
        var selected = initial.coerceIn(0, maximum)
        val label = TextView(activity).apply {
            text = "$title: ${format(selected)}"
            setTextColor(activity.getColor(R.color.text_primary))
            textSize = 14f
            setPadding(kit.dp(12), kit.dp(8), kit.dp(12), 0)
        }
        kit.content.addView(label)
        kit.content.addView(SettingsSlider(activity).apply {
            max = maximum
            progress = selected
            setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                override fun onProgressChanged(
                    seekBar: SettingsSlider,
                    progress: Int,
                    fromUser: Boolean
                ) {
                    selected = progress
                    label.text = "$title: ${format(selected)}"
                }

                override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit

                override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                    if (applyJxlOutputSettings(update(currentJxlSettings, selected))) {
                        setStatus(status(selected))
                    } else {
                        selected = initial.coerceIn(0, maximum)
                        seekBar.progress = selected
                    }
                }
            })
        })
    }
    addJxlSlider(
        "JXL encoding effort", 8, currentJxlSettings.effort - 1,
        { "${it + 1}" },
        { settings, value -> settings.copy(effort = value + 1) },
        { "JXL EFFORT • ${it + 1}" }
    )
    addJxlSlider(
        "JXL decoding speed", 4, currentJxlSettings.decodingSpeed,
        { "$it" },
        { settings, value -> settings.copy(decodingSpeed = value) },
        { "JXL DECODING SPEED • $it" }
    )
    kit.content.addView(SettingsSwitch(activity).apply {
        text = "Display P3 JXL"
        setTextColor(activity.getColor(R.color.text_primary))
        isChecked = currentJxlSettings.displayP3
        setOnCheckedChangeListener { button, enabled ->
            if (enabled == currentJxlSettings.displayP3) return@setOnCheckedChangeListener
            if (!applyJxlOutputSettings(currentJxlSettings.copy(displayP3 = enabled))) {
                button.isChecked = currentJxlSettings.displayP3
            }
        }
    })
}
