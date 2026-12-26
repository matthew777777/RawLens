// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_STAB_OUTPUT

import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_BINNING

import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_AUDIO

import com.matthew.rawlens.MainActivity.Companion.KEY_ENCODED_VIDEO_GAIN
import com.matthew.rawlens.MainActivity.Companion.KEY_ENCODED_VIDEO_SATURATION
import com.matthew.rawlens.MainActivity.Companion.KEY_ENCODED_VIDEO_VIBRANCE
import com.matthew.rawlens.MainActivity.Companion.KEY_ENCODED_VIDEO_BRILLIANCE

import com.matthew.rawlens.MainActivity.Companion.KEY_APV_QUALITY
import com.matthew.rawlens.MainActivity.Companion.KEY_CFHD_QUALITY
import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_CODEC
import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_BIT_DEPTH
import com.matthew.rawlens.MainActivity.Companion.KEY_HEVC_MASTER
import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_CUSTOM_BITRATE_MBPS
import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_DG_GUARD
import com.matthew.rawlens.MainActivity.Companion.KEY_VIDEO_DEMOSAIC

import com.matthew.rawlens.MainActivity.Companion.KEY_ENCODED_VIDEO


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

/** Settings → Video. Moved verbatim from MainActivity.showSettings (showVideoTab). */
internal fun MainActivity.showVideoSettings(p: SettingsPage) {
    val content = p.content
    fun sectionTitle(text: String): TextView = p.kit.sectionTitle(text)
    fun sectionDesc(text: String): TextView = p.kit.sectionDesc(text)
    fun polish() = p.kit.polish()
    fun markActive(active: Button) = p.markActive(active)
    val videoTab = p.tabs[2]
        content.removeAllViews()
        content.addView(sectionTitle("Recording monitor"))
        content.addView(Button(this).apply {
            fun refresh() { text = recordingTools.sleepSettingLabel() }
            refresh()
            setOnClickListener { recordingTools.chooseSleepDelay { refresh() } }
        })
        content.addView(sectionDesc("Preview sleep pauses monitoring and assist analysis during a take. Recording and audio continue. Tap the black preview to wake; the Preview button sleeps immediately. A/B focus: tap an empty mark to save, hold to replace, tap a saved mark to pull."))
        val rawCropRow = Button(this).apply {
            fun refresh() { text = "RAW video crop: ${videoCropShort()}" }
            refresh()
            visibility = if (encodedVideoEnabled) View.GONE else View.VISIBLE
            setOnClickListener {
                p.kit.pickByStepping("RAW video crop", VideoCrop.entries.map { videoCropShort(it) },
                    { videoCropShort() }, { cycleVideoCrop() }) { refresh() }
            }
        }
        content.addView(sectionTitle("Encoded video"))
        content.addView(SettingsSwitch(this).apply {
            text = "Record encoded video"
            setTextColor(getColor(R.color.text_primary))
            isEnabled = !videoRecording
            isChecked = encodedVideoEnabled
            setOnCheckedChangeListener { _, enabled ->
                setEncodedVideoMode(enabled)
                if (isChecked != encodedVideoEnabled) isChecked = encodedVideoEnabled
                rawCropRow.visibility = if (encodedVideoEnabled) View.GONE else View.VISIBLE
            }
        })
        content.addView(Button(this).apply {
            isEnabled = !videoRecording
            fun refresh() { text = "Encoded Video crop: ${encodedVideoCrop().label}" }
            refresh()
            setOnClickListener {
                p.kit.pickByStepping("Encoded Video crop", listOf(VideoCrop.WIDE_16_9, VideoCrop.OPEN_GATE, VideoCrop.SCOPE_2_39, VideoCrop.UNIVISIUM_2_00).map { it.label },
                    { encodedVideoCrop().label }, { cycleEncodedVideoCrop() }) { refresh() }
            }
        })
        content.addView(sectionDesc("HEVC 10-bit MP4 instead of RAW .craw: BT.709, ACES fitted BT.709, S-Log3, or HLG in this tab or under LOOK on the video screen. Selectable recording crop, live RAW viewfinder; sound follows the Sound toggle."))
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Output profile: ${encodedVideoProfile().description}"
            }
            refresh()
            setOnClickListener {
                p.kit.pickByStepping("Output profile", EncodedVideoProfile.entries.map { it.description },
                    { encodedVideoProfile().description }, { cycleEncodedVideoProfile() }) { refresh() }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Frame rate: ${encodedVideoFpsPref()}FPS"
            }
            refresh()
            setOnClickListener {
                p.kit.pickByStepping("Frame rate", videoFpsChoices().map { "${it}FPS" },
                    { "${encodedVideoFpsPref()}FPS" }, { cycleEncodedVideoFps() }) { refresh() }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                val res = encodedVideoResPref()
                text = "Resolution: ${res.width}x${res.height}"
            }
            refresh()
            setOnClickListener {
                fun sizeLabel(size: EncodedVideoProbe.EncodeSize) = "${size.width}x${size.height}"
                p.kit.pickByStepping("Resolution",
                    listOf("HD1080", "QHD1440", "UHD4K").map { sizeLabel(EncodedVideoProbe.encodeSizeForRes(it)) },
                    { sizeLabel(encodedVideoResPref()) }, { cycleEncodedVideoRes() }) { refresh() }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Codec: ${videoCodecPref().label}"
            }
            refresh()
            setOnClickListener {
                p.kit.choose("Codec", VideoCodec.offered(), videoCodecPref(), { it.label }) { next ->
                    lensPreferences().edit().putString(KEY_VIDEO_CODEC, next.name).apply()
                    refresh()
                    setStatus("ENCODED VIDEO CODEC • ${next.label} — NEXT TAKE")
                }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                text = "HEVC bit depth: ${videoBitDepthPref()}-bit" +
                    if (videoBitDepthPref() == 10 && EncodedVideoRecorder.Hevc10Quirk.hevc10Broken(this@apply.context))
                        " (8-bit used: 10-bit failed on this phone)" else ""
            }
            refresh()
            setOnClickListener {
                p.kit.choose("HEVC bit depth", listOf("10-bit", "8-bit"),
                    if (videoBitDepthPref() == 8) "8-bit" else "10-bit", { it }) { next ->
                    lensPreferences().edit().putInt(KEY_VIDEO_BIT_DEPTH, if (next == "8-bit") 8 else 10).apply()
                    // Picking 10-bit again = try it again (forget the learned failure).
                    if (next == "10-bit") EncodedVideoRecorder.Hevc10Quirk.clearHevc10Broken(this@apply.context)
                    refresh()
                    setStatus("HEVC BIT DEPTH • $next — NEXT TAKE")
                }
            }
        })
        content.addView(Button(this).apply {
            // Standard / Master (HEVC 10-bit) / Custom Mbps (HEVC + H.264; APV uses its QP).
            fun current(): String = when {
                videoCustomBitrateMbpsPref() > 0 -> "Custom (${videoCustomBitrateMbpsPref()} Mbps)"
                hevcMasterPref() -> "Master (150 Mbps at 4K, HEVC 10-bit)"
                else -> "Standard (75 Mbps at 4K)"
            }
            fun refresh() {
                text = "Video bitrate: ${current()}"
            }
            refresh()
            setOnClickListener {
                val options = listOf("Standard (75 Mbps at 4K)", "Master (150 Mbps at 4K, HEVC 10-bit)", "Custom…")
                val now = when {
                    videoCustomBitrateMbpsPref() > 0 -> 2
                    hevcMasterPref() -> 1
                    else -> 0
                }
                RawLensDialogBuilder(this@showVideoSettings).setTitle("Video bitrate")
                    .setSingleChoiceItems(options.toTypedArray(), now) { dialog, which ->
                    dialog.dismiss()
                    when (which) {
                        0, 1 -> {
                            lensPreferences().edit().putBoolean(KEY_HEVC_MASTER, which == 1)
                                .putInt(KEY_VIDEO_CUSTOM_BITRATE_MBPS, 0).apply()
                            refresh()
                            setStatus("VIDEO BITRATE • ${current()} — NEXT TAKE")
                        }
                        else -> {
                            val lo = EncodedVideoProbe.CUSTOM_MIN_MBPS
                            val hi = EncodedVideoProbe.CUSTOM_MAX_MBPS
                            val input = android.widget.EditText(this@showVideoSettings).apply {
                                inputType = android.text.InputType.TYPE_CLASS_NUMBER
                                isSingleLine = true
                                hint = "Mbps, $lo-$hi"
                                val cur = videoCustomBitrateMbpsPref()
                                setText(if (cur > 0) cur.toString() else "")
                            }
                            RawLensDialogBuilder(this@showVideoSettings)
                                .setTitle("Custom bitrate (Mbps)")
                                .setMessage("Used for every resolution with HEVC and H.264 (APV uses its quality setting). " +
                                    "$lo-$hi Mbps. Rates above what the phone advertises may make the encoder refuse the take.")
                                .setView(input)
                                .setPositiveButton("Apply") { _, _ ->
                                    val v = input.text.toString().trim().toIntOrNull()
                                    if (v != null && v > 0) {
                                        lensPreferences().edit()
                                            .putInt(KEY_VIDEO_CUSTOM_BITRATE_MBPS, v.coerceIn(lo, hi)).apply()
                                        refresh()
                                        setStatus("VIDEO BITRATE • ${current()} — NEXT TAKE")
                                    }
                                }
                                .setNegativeButton("Cancel", null)
                                .show()
                        }
                    }
                    }
                    .setNegativeButton("Cancel", null).show()
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                val q = apvQualityPref()
                text = "APV quality: ${q.label} (QP ${q.qp})"
            }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("APV quality", apvQualityPref(), { "${it.label} (QP ${it.qp})" }) { next ->
                    lensPreferences().edit().putString(KEY_APV_QUALITY, next.name).apply()
                    refresh()
                    setStatus("APV QUALITY • ${next.label} — NEXT TAKE")
                }
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                text = "CineForm quality: ${cfhdQualityPref().label}"
            }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("CineForm quality", cfhdQualityPref(), { it.label }) { next ->
                    lensPreferences().edit().putString(KEY_CFHD_QUALITY, next.name).apply()
                    refresh()
                    setStatus("CINEFORM QUALITY • ${next.label} — NEXT TAKE")
                }
            }
        })
        content.addView(sectionDesc("HEVC is the default: small files, plays everywhere; 10-bit keeps the most grading room, 8-bit SDR (BT.709 only) helps phones whose encoder refuses 10-bit. H.264 is always 8-bit and plays on anything. APV is intra-only 10-bit 4:2:2 for grading (every frame cuts cleanly), encoded on the GPU by RawLens itself, so it works on any Vulkan phone. Files are several times larger (about 300-600 Mbps at 4K30 on High) and need FFmpeg 8+ or a recent editor to play. Chroma is 4:2:0 from the camera pipeline, stored as 4:2:2. CineForm is GoPro's intra-only 10-bit 4:2:2 wavelet codec, also encoded on the GPU by RawLens, saved as .mov: it opens in DaVinci Resolve, Premiere, Final Cut and FFmpeg. Constant quality (Film Scan 1 is the default; Film Scan 2/3 are larger, Low-High smaller), so file size follows the picture: about 350-400 Mbps at 1080p30 and 1.5 Gbps at 4K30 on Film Scan 1. 4K needs a fast GPU and fast storage; 1080p and 1440p suit most phones. No stabilized copy is made for CineForm takes."))
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Demosaic: ${videoDemosaic().label}"
            }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("Demosaic", videoDemosaic(), { it.label }) { next ->
                    lensPreferences().edit().putString(KEY_VIDEO_DEMOSAIC, next.name).apply()
                    refresh()
                    setStatus("ENCODED VIDEO DEMOSAIC • ${next.label} — NEXT TAKE")
                }
            }
        })
        content.addView(p.kit.settingsCheck("DualGreen false-colour guard", videoDualGreenGuardPref()).apply {
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(KEY_VIDEO_DG_GUARD, checked).apply()
                setStatus("DUALGREEN FALSE-COLOUR GUARD • ${if (checked) "ON" else "OFF"} — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("DualGreen is the default video demosaic: an edge-aware, ratio-corrected green gives crisper fine detail and far fewer zipper/maze edges than MHC. The false-colour guard removes the coloured specks that Quad Bayer sensors leave on leaves and branches. DualGreen falls back to MHC on GPUs that cannot run it. MHC is the previous demosaic. Super pixel bins each 2x2 Bayer quad into one pixel: faster processing with half the detail. The former video RCD backend has been removed; saved RCD choices use DualGreen."))
        var encodedVideoGainEv = encodedVideoGainPref()
        val encodedVideoGainLabel = TextView(this).apply {
            text = encodedVideoGainText(encodedVideoGainEv)
            setTextColor(getColor(R.color.text_primary))
            textSize = 14f
            setPadding(dp(12), dp(4), dp(12), 0)
        }
        content.addView(encodedVideoGainLabel)
        content.addView(SettingsSlider(this).apply {
            max = 60 // -2.0..+4.0 EV stops in 0.1 steps, shown as ×gain
            progress = ((encodedVideoGainEv + 2f) * 10).toInt().coerceIn(0, max)
            setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    encodedVideoGainEv = progress / 10f - 2f
                    encodedVideoGainLabel.text = encodedVideoGainText(encodedVideoGainEv)
                    // Live: the camera thread reads exposureEv per frame.
                    encodedVideoRecorder?.exposureEv = encodedVideoGainEv
                    refreshVideoLook(videoLook().copy(gainEv = encodedVideoGainEv))
                }
                override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                    lensPreferences().edit().putFloat(KEY_ENCODED_VIDEO_GAIN, encodedVideoGainEv).apply()
                    setStatus("GAIN • ${formatEncodedVideoGain(encodedVideoGainEv)}")
                }
            })
        })
        content.addView(sectionDesc("Digital gain folded into the grade (×1.0 = neutral): brightens the encoded image without touching sensor exposure. Applies live, including mid-take."))
        // Saturation 0..2 (1 neutral) and vibrance -1..+1 (0 neutral), 0.05 steps.
        // Phones ship different color calibration, so the static CCM can land
        // flat on some; these tune the look per device. Live, including mid-take.
        fun gradeSlider(name: String, key: String, initial: Float, min: Float, maxValue: Float,
                        apply: (VideoLook, Float) -> VideoLook) {
            var value = initial
            fun text(v: Float) = "Encoded Video $name: " + String.format(java.util.Locale.US, "%.2f", v)
            val label = TextView(this).apply {
                text = text(value)
                setTextColor(getColor(R.color.text_primary))
                textSize = 14f
                setPadding(dp(12), dp(4), dp(12), 0)
            }
            content.addView(label)
            content.addView(SettingsSlider(this).apply {
                max = ((maxValue - min) * 20f).toInt()
                progress = ((value - min) * 20f).toInt().coerceIn(0, max)
                setOnSettingsSliderChangeListener(object : SettingsSlider.OnSettingsSliderChangeListener {
                    override fun onProgressChanged(seekBar: SettingsSlider, progress: Int, fromUser: Boolean) {
                        if (!fromUser) return
                        value = min + progress / 20f
                        label.text = text(value)
                        refreshVideoLook(apply(videoLook(), value))
                    }
                    override fun onStartTrackingTouch(seekBar: SettingsSlider) = Unit
                    override fun onStopTrackingTouch(seekBar: SettingsSlider) {
                        lensPreferences().edit().putFloat(key, value).apply()
                        setStatus("${name.uppercase()} • " + String.format(java.util.Locale.US, "%.2f", value))
                    }
                })
            })
        }
        gradeSlider("saturation", KEY_ENCODED_VIDEO_SATURATION, encodedVideoSaturationPref(), 0f, 2f) { l, v -> l.copy(saturation = v) }
        gradeSlider("vibrance", KEY_ENCODED_VIDEO_VIBRANCE, encodedVideoVibrancePref(), -1f, 1f) { l, v -> l.copy(vibrance = v) }
        gradeSlider("brilliance", KEY_ENCODED_VIDEO_BRILLIANCE, encodedVideoBrilliancePref(), -1f, 1f) { l, v -> l.copy(brilliance = v) }
        content.addView(sectionDesc("Saturation scales all color about luma (1.00 = neutral). Vibrance boosts muted colors more than already-saturated ones (0.00 = neutral). Brilliance lifts shadows, holds highlights and adds midtone contrast for a less flat look (0.00 = neutral). Different phones calibrate color differently; tune per device. Applies live, including mid-take."))
        content.addView(sectionTitle("Encoder and file"))
        fun encoding() = VideoEncodingOptions.load(lensPreferences())
        content.addView(p.kit.settingsCheck("Real capture timing", encoding().realTiming).apply {
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(VideoEncodingOptions.KEY_REAL_TIMING, checked).apply()
                setStatus("REAL CAPTURE TIMING • ${if (checked) "ON" else "OFF"} — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("Real capture timing, all codecs. On: every frame is stored with the moment the sensor took it, so movement keeps its true timing even when the camera slows down in the dark or skips a frame. Off: frames are evenly spaced, which editing programs handle best."))
        content.addView(p.kit.settingsCheck("Full-range levels", encoding().fullRange).apply {
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(VideoEncodingOptions.KEY_FULL_RANGE, checked).apply()
                setStatus("FULL-RANGE LEVELS • ${if (checked) "ON" else "OFF"} — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("Full-range levels, HEVC and H.264. Uses all brightness steps the file has room for, about 17 % more than normal video levels: a little more room for grading. Players and editors that ignore the file's note about it show too much contrast, with crushed shadows and highlights. Leave it off for sharing."))
        content.addView(Button(this).apply {
            fun refresh() { text = "Key frame every: ${VideoEncodingOptions.keyFrameLabel(encoding().keyFrameS)}" }
            refresh()
            setOnClickListener {
                val input = android.widget.EditText(this@showVideoSettings).apply {
                    inputType = android.text.InputType.TYPE_CLASS_NUMBER or android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL
                    // Some keyboards write the decimal point as a comma.
                    keyListener = android.text.method.DigitsKeyListener.getInstance("0123456789.,")
                    isSingleLine = true
                    hint = "Seconds, 0-60"
                    setText(VideoEncodingOptions.keyFrameNumber(encoding().keyFrameS))
                    setSelectAllOnFocus(true)
                }
                RawLensDialogBuilder(this@showVideoSettings).setTitle("Key frame every (seconds)")
                    .setMessage("Any number from 0 to 60, for example 0.5. 0 makes every frame a key frame.")
                    .setView(input)
                    .setPositiveButton("Apply") { _, _ ->
                        VideoEncodingOptions.parseKeyFrame(input.text.toString())?.let { next ->
                            lensPreferences().edit().putFloat(VideoEncodingOptions.KEY_KEY_FRAME_S, next).apply()
                            refresh()
                            setStatus("KEY FRAME EVERY • ${VideoEncodingOptions.keyFrameLabel(next)} — NEXT TAKE")
                        }
                    }
                    .setNegativeButton("Cancel", null).show()
            }
        })
        content.addView(sectionDesc("Key frames, HEVC and H.264. A key frame is a complete picture; the frames between them store only what changed. Shorter gaps make scrubbing and cutting smoother, longer gaps leave more of the bitrate for detail. With every frame a key frame, raise the video bitrate."))
        content.addView(Button(this).apply {
            fun refresh() { text = "H.264 profile: ${encoding().avcProfile.label}" }
            refresh()
            setOnClickListener {
                p.kit.chooseEnum("H.264 profile", encoding().avcProfile, { it.label }) { next ->
                    lensPreferences().edit().putString(VideoEncodingOptions.KEY_AVC_PROFILE, next.name).apply()
                    refresh()
                    setStatus("H.264 PROFILE • ${next.label} — NEXT TAKE")
                }
            }
        })
        content.addView(sectionDesc("H.264 profile. High looks better at the same file size and plays on nearly everything. Main is for old players and TVs. HEVC has no such choice: its profile follows the bit depth."))
        content.addView(p.kit.settingsCheck("Direct to encoder", encoding().direct).apply {
            setOnCheckedChangeListener { _, checked ->
                if (checked) EncoderMemory.forgetDirectFailures(this@showVideoSettings)
                lensPreferences().edit().putBoolean(VideoEncodingOptions.KEY_DIRECT, checked).apply()
                setStatus("DIRECT TO ENCODER • ${if (checked) "ON" else "OFF"} — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("Direct to encoder, HEVC and H.264. The graphics chip writes each frame straight into the encoder's memory, so nothing is copied on the way: fewer dropped frames and less battery. RawLens tests this once on your phone and copies the frames if the test fails, or if it stops working during a recording. Turn it off if recordings look broken."))
        content.addView(sectionTitle("Monitoring & LUTs"))
        content.addView(sectionDesc("ACES fitted is a baked filmic approximation in Rec.709 gamma 2.4, not ACES scene data. S-Log3 uses S-Gamut3.Cine primaries; interpret data levels as Video/limited."))
        content.addView(Button(this).apply {
            text = "Choose S-Log3 LUT"
            isEnabled = !videoRecording
            setOnClickListener { chooseEncodedVideoMonitorLut() }
        })
        content.addView(Button(this).apply {
            text = "Import LUT (.cube)"
            isEnabled = !videoRecording
            setOnClickListener { pickEncodedVideoLut() }
        })
        content.addView(Button(this).apply {
            text = "Selected LUT intensity"
            isEnabled = !videoRecording
            setOnClickListener {
                val library = EncodedVideoLutLibrary(this@showVideoSettings)
                RawLensDialogBuilder(this@showVideoSettings).setTitle(library.label())
                    .setSingleChoiceItems(arrayOf("0%", "25%", "50%", "75%", "100%"),
                        (library.intensity * 4).toInt()) { dialog, which ->
                        library.intensity = which / 4f
                        refreshVideoLook()
                        dialog.dismiss()
                    }.setNegativeButton("Close", null).show()
            }
        })
        content.addView(Button(this).apply {
            text = "Remove imported LUT"
            isEnabled = !videoRecording
            setOnClickListener { removeEncodedVideoMonitorLut() }
        })
        content.addView(SettingsSwitch(this).apply {
            text = "Bake LUT into S-Log3 recordings"
            setTextColor(getColor(R.color.text_primary))
            isEnabled = !videoRecording
            isChecked = EncodedVideoLutLibrary(this@showVideoSettings).bakeIntoRecording
            setOnCheckedChangeListener { _, checked ->
                EncodedVideoLutLibrary(this@showVideoSettings).bakeIntoRecording = checked
            }
        })
        content.addView(sectionDesc("With baking off, the take monitor shows the selected assist/LUT and the MP4 stays S-Gamut3.Cine/S-Log3. With baking on, select an imported S-Gamut3.Cine/S-Log3-to-Rec.709 cube; its look is saved in a _LUT709 MP4 and the monitor shows that output. Other profiles ignore this option. The built-in assist is monitor-only. Extract ZIP packs before importing. No Sony LUTs are bundled."))
        content.addView(sectionTitle("Audio"))
        content.addView(SettingsSwitch(this).apply {
            text = "Video sound"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true)
            setOnCheckedChangeListener { button, enabled ->
                if (enabled == lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true)) return@setOnCheckedChangeListener
                toggleVideoSound()
                button.isChecked = lensPreferences().getBoolean(KEY_VIDEO_AUDIO, true)
            }
        })
        content.addView(SettingsSwitch(this).apply {
            text = "Uncompressed audio (PCM)"
            setTextColor(getColor(R.color.text_primary))
            isEnabled = !videoRecording
            isChecked = lensPreferences().getBoolean(MainActivity.KEY_VIDEO_AUDIO_PCM, false)
            setOnCheckedChangeListener { _, on ->
                lensPreferences().edit().putBoolean(MainActivity.KEY_VIDEO_AUDIO_PCM, on).apply()
                setStatus(if (on) "AUDIO • UNCOMPRESSED PCM — NEXT TAKE" else "AUDIO • AAC — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("Encoded video only. On: 48 kHz 16-bit stereo PCM in the MP4, no compression, for editing. Off (default): AAC, which social apps accept; some uploaders lose the sound of PCM files."))
        content.addView(sectionTitle("RAW Video"))
        content.addView(Button(this).apply {
            isEnabled = !videoRecording && videoRecorder == null && encodedVideoRecorder == null
            fun refresh() { text = "RAW frame rate: ${rawVideoFrameRateLabel()}" }
            refresh()
            setOnClickListener { chooseRawVideoFrameRate { refresh() } }
        })
        content.addView(sectionDesc("Sets the per-lens RAW AE frame-rate range shared with Vendor keys and restarts the camera immediately. Fixed ranges such as 30,30 or 60,60 are preferred when advertised. Actual cadence depends on sensor readout and exposure."))
        content.addView(Button(this).apply {
            isEnabled = !videoRecording
            fun refresh() {
                text = "Compression: " + CrawWriter.codecDisplayName(
                    CrawWriter.normalizeCodec(lensPreferences().getInt(MainActivity.KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC)))
            }
            refresh()
            setOnClickListener {
                val current = CrawWriter.normalizeCodec(lensPreferences().getInt(MainActivity.KEY_VIDEO_CRAW_CODEC, CrawWriter.DEFAULT_CODEC))
                p.kit.choose("Compression", CrawWriter.menuCodecs,
                    current, { CrawWriter.codecDisplayName(it) }) { next ->
                    lensPreferences().edit().putInt(MainActivity.KEY_VIDEO_CRAW_CODEC, next).apply()
                    if (next == CrawWriter.CODEC_AUTO) measureCrawAuto(0L)
                    refreshVideoSensorInfo()
                    refresh()
                }
            }
        })
        content.addView(sectionDesc("CRAW Live is the fastest. CRAW Dense makes smaller files and needs about twice the CPU; opening them needs a reader with codec 5. Both keep every RAW sample exactly. CRAW Live VL is visually lossless: it rounds away part of the sensor noise it measures while recording, so files shrink most at high ISO; opening them needs a reader with codec 6. RAW Lite is experimental and lossy: the video chip compresses the RAW, which makes the smallest files but softens grain and the finest texture. It records only as much of the sensor as the chip can take, shown by frame lines, and its files need converting in Cinematic RAW Studio before editing. CRAW Auto, the default, measures this phone and uses the smallest lossless files it can record in time for the size and frame rate. Applies to the next take." +
            (CrawAuto.describe()?.let { " On this phone: $it." } ?: "")))
        content.addView(rawCropRow)
        content.addView(sectionDesc("Turn off encoded video to change the RAW video crop."))
        content.addView(SettingsSwitch(this).apply {
            text = "Binning (half resolution)"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(KEY_VIDEO_BINNING, MainActivity.VIDEO_BINNING_DEFAULT)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(KEY_VIDEO_BINNING, enabled).apply()
                if (isVideoMode && !videoRecording) refreshVideoSensorInfo()
                updateQuickControls()
                setStatus(if (enabled) "BINNING ON — NEXT TAKE" else "BINNING OFF")
            }
        })
        content.addView(Button(this).apply {
            fun refresh() {
                val cfaMode = lensPreferences().getString(MainActivity.KEY_VIDEO_BINNING_MODE, MainActivity.BINNING_RGB) == MainActivity.BINNING_CFA
                text = if (cfaMode) "Binning output: CFA (cheap)" else "Binning output: RGB (best)"
            }
            refresh()
            setOnClickListener {
                val cfaMode = lensPreferences().getString(MainActivity.KEY_VIDEO_BINNING_MODE, MainActivity.BINNING_RGB) == MainActivity.BINNING_CFA
                p.kit.choose("Binning output", listOf(false, true), cfaMode,
                    { if (it) "CFA (cheap)" else "RGB (best)" }) { cfa ->
                    lensPreferences().edit().putString(MainActivity.KEY_VIDEO_BINNING_MODE,
                        if (cfa) MainActivity.BINNING_CFA else MainActivity.BINNING_RGB).apply()
                    refresh()
                }
            }
        })
        content.addView(sectionDesc("RGB (best): each 2x2 block is demosaiced once on the phone (edge-directed), so editors never re-demosaic a binned mosaic: no magenta/green fringes, ~90 % of full-res detail. CFA (cheap): half-res Bayer remosaiced from the RGB bin (as camera ISPs rescale raw), a quarter of the samples of RGB and smaller files; any half-res mosaic still fringes a little once your editor demosaics it. Applies to the next take; N/A in Encoded Video."))
        content.addView(SettingsSwitch(this).apply {
            text = "DCT denoise"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(MainActivity.KEY_VIDEO_RAW_DCT_DENOISE, false)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(MainActivity.KEY_VIDEO_RAW_DCT_DENOISE, enabled).apply()
                setStatus(if (enabled) "DCT DENOISE ON — NEXT TAKE" else "DCT DENOISE OFF")
            }
        })
        content.addView(sectionDesc("Temporal + spatial 4x4 DCT Wiener on the GPU, applied to the Bayer data before it is written to .craw. Noise is measured from the frames themselves. The denoise is baked into the file. Off by default; applies to the next take; N/A in Encoded Video."))
        content.addView(SettingsSwitch(this).apply {
            text = "Save Gyroflow file (.gcsv)"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(MainActivity.KEY_VIDEO_RAW_GCSV, true)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(MainActivity.KEY_VIDEO_RAW_GCSV, enabled).apply()
                setStatus(if (enabled) "GYROFLOW FILE ON" else "GYROFLOW FILE OFF")
            }
        })
        content.addView(sectionDesc("Writes <take>.gcsv next to each .craw so Gyroflow can stabilize it directly. Gyro is always stored inside the .craw too, so the desktop decoder can rebuild the .gcsv later. On by default; N/A in Encoded Video."))
        content.addView(sectionTitle("Notifications"))
        content.addView(SettingsSwitch(this).apply {
            text = "Do Not Disturb while recording"
            setTextColor(getColor(R.color.text_primary))
            isEnabled = !videoRecording
            isChecked = RecordingQuiet.enabled(this@showVideoSettings)
            setOnCheckedChangeListener { _, on ->
                lensPreferences().edit().putBoolean(RecordingQuiet.KEY, on).apply()
                if (on && !RecordingQuiet.granted(this@showVideoSettings)) {
                    setStatus("ALLOW DO NOT DISTURB ACCESS FOR RAWLENS")
                    try {
                        startActivity(android.content.Intent(android.provider.Settings.ACTION_NOTIFICATION_POLICY_ACCESS_SETTINGS))
                    } catch (_: Exception) { setStatus("DO NOT DISTURB SETTINGS UNAVAILABLE") }
                } else setStatus(if (on) "DO NOT DISTURB IN TAKES" else "NOTIFICATIONS ON IN TAKES")
            }
        })
        content.addView(sectionDesc("Notification banners use the GPU and can cost recorded frames. On: RawLens turns on its own Do Not Disturb rule at REC and ends it at stop; calls and alarms still come through, and your own Do Not Disturb settings stay as they are. Needs Do Not Disturb access for RawLens, which Android asks for once. RAW and Encoded Video."))
        content.addView(sectionTitle("Locks on record"))
        content.addView(SettingsSwitch(this).apply {
            text = "Lock exposure on record"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(VideoRecordLocks.KEY_LOCK_EXPOSURE, false)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(VideoRecordLocks.KEY_LOCK_EXPOSURE, enabled).apply()
                setStatus(if (enabled) "AE LOCK ON RECORD" else "AE CONTINUOUS IN TAKES")
            }
        })
        content.addView(SettingsSwitch(this).apply {
            text = "Lock white balance on record"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(VideoRecordLocks.KEY_LOCK_WB, false)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(VideoRecordLocks.KEY_LOCK_WB, enabled).apply()
                setStatus(if (enabled) "AWB LOCK ON RECORD" else "AWB CONTINUOUS IN TAKES")
            }
        })
        content.addView(SettingsSwitch(this).apply {
            text = "Lock focus on record"
            setTextColor(getColor(R.color.text_primary))
            isChecked = lensPreferences().getBoolean(VideoRecordLocks.KEY_LOCK_FOCUS, false)
            setOnCheckedChangeListener { _, enabled ->
                lensPreferences().edit().putBoolean(VideoRecordLocks.KEY_LOCK_FOCUS, enabled).apply()
                setStatus(if (enabled) "AF LOCK ON RECORD" else "AF CONTINUOUS IN TAKES")
            }
        })
        content.addView(sectionDesc("Freeze the preview AE/AWB/AF at REC (manual tiles always hold). Off = continuous auto during takes. SS/ISO/WB/focus/EV tiles stay live before and during takes."))
        content.addView(sectionTitle("Stabilization"))
        content.addView(Button(this).apply {
            fun refresh() {
                text = "Stabilization: ${stabOutputMode().label.uppercase(Locale.US)}"
            }
            refresh()
            isEnabled = !videoRecording
            setOnClickListener {
                val next = stabOutputMode().next()
                lensPreferences().edit().putString(KEY_VIDEO_STAB_OUTPUT, next.name).apply()
                refresh()
                setStatus("STABILIZATION • ${next.label.uppercase(Locale.US)} — NEXT TAKE")
            }
        })
        content.addView(sectionDesc("Live stabilizes while you record: one file, finished when you stop, cropped 8 % per side. It uses the gyro and the picture, and looks up to a second ahead, so it needs some free memory. The other two choices make a stabilized copy (_STAB.mp4) after the take instead; any failure keeps the original."))

        content.addView(sectionTitle("Recording folder"))
        recordingFolderSettingsStatus = sectionDesc(recordingFolderText()).also { it.tag = "settings-status"; content.addView(it) }
        content.addView(sectionDesc("Record directly to Documents, DCIM, or a connected USB drive. One file is written in the selected folder, with no export copy. With no folder selected, record directly to Downloads/RawLens. Reconnect an unavailable drive before recording."))
        content.addView(Button(this).apply {
            text = "Choose recording folder"
            isEnabled = !videoRecording
            setOnClickListener { pickRecordingFolder() }
        })
        content.addView(Button(this).apply {
            text = "Use Downloads/RawLens"
            isEnabled = !videoRecording
            setOnClickListener {
                RecordingFolderAccess.clear(this@showVideoSettings)
                recordingFolderSettingsStatus?.text = recordingFolderText()
            }
        })
        content.addView(Button(this).apply {
            text = "Recover older RAW recordings"
            isEnabled = !videoRecording
            setOnClickListener { runVideoExportRetry() }
        })
        markActive(videoTab)
        polish()
        // The page keeps what you set per shoot (resolution, frame rate, codec, sound,
        // stabilisation); encoder tuning goes behind one row.
        p.kit.collapseRows("Encoding quality", "Bitrate, bit depth, crop, profile, demosaic",
            "Encoded Video crop:", "Output profile:", "HEVC bit depth:", "Video bitrate:", "APV quality:",
            "Demosaic:", "DualGreen false-colour guard")
        p.kit.dropEmptySections()
        p.kit.collapseSection("Encoder and file", "Encoder and file", "Frame timing, levels, key frames, H.264 profile")
        p.kit.collapseSection("Monitoring & LUTs", "Monitoring & LUTs", "S-Log3 assist and LUT settings")
        p.kit.collapseSection("RAW Video", "RAW video", "CRAW compression, crop and capture options")
        p.kit.collapseSection("Locks on record", "Locks on record", "Exposure, white balance and focus")
        p.kit.collapseSection("Recording folder", "Recording folder", "Storage and recovery")
}
