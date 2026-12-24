// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_MAGNIFIER
import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_PEAKING_COLOR

import com.matthew.rawlens.MainActivity.Companion.KEY_FOCUS_PEAKING

import com.matthew.rawlens.MainActivity.Companion.LOCATION_PERMISSION

import com.matthew.rawlens.MainActivity.Companion.KEY_DNG_COMPRESSION

import com.matthew.rawlens.MainActivity.Companion.KEY_DNG_WRITER_BACKEND
import com.matthew.rawlens.MainActivity.Companion.KEY_OIS_MODE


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

/** DNG file rows (writer, compression, preview): on the Photo page, moved from General. */
internal fun MainActivity.addDngFileRows(kit: SettingsKit) {
    val content = kit.content
    content.addView(kit.sectionTitle("DNG files"))
        content.addView(Button(this).apply {
            fun refresh() { text = "DNG writer backend: ${dngWriterBackend().label}" }
            refresh()
            setOnClickListener {
                val entries = DngWriterBackend.entries.toTypedArray()
                val current = dngWriterBackend()
                RawLensDialogBuilder(this@addDngFileRows)
                    .setTitle("DNG writer backend")
                    .setSingleChoiceItems(entries.map { it.label }.toTypedArray(), current.ordinal) { dialog, which ->
                        val selected = entries[which]
                        lensPreferences().edit().putString(KEY_DNG_WRITER_BACKEND, selected.preferenceValue).apply()
                        setStatus("WRITER • ${selected.name}")
                        refresh()
                        dialog.dismiss()
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        content.addView(TextView(this).apply {
            tag = "settings-description"
            text = "Android DngCreator is the default. AUTO falls back to TinyDNG. Compatibility applies lens shading to single-frame Bayer pixels for editors such as RapidRAW: permanent correction, larger uncompressed 32-bit files, no JXL. It requires a shading map or shading already applied by the camera. It does not straighten distortion or change merged/AI DNG saves."
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
        })
        content.addView(Button(this).apply {
            fun refresh() { text = "DNG compression: ${dngCompression().label}" }
            refresh()
            setOnClickListener {
                val entries = DngCompression.entries.toTypedArray()
                val current = dngCompression()
                RawLensDialogBuilder(this@addDngFileRows)
                    .setTitle("DNG compression")
                    .setSingleChoiceItems(entries.map { it.label }.toTypedArray(), current.ordinal) { dialog, which ->
                        val selected = entries[which]
                        lensPreferences().edit().putString(KEY_DNG_COMPRESSION, selected.preferenceValue).apply()
                        setStatus("DNG • ${selected.name}")
                        refresh()
                        dialog.dismiss()
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
        content.addView(TextView(this).apply {
            tag = "settings-description"
            text = "Lossless JPEG uses standard DNG compression for Bayer DNGs, including packed captures and 16-bit HDR+ merges. " +
                "JXL stores the mosaic losslessly (DNG 1.7, like iPhone ProRAW) at roughly half the size. " +
                "Needs Lightroom / Adobe DNG Converter 16+ or Apple Photos — darktable and most LibRaw tools cannot read JXL DNGs yet. " +
                "Single-frame and HDR+ merged DNGs; packed, float, and linear DNGs do not use JXL. " +
                "Both compression formats preserve capture location."
            setTextColor(getColor(R.color.text_secondary))
            textSize = 11f
        })

        content.addView(SettingsSwitch(this).apply {
            text = "Lossless compression for linear DNGs"
            isChecked = lensPreferences().getBoolean(LinearRgbDngSaver.KEY_LOSSLESS_JPEG, false)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(LinearRgbDngSaver.KEY_LOSSLESS_JPEG, checked).apply()
            }
        })
        content.addView(kit.sectionDesc(
            "Uses lossless JPEG for MFSR v2 and LK-R Lite v2 DNGs. Leave off for the widest RAW editor compatibility."
        ))
        content.addView(SettingsSwitch(this).apply {
            text = "Compress large DNGs automatically"
            isChecked = LargeDngCompression.enabled(this@addDngFileRows)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(LargeDngCompression.KEY, checked).apply()
            }
        })
        content.addView(kit.sectionDesc(
            "DNGs of 40 MP and more (full-size lenses, 50 MP merges) that would be saved uncompressed get lossless JPEG " +
                "instead, about half the size, same pixels. A message says when it happens. Off keeps them uncompressed."
        ))
        content.addView(SettingsSwitch(this).apply {
            text = "Embed JPEG preview in DNGs"
            isChecked = DngPreview.enabled(this@addDngFileRows)
            setOnCheckedChangeListener { _, checked ->
                lensPreferences().edit().putBoolean(DngPreview.KEY, checked).apply()
            }
        })
        content.addView(kit.sectionDesc(
            "Adds a small, quickly developed JPEG that phone galleries show instead of the RAW. Off leaves it out of new " +
                "DNGs: apps then develop the RAW themselves, and some galleries show black or cannot open the file. " +
                "The RAW data is the same either way."
        ))

}

/** Backup, restore and reset all: on the Advanced page, moved from General. */
internal fun MainActivity.addSettingsBackupRows(kit: SettingsKit) {
    val content = kit.content
        content.addView(kit.sectionTitle("Settings backup"))
        content.addView(kit.sectionDesc("One JSON file with every setting: camera, JPEG, video, exposure, burst, denoise, lenses, DNG calibration, and PROGRAM profiles. Importing replaces all settings and asks for a restart."))
        content.addView(Button(this).apply {
            text = "Export settings to JSON"
            setOnClickListener { settingsTransfer.export() }
        })
        content.addView(Button(this).apply {
            text = "Import settings from JSON"
            setOnClickListener {
                RawLensDialogBuilder(this@addSettingsBackupRows)
                    .setTitle("Import settings?")
                    .setMessage("This replaces ALL current settings with the file contents. Export first to keep a backup.")
                    .setPositiveButton("Choose file") { _, _ -> settingsTransfer.import() }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        })
    content.addView(Button(this).apply {
        text = "Reset all settings"
        setOnClickListener {
            RawLensDialogBuilder(this@addSettingsBackupRows)
                .setTitle("Reset all settings?")
                .setMessage("Every setting returns to its default and the app restarts. Your lens selection, DNG calibration, vendor keys and PROGRAM profiles are kept. Export first to keep a backup.")
                .setPositiveButton("Reset") { _, _ -> settingsTransfer.resetAll() }
                .setNegativeButton("Cancel", null)
                .show()
        }
    })
}
