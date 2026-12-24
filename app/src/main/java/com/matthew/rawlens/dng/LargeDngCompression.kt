// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Large DNGs (50 MP class and up: full-size lenses, 50 MP merges) get lossless JPEG compression automatically
 * when the user has not chosen one, so a 300-600 MB file becomes roughly half. Settings -> General ->
 * "Compress large DNGs automatically" turns it off; the first time it applies in a session a toast says so.
 */
internal object LargeDngCompression {
    const val KEY = "dng_auto_compress_large"
    /** Output pixels from which a DNG counts as large. */
    const val THRESHOLD_PX = 40_000_000L
    private val noticed = AtomicBoolean(false)

    fun enabled(context: Context): Boolean =
        context.getSharedPreferences(SettingsBackup.STORE_MAIN, Context.MODE_PRIVATE).getBoolean(KEY, true)

    /** True when a [pixels] DNG the user left uncompressed should be written with lossless JPEG. */
    fun applies(context: Context, pixels: Long, userCompressed: Boolean): Boolean {
        if (userCompressed || pixels < THRESHOLD_PX || !enabled(context)) return false
        android.util.Log.i("RawLensCamera", "large DNG (${pixels / 1_000_000} MP): lossless JPEG compression on automatically")
        if (noticed.compareAndSet(false, true)) {
            val app = context.applicationContext
            Handler(Looper.getMainLooper()).post {
                Toast.makeText(app, Localization.text("Large DNG: lossless JPEG compression turned on automatically. " +
                    "Turn off in Settings → General → \"Compress large DNGs automatically\"."), Toast.LENGTH_LONG).show()
            }
        }
        return true
    }
}
