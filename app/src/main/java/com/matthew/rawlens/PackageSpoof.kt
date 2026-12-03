package com.matthew.rawlens

import android.content.Context
import android.content.ContextWrapper
import android.hardware.camera2.CameraManager
import android.util.Log

/**
 * Opens the camera under another client package name, so OEM HALs that gate modes on the
 * calling package (Xiaomi: 64 MP unbinned only for com.android.camera / com.xiaomi.scanner)
 * may unlock them without renaming the app.
 *
 * CameraManager sends mContext.getOpPackageName() as the client package on open, so a
 * CameraManager built on a wrapper context carries the spoofed name. The service may still
 * reject a name the app's uid does not own (AppOps); then the open fails, and the caller's
 * normal error path runs. Turn it Off to go back.
 */
object PackageSpoof {
    private const val TAG = "RawLensPkgSpoof"
    private const val PREFS = "package_spoof"
    private const val KEY = "package"

    /** Presets; "" = off. */
    val presets = listOf("" to "Off", "com.android.camera" to "com.android.camera (Xiaomi camera)",
        "com.xiaomi.scanner" to "com.xiaomi.scanner (Xiaomi scanner)")

    fun packageName(context: Context): String =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY, "") ?: ""

    fun setPackageName(context: Context, name: String) =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY, name.trim()).apply()

    fun label(context: Context): String = packageName(context).ifEmpty { "Off" }

    /** The manager to open cameras with: spoofed when set and buildable, else [fallback]. */
    fun cameraManager(context: Context, fallback: CameraManager): CameraManager {
        val name = packageName(context)
        if (name.isEmpty() || name == context.packageName) return fallback
        return try {
            val wrapped = object : ContextWrapper(context.applicationContext) {
                override fun getOpPackageName(): String = name
                override fun getPackageName(): String = name
            }
            val ctor = CameraManager::class.java.getDeclaredConstructor(Context::class.java)
            ctor.isAccessible = true
            (ctor.newInstance(wrapped) as CameraManager).also {
                Log.i(TAG, "Opening cameras as $name")
            }
        } catch (failure: Throwable) {
            Log.w(TAG, "Spoofed CameraManager unavailable; opening as ${context.packageName}", failure)
            fallback
        }
    }
}
