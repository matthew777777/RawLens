// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Debug > "Share full system log": the equivalent of `adb logcat -d -b all`,
 * taken on the phone, so a tester can send camera HAL / cameraserver lines
 * (the app's own log [LogcatFileWriter] only sees this process).
 *
 * Reading other processes needs READ_LOGS, a development permission that an
 * install never grants: one `adb shell pm grant` ([grantCommand]) enables it
 * for good, and Android 13+ then shows a one-time "allow access to all device
 * logs" prompt. A rooted phone works without the grant (`su -c logcat`).
 * Without either, [access] is NONE and the UI shows the grant command.
 */
object FullSystemLog {
    enum class Access { GRANTED, ROOT, NONE }

    private const val LOGCAT = "/system/bin/logcat"
    private const val EXPORT_DIR = "Download/RawLens/logs/"
    private const val TIMEOUT_S = 90L
    private val SU_PATHS = listOf("/system/bin/su", "/system/xbin/su", "/sbin/su", "/debug_ramdisk/su", "/su/bin/su")
    /** Buffers without kernel, for a grant that logd refuses `-b all` on. */
    private const val NO_KERNEL_BUFFERS = "main,system,crash,events,radio"

    fun grantCommand(context: Context): String =
        "adb shell pm grant ${context.packageName} android.permission.READ_LOGS"

    fun suAvailable(): Boolean = SU_PATHS.any { File(it).exists() }

    fun access(context: Context): Access = when {
        context.checkSelfPermission("android.permission.READ_LOGS") == PackageManager.PERMISSION_GRANTED -> Access.GRANTED
        SU_PATHS.any { File(it).exists() } -> Access.ROOT
        else -> Access.NONE
    }

    /**
     * Dumps all log buffers into `Download/RawLens/logs/syslog-<time>.txt`.
     * Blocking (logcat -d, and on Android 13+ possibly the consent prompt):
     * call off the main thread. Returns the file's Uri, or throws when nothing
     * beyond our own process could be read.
     */
    @Throws(IOException::class)
    fun capture(context: Context, access: Access = access(context)): Uri {
        require(access != Access.NONE) { "READ_LOGS not granted and no root" }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "syslog-$stamp.txt")
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(MediaStore.Downloads.RELATIVE_PATH, EXPORT_DIR)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Downloads.getContentUri("external"), values)
            ?: throw IOException("Could not create system log entry")
        try {
            val lines = resolver.openOutputStream(uri, "w")?.use { out ->
                out.write(header(context, access).toByteArray())
                var n = dump(out, command(access, "all"))
                // A grant without kernel access can make logd refuse `-b all`.
                if (n < 50 && access == Access.GRANTED) {
                    out.write("--------- retry without kernel buffer\n".toByteArray())
                    n += dump(out, command(access, NO_KERNEL_BUFFERS))
                }
                n
            } ?: throw IOException("Could not open system log stream")
            if (lines < 50) throw IOException("logcat returned $lines lines (access denied?)")
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            if (resolver.update(uri, values, null, null) != 1) throw IOException("Could not publish system log")
        } catch (failure: Exception) {
            resolver.delete(uri, null, null)
            throw failure
        }
        return uri
    }

    private fun command(access: Access, buffers: String): List<String> {
        val args = "-d -b $buffers -v threadtime"
        return if (access == Access.ROOT) listOf("su", "-c", "logcat $args")
        else listOf(LOGCAT) + args.split(' ')
    }

    /** Streams one logcat run into [out]; returns the line count. */
    private fun dump(out: OutputStream, command: List<String>): Int {
        val process = ProcessBuilder(command).redirectErrorStream(true).start()
        var lines = 0
        val reader = Thread {
            runCatching {
                process.inputStream.use { input ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val r = input.read(buf)
                        if (r < 0) break
                        for (i in 0 until r) if (buf[i] == '\n'.code.toByte()) lines++
                        out.write(buf, 0, r)
                    }
                }
            }
        }.apply { start() }
        if (!process.waitFor(TIMEOUT_S, TimeUnit.SECONDS)) process.destroy()
        reader.join(5_000)
        out.flush()
        return lines
    }

    private fun header(context: Context, access: Access): String =
        "RawLens full system log (logcat -d -b all) access=$access\n" +
            "package=${context.packageName} version=${runCatching {
                context.packageManager.getPackageInfo(context.packageName, 0).versionName
            }.getOrNull()} model=${Build.MANUFACTURER} ${Build.MODEL} device=${Build.DEVICE} " +
            "sdk=${Build.VERSION.SDK_INT} fingerprint=${Build.FINGERPRINT}\n"
}
