// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** How Android says this app ended: the only trace of a native crash, a freeze or a kill for memory. */
internal object CrashRecord {
    /** [text] for the user; [appFault] = the step that ran is to blame, not the user closing the app. */
    class End(val text: String, val appFault: Boolean)

    private const val PREFS = "probe_crash"
    private const val SEEN = "seen"

    /** Writes the unseen ends into [into] and returns the newest; null when Android knows of none. */
    fun collect(context: Context, into: File): End? = if (Build.VERSION.SDK_INT < 30) null else runCatching { read(context, into) }
        .onFailure { Log.w("CrashRecord", "exit reasons not readable", it) }.getOrNull()

    @android.annotation.TargetApi(30)
    private fun read(context: Context, into: File): End? {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val seen = prefs.getLong(SEEN, 0)
        val ends = context.getSystemService(ActivityManager::class.java).getHistoricalProcessExitReasons(null, 0, 10).filter { it.timestamp > seen }
        if (ends.isEmpty()) return null
        into.mkdirs()
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
        File(into, "exit-reasons.txt").writeText(ends.joinToString("\n") { e ->
            "${stamp.format(Date(e.timestamp))} ${name(e.reason)} status ${e.status} importance ${e.importance} " +
                "pss ${e.pss / 1024} MB rss ${e.rss / 1024} MB: ${e.description}"
        } + "\n")
        // A native crash comes as a tombstone (protobuf), a freeze as the stacks of all threads.
        for (e in ends) runCatching {
            val native = e.reason == ApplicationExitInfo.REASON_CRASH_NATIVE
            e.traceInputStream?.use { input ->
                File(into, "${stamp.format(Date(e.timestamp))}-${if (native) "tombstone.pb" else "trace.txt"}").outputStream().use { input.copyTo(it) }
            }
        }
        prefs.edit().putLong(SEEN, ends.maxOf { it.timestamp }).commit()
        val last = ends.firstOrNull { fault(it.reason) } ?: ends.first()
        return End(name(last.reason) + (last.description?.let { " ($it)" } ?: ""), fault(last.reason))
    }

    @android.annotation.TargetApi(30)
    private fun fault(reason: Int) = reason in listOf(ApplicationExitInfo.REASON_CRASH, ApplicationExitInfo.REASON_CRASH_NATIVE,
        ApplicationExitInfo.REASON_ANR, ApplicationExitInfo.REASON_LOW_MEMORY, ApplicationExitInfo.REASON_SIGNALED,
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE, ApplicationExitInfo.REASON_DEPENDENCY_DIED)

    @android.annotation.TargetApi(30)
    private fun name(reason: Int) = when (reason) {
        ApplicationExitInfo.REASON_CRASH -> "app crash"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "native crash"
        ApplicationExitInfo.REASON_ANR -> "app froze"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "killed for memory"
        ApplicationExitInfo.REASON_SIGNALED -> "killed by a signal"
        ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "a system part it used died"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "closed by the user"
        ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "permission changed"
        else -> "ended, reason $reason"
    }
}
