// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import java.util.Locale

/**
 * What the phone's camera driver says while "RawLens check" runs: the camera lines of the system log and of the kernel log. Needs root, only
 * reads. The Motorola Signature takes the same 48 MP photo in full size at one time and a quarter of it at another, and only its driver knows
 * why. Lines of other parts of the phone are not kept, they can be private.
 */
internal class DriverLog(private val file: File) : AutoCloseable {
    private val out = file.bufferedWriter()
    private var size = 0L
    private var closed = false
    private val readers = listOf("exec logcat -b main,system -v threadtime -T 1" to ::system, "exec dmesg -w" to ::kernel).mapNotNull { (command, keep) ->
        runCatching { ProcessBuilder("su", "-c", command).redirectErrorStream(true).start() }.getOrNull()?.also { p ->
            Thread({ runCatching { p.inputStream.bufferedReader().forEachLine { if (keep(it)) write(it) } } }, "probe-driver-log").apply { isDaemon = true }.start()
        }
    }

    @Synchronized private fun write(line: String) {
        if (closed || size > MAX) return
        // The kernel counts from the start of the phone, so both logs get the clock.
        out.append(java.text.SimpleDateFormat("HH:mm:ss.SSS ", Locale.US).format(java.util.Date())).append(line).append('\n')
        size += line.length + 14
    }

    /** How much was kept, null without root. */
    fun result(): String? { close(); return if (size == 0L) null else "${size / 1024} KB" + if (size > MAX) ", cut off there" else "" }

    override fun close() {
        readers.forEach { runCatching { it.destroy() } }
        synchronized(this) { if (!closed) { closed = true; runCatching { out.close() }; if (size == 0L) file.delete() } }
    }

    companion object {
        private const val MAX = 60_000_000L
        private val TAG = Regex("""^\d\d-\d\d \S+ +\d+ +\d+ [VDIWEF] (.*?) *: """)
        private val CAMERA = Regex("cam(?!paign)|^chi(?!mera)|remosaic|^Probe$|SensorModeProbe|RawLensCheck", RegexOption.IGNORE_CASE)
        /** Pure: a system log line written by a part of the camera, or by this app. */
        fun system(line: String): Boolean = TAG.find(line)?.let { CAMERA.containsMatchIn(it.groupValues[1]) } == true
        fun kernel(line: String): Boolean = "CAM_" in line || "CAM-" in line
    }
}
