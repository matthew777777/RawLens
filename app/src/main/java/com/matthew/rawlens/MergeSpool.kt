// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.os.ParcelFileDescriptor
import android.util.Log
import java.io.File
import java.nio.ByteBuffer

/**
 * Merge inputs that wait on disk when memory has no room for another queued burst. The idea is
 * RawLUX's `X9uSpool` (koboltzz/RawLUX R1.0, GPL-3.0-or-later): a file in the app cache, unlinked
 * before anything is written, so nothing is left behind even after a crash. Used only behind a merge
 * that is already running; a burst that fits in memory never comes here.
 */
internal object MergeSpool {
    private const val LOG_TAG = "RawLensCamera"
    /** Running + waiting merges when some wait on disk. */
    const val MAX_QUEUE = 8
    /** Free space left to the phone; Android itself warns below about this much. */
    private const val RESERVE_BYTES = 512L shl 20

    fun fits(context: Context, bytes: Long): Boolean = fits(context.cacheDir.usableSpace, bytes)

    internal fun fits(freeBytes: Long, bytes: Long): Boolean = freeBytes - RESERVE_BYTES >= bytes

    /** Queue depth: [ramLimit], or [MAX_QUEUE] when [spools] says the next burst has room on disk. */
    internal fun queueLimit(ramLimit: Int, pendingJobs: Int, spools: () -> Boolean): Int =
        if (pendingJobs < ramLimit || ramLimit >= MAX_QUEUE || !spools()) ramLimit else MAX_QUEUE

    /** One buffer of [bytes] on disk; null when there is no space. Free with [free], never as malloc memory. */
    fun allocate(context: Context, bytes: Long): ByteBuffer? {
        var file: File? = null
        return try {
            file = File.createTempFile("merge", ".raw", context.cacheDir)
            val mode = ParcelFileDescriptor.MODE_READ_WRITE
            ParcelFileDescriptor.open(file, mode).use { fd ->
                file.delete()   // the mapping keeps the blocks until it is unmapped
                VfCpuNeon.spoolMap(fd.fd, bytes)
            }
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "merge spool unavailable", failure)
            null
        } finally {
            file?.delete()
        }
    }

    fun free(buffer: ByteBuffer) = VfCpuNeon.spoolUnmap(buffer)
}
