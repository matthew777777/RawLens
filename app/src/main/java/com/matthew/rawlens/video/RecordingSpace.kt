// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * Reserves disk space ahead of a recording. Without it the file system has to find
 * free blocks while it writes a few hundred MB/s, and after some seconds single
 * writes can take hundreds of milliseconds. The file size does not change, and
 * [release] gives unused space back. Best effort: a drive that cannot reserve
 * records as before. Committer thread, then [release] once it is done.
 */
internal class RecordingSpace(
    private val fd: Int,
    private val allocate: (fd: Int, offset: Long, bytes: Long) -> Boolean = CrawWriter::reserveSpace,
    private val trim: (fd: Int) -> Boolean = CrawWriter::releaseSpace,
) {
    private var reserved = 0L
    private var usable = true

    /** Call before writing at [position] with [free] bytes left on the drive beyond the safety reserve. */
    fun ensure(position: Long, free: Long) {
        if (!usable || position + AHEAD <= reserved) return
        // The last piece of free space stays visible to the low-storage stop.
        if (free < 2 * PIECE) return
        val from = maxOf(reserved, position)
        if (allocate(fd, from, PIECE)) reserved = from + PIECE else usable = false
    }

    fun release() {
        if (reserved > 0L) trim(fd)
        reserved = 0L
        usable = false
    }

    companion object {
        const val PIECE = 256L shl 20
        const val AHEAD = 64L shl 20
    }
}
