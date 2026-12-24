// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import java.util.concurrent.atomic.AtomicLong

/**
 * How much memory the running merge job really holds, for the queue and staging gates. All of it is free
 * again before the next job starts, so a waiting burst may count on it; memory the job has not taken yet
 * (it is still writing the CRAW) or has already given back (it is saving the JPEG) must not be counted.
 *
 * Measured: the headroom lost since the job started, less what staged copies took or gave back meanwhile.
 * Merges run one at a time in the process ([PhotoDevelopmentExecutor]), so one baseline is enough.
 */
internal object MergeMemoryInUse {
    /** Staged burst copies in RAM ([MergeInputs]); copies on disk do not count. */
    private val stagedBytes = AtomicLong()
    /** Headroom + staged bytes when the running job started; null = no job runs. */
    @Volatile private var baseline: Long? = null

    fun addStaged(bytes: Long) { stagedBytes.addAndGet(bytes) }

    fun <T> during(context: Context, job: () -> T): T {
        baseline = MergeMemoryBudget.systemHeadroomBytes(context)?.plus(stagedBytes.get())
        try { return job() } finally { baseline = null }
    }

    /** Bytes the running job gives back when it ends, at most [cap]. */
    fun bytes(headroomNow: Long, cap: Long): Long = held(baseline, headroomNow, stagedBytes.get(), cap)

    internal fun held(baseline: Long?, headroomNow: Long, stagedNow: Long, cap: Long): Long =
        if (baseline == null) 0L else (baseline - headroomNow - stagedNow).coerceIn(0L, maxOf(0L, cap))
}
