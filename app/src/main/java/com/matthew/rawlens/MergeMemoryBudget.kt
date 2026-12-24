// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.app.ActivityManager
import android.content.Context

/**
 * Measured memory headroom for the multiframe merges (HDR+, MFSR). Neither
 * merge tiles its working set, and on unified memory a merge that outgrows
 * free RAM drives lmkd to kill launcher and SystemUI before RawLens itself
 * (logcat 2026-11-12: 50 MP HDR+ x8, RawLens RSS 3.3 GB at kill). Same idea
 * as rawr's MergeArenaEstimate gate, but the budget is measured
 * headroom, not a constant.
 */
internal object MergeMemoryBudget {
    /** Allocator rounding/alignment and driver overhead on top of an itemized estimate. */
    const val ESTIMATE_MARGIN = 1.1

    /** Bytes available before the kernel's low-memory kill threshold; null if unknown. */
    fun systemHeadroomBytes(context: Context): Long? {
        val am = context.getSystemService(ActivityManager::class.java) ?: return null
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return info.availMem - info.threshold
    }

    /**
     * Budget for the one merge about to run: free memory down to HALF the low-memory threshold.
     * The threshold is where Android starts trimming cached background apps, not where it kills the
     * foreground app, so the running merge may use part of it. The full-threshold gate skipped HDR+
     * by 2 MB and MFSR on an 8 GB Mi 10 Ultra with 1.8 GB free (logcat 2026-11-27). Queue and staging
     * decisions keep [systemHeadroomBytes]; 50 MP-class merges (GBs) are still refused.
     */
    fun mergeRunHeadroomBytes(context: Context): Long? {
        val am = context.getSystemService(ActivityManager::class.java) ?: return null
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return info.availMem - info.threshold / 2
    }

    /** availMem / threshold / totalMem behind [systemHeadroomBytes], for the skip logs. */
    fun describeSystem(context: Context): String {
        val am = context.getSystemService(ActivityManager::class.java) ?: return "system memory unknown"
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return "avail ${mb(info.availMem.toDouble())}MB threshold ${mb(info.threshold.toDouble())}MB " +
            "total ${mb(info.totalMem.toDouble())}MB lowMemory=${info.lowMemory}"
    }

    /** Java heap still allocatable by this process (ART ceiling minus live use). */
    fun javaHeapHeadroomBytes(): Long {
        val rt = Runtime.getRuntime()
        return rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
    }

    /**
     * Peak bytes of whichever merge runs a burst of [frames] at [px] pixels:
     * the larger of HDR+ HQ (20 fixed + 2 per frame + 56 scratch B/px, see
     * HdrPlusMerge.memoryPlan) and the sharp merge
     * ([Mfsrv2Merge.estimateBytes]), each with the estimate margin.
     *
     * LK-R Lite works per tile, so its peak follows the OUTPUT size, not the
     * frame count: 12 B/px float RGB out (lkrl_full rgb_out) + 12 B/px
     * develop float input + 4 B/px bitmap = 28 B per output pixel. At 1x that
     * sits inside the figures above; Full 2x ([outputScale] 2) is 4x the
     * pixels (112 B per sensor pixel) and dominates.
     */
    fun mergeWorkingSetBytes(px: Long, frames: Int, outputScale: Int = 1): Long =
        maxOf((px * maxOf(20.0 + 2.0 * frames + 56.0, LKR_BYTES_PER_OUTPUT_PX * outputScale * outputScale) * ESTIMATE_MARGIN).toLong(),
            Mfsrv2Merge.estimateBytes(px, minOf(frames, MfsrSettings.MAX_MERGE_FRAMES), outputScale, cfa = false))

    private const val LKR_BYTES_PER_OUTPUT_PX = 28.0

    /** Peak bytes of a CRAW-only save: up to four frames encode at once, each with an unpacked copy and a payload buffer. */
    fun crawWorkingSetBytes(px: Long): Long = (px * 4 * (2 + 2) * ESTIMATE_MARGIN).toLong()

    /** Copy of one burst held while it waits ([MergeInputStaging]): RAW16, or packed as a RAW10/RAW12 camera delivers it. */
    fun stagedBurstBytes(px: Long, frames: Int, bitsPerSample: Int = 16): Long = px * bitsPerSample / 8 * frames

    /**
     * How many jobs may be in flight (running + queued), from measured
     * headroom instead of a fixed count. Merges run one at a time on the
     * serial writer, so at most one working set is live at any moment, and
     * what the running merge holds ([inUseBytes], [MergeMemoryInUse]) is free
     * again before a queued one runs. Projected headroom adds exactly that
     * back; one working set stays reserved for the next merge, and every
     * queued burst costs its staged copy:
     * limit = in flight now + (headroom + in use - working set) / copy.
     * (Charging today's headroom for a second working set refused every
     * press taken while a merge ran: logcat 2026-12-14, limit 1 at 885 MB
     * headroom. Adding back a whole working set the job did not hold, while
     * it wrote the CRAW or saved the JPEG, let the copies take the next
     * merge's memory.) At least 1, so an idle camera always admits a shot
     * (the merge's own gate still decides); unknown headroom keeps the old
     * fixed 3.
     */
    fun mergeQueueLimit(headroomBytes: Long?, pendingJobs: Int, px: Long, frames: Int, inUseBytes: Long,
                        workingSetBytes: Long, bitsPerSample: Int = 16): Int {
        if (headroomBytes == null || px <= 0 || frames <= 0) return FALLBACK_MERGE_QUEUE
        val extra = (headroomBytes + inUseBytes - workingSetBytes) / stagedBurstBytes(px, frames, bitsPerSample)
        return maxOf(1, pendingJobs + extra.coerceIn(0, Int.MAX_VALUE.toLong()).toInt())
    }

    const val FALLBACK_MERGE_QUEUE = 3

    fun mb(bytes: Double): Long = (bytes / (1 shl 20)).toLong()
}
