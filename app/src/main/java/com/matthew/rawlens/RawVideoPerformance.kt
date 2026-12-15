// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

internal object RawVideoPerformance {
    /**
     * Encode workers for a take. Dense (codec 5) costs roughly twice Live's
     * CPU per frame, so at recording rates on 8+-core phones it gets the
     * fourth worker: three workers left no sustained headroom once the SoC
     * throttled or the viewfinder/camera threads took big-core time, and
     * the queue (then the reader) saturated. Other codecs keep the
     * memory-conscious three-worker cap at <=30 fps.
     */
    fun workers(fps: Int, cores: Int, codec: Int = CrawWriter.CODEC_LIVE): Int =
        if ((fps >= 24 && codec == CrawWriter.CODEC_DENSE || fps > 30) && cores >= 8) 4
        else cores.coerceIn(1, 3)

    /** Frames left out between two sensor timestamps [deltaNs] apart; [sensorNs] = the sensor's own frame duration, 0 = unknown. */
    fun missingFrames(deltaNs: Long, fps: Int, sensorNs: Long): Int {
        val period=maxOf(1_000_000_000L/fps,sensorNs)
        return if(deltaNs*2<=period*3) 0 else (Math.round(deltaNs.toDouble()/period).toInt()-1).coerceAtLeast(0)
    }

    /** Throttle monitoring submissions, never recorded camera frames. */
    fun offerPreview(last: Long, timestamp: Long, fps: Int): Boolean =
        fps<=30 || last==Long.MIN_VALUE || timestamp<last || timestamp-last>=32_000_000L

    /**
     * Median of the first [count] values in [scratch] (sorted in place).
     * The HUD fps estimate is the median committed-frame interval over a
     * trailing window: a single sensor-omitted frame (one doubled interval
     * among ~90) cannot move the median, where an EMA average dipped to
     * ~27 fps for a third of a second after every gap — flicker that looked
     * like lost lock while no frame was dropped. A sustained cadence change
     * still registers once half the window has turned over (~1.5 s at
     * 30 fps). 0.0 for an empty window.
     */
    fun medianNs(scratch: LongArray, count: Int): Double {
        if (count <= 0) return 0.0
        java.util.Arrays.sort(scratch, 0, count)
        val mid = count / 2
        return if (count % 2 == 1) scratch[mid].toDouble()
        else (scratch[mid - 1] + scratch[mid]) / 2.0
    }
}
