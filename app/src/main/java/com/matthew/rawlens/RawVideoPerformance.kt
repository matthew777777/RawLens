// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

internal object RawVideoPerformance {
    fun workers(fps: Int, cores: Int): Int =
        if(fps>30 && cores>=8) 4 else cores.coerceIn(1,3)

    /** Frames left out between two sensor timestamps [deltaNs] apart; [sensorNs] = the sensor's own frame duration, 0 = unknown. */
    fun missingFrames(deltaNs: Long, fps: Int, sensorNs: Long): Int {
        val period=maxOf(1_000_000_000L/fps,sensorNs)
        return if(deltaNs*2<=period*3) 0 else (Math.round(deltaNs.toDouble()/period).toInt()-1).coerceAtLeast(0)
    }

    /** Throttle monitoring submissions, never recorded camera frames. */
    fun offerPreview(last: Long, timestamp: Long, fps: Int): Boolean =
        fps<=30 || last==Long.MIN_VALUE || timestamp<last || timestamp-last>=32_000_000L
}
