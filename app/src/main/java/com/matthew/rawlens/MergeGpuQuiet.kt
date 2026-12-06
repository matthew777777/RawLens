// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/**
 * EXPERIMENT (debug.rawlens.merge_vf_quiet=1): while an LK-R merge runs, the
 * RAW stream keeps feeding ZSL but the RAW VF, scopes, peaking and exposure
 * assist skip every frame, so the merge has the GPU alone. Measures how much
 * of the in-app vs headless gap is viewfinder GPU contention.
 */
internal object MergeGpuQuiet {
    @Volatile var active = false
    /**
     * Merge-light VF (default, 2026-12-06): while a merge runs the RAW VF keeps 30 fps but renders at
     * [VfResolution.MERGE_MAX] long edge without the BGU detail boost, and scopes / peaking / exposure assist
     * pause. The merge loses VF GPU-milliseconds per second, not frames, so a cheap frame keeps both smooth.
     * debug.rawlens.merge_vf_light=0 turns it off.
     */
    @Volatile var light = false

    private fun lightEnabled(): Boolean = try {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
            .invoke(null, "debug.rawlens.merge_vf_light") != "0"
    } catch (_: Throwable) { true }

    fun enabled(): Boolean = try {
        Class.forName("android.os.SystemProperties").getMethod("get", String::class.java)
            .invoke(null, "debug.rawlens.merge_vf_quiet") == "1"
    } catch (_: Throwable) { false }

    inline fun <T> during(block: () -> T): T {
        val on = enabled()
        val lite = !on && lightEnabled()
        if (on) { active = true; Log.i("LkrMerge", "merge_vf_quiet: VF GPU work paused for merge") }
        if (lite) { light = true; Log.i("LkrMerge", "merge VF light: ${VfResolution.MERGE_MAX}p, monitoring paused") }
        try { return block() } finally { if (on) active = false; if (lite) light = false }
    }
}
