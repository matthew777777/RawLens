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
     * Merge-light (default): while a merge runs, scopes / peaking / exposure assist pause. The viewfinder
     * picture itself is untouched. It used to drop to 480p, but every size change rebuilds the surface and the
     * whole GL/Vulkan state and moves the sampling grid, so the picture softened, froze and jumped twice per merge.
     * debug.rawlens.merge_vf_light=0 turns it off.
     */
    @Volatile var light = false
    /** Any merge (HDR+ too) or photo save in flight, its develop included. Refreshed per RAW frame by the controller. */
    @Volatile var saveJobRunning = false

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
        if (lite) { light = true; Log.i("LkrMerge", "merge VF light: monitoring paused, viewfinder size unchanged") }
        try { return block() } finally { if (on) active = false; if (lite) light = false }
    }
}
