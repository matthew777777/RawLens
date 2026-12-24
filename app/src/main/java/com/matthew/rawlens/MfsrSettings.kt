// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Sharp-merge mode: takes a fresh Photo burst or the ZSL ring, orders it sharpest-first and merges it with
 * MFSRv2 or LK-R v2 ([engine]). Output: one linear DNG plus one developed JPEG (no demosaic: the merge is
 * already RGB), or a Bayer DNG for MFSRv2's CFA RAW. Mutually exclusive with HDR+ in the quick panel.
 */
data class MfsrSettings(
    val enabled: Boolean = false,
    /** Also save every source frame as DNG alongside the merge. */
    val keepSourceBurst: Boolean = false,
    /** Settings -> Merge: what MFSR v2 gives. */
    val mfsrv2Output: Mfsrv2Output = Mfsrv2Output.AUTO,
    /**
     * Merge engine behind the same shutter / ZSL / save path: MFSRv2
     * (tools/merge/mfsrv2, after Wronski et al. 2019) or LK-Reloaded (tools/merge/lkr-lite = LK-R Lite, after Lecouat et al. 2021).
     * Each engine has its own quick tile (MFSR, LK-R); turning one on
     * switches the shared sharp-merge path to that engine.
     */
    val engine: MfsrEngine = MfsrEngine.MFSR,
    /** LK-R: regularise with the Vulkan sliding-DCT x-step; false (default) = no prior. */
    val lkrDctPrior: Boolean = false,
    /** LK-R: learned post-fit network (colour dots / colour zipper; colour only). Stored default: on with
     *  an NPU; this constructor default only applies before settings load. */
    val lkrNetwork: Boolean = false,
    val lkrNpuDenoise: Boolean = false,
    val lkrNoPrior: Boolean = false,
    /** LK-R: rebuild clipped highlights (lamps, bulbs, sky) from the neighbours' local colour; off keeps the old neutral rule. */
    val lkrHighlightRecovery: Boolean = true,
    /** LK-R on Quad / 4x4 sensors (in-sensor crop lenses): fit the sensor's own samples instead of a remosaic. */
    val lkrBlockCfa: Boolean = true,
    val lkrDenoiseStrength: Float = 0.6f,
    /**
     * LK-R: reference = sharpest of the middle three frames instead of the
     * newest three ([BurstSharpness.plan]); more frames survive motion
     * rejection, the photo shows a moment half a burst earlier.
     */
    val lkrMiddleReference: Boolean = true,
    /**
     * LK-R zoom (viewfinder chip): 1x full frame at x1; 1.5x / 2x solve the
     * centre crop at x2 (1.5x then area-downsampled). Output is always the
     * sensor resolution.
     */
    val lkrZoom: LkrZoom = LkrZoom.X1,
    /**
     * LK-R resolution (viewfinder round button), independent of [lkrZoom]:
     * keep the x2 solve instead of returning to sensor size. 1x -> 4x the
     * sensor pixels; 1.5x -> crop x2 (~2.25x pixels); 2x -> sensor size.
     */
    val lkrFullRes: Boolean = false,
    /**
     * MFSR resolution (same viewfinder round button as LK-R when MFSR is the
     * active engine): merge at 2x (Wronski super-resolution, 12.5 -> 50 MP)
     * instead of the sensor grid.
     */
    val mfsrFullRes: Boolean = false,
    /**
     * LK-R HDR (Lecouat et al. 2022 on Lite): AUTO adds short (and a long) forward frame to the ZSL
     * 0 EV frames when the press-moment frame shows they would help ([LkrHdrDecision]); ON always
     * does; OFF never (the normal ZSL merge). Total frame count stays the same.
     */
    val lkrHdr: LkrHdrMode = LkrHdrMode.OFF
) {
    /**
     * The one user-facing 2x switch (Settings -> Merge and the round MP button): MFSR merges at 2x,
     * LK-R keeps its x2 solve. Shown from the active engine's flag; [withSuperResolution2x] sets both
     * so the two controls can never disagree when the engine changes.
     */
    val superResolution2x: Boolean get() = if (engine == MfsrEngine.LKR) lkrFullRes else mfsrFullRes
    fun withSuperResolution2x(on: Boolean): MfsrSettings = copy(mfsrFullRes = on, lkrFullRes = on)

    /** Quick-tile / status label of the active engine. */
    val label: String get() = if (engine == MfsrEngine.LKR) LKR_SHORT_NAME else SHORT_NAME
    /** Follow the shared burst / ZSL frame count, up to the active engine's ceiling. */
    fun activeFrameCount(configuredCount: Int): Int =
        configuredCount.coerceIn(MIN_MERGE_FRAMES, maxFrames(engine, if (lkrFullRes && lkrZoom == LkrZoom.X1) LkrZoom.FULL_2X else lkrZoom))

    fun toPreferences(): Map<String, Any> = mapOf(
        KEY_ENABLED to enabled,
        "mfsr_keep_source_burst" to keepSourceBurst,
        "mfsrv2_output" to mfsrv2Output.name,
        "mfsr_engine" to engine.name,
        "lkr_dct_prior" to lkrDctPrior,
        "lkr_network" to lkrNetwork,
        "lkr_npu_denoise" to lkrNpuDenoise,
        "lkr_no_prior" to lkrNoPrior,
        "lkr_highlight_rec" to lkrHighlightRecovery,
        "lkr_block_cfa" to lkrBlockCfa,
        "lkr_denoise_strength" to lkrDenoiseStrength,
        "lkr_middle_reference" to lkrMiddleReference,
        "lkr_zoom" to lkrZoom.name,
        "lkr_full_res" to lkrFullRes,
        "mfsr_full_res" to mfsrFullRes,
        "lkr_hdr" to lkrHdr.name
    )

    /** True when the sharp merge is on with [which] as its engine (that engine's tile is active). */
    fun isOn(which: MfsrEngine): Boolean = enabled && engine == which

    fun quickText(
        which: MfsrEngine, count: Int, buffered: Int, available: Boolean?, busy: Boolean, zsl: Boolean = true
    ): String = (if (which == MfsrEngine.LKR) LKR_SHORT_NAME else SHORT_NAME) + "\n" + when {
        !isOn(which) -> "OFF"
        busy -> "MERGING"
        available == false -> "UNAVAILABLE"
        available == null || (zsl && buffered < activeFrameCount(count)) -> "WARMING"
        // LK-R's HDR mode is the tile beside it, its resolution the chip by the shutter.
        else -> "×${activeFrameCount(count)}"
    }

    companion object {
        /**
         * RAW above this is already a full-resolution mode (50 MP Quad Res, PhotonCamera 50 MP,
         * Full resolution). 2× of it would be ~200 MP, which does not run on phones.
         */
        const val MAX_SUPER_RESOLUTION_RAW_PIXELS = 30_000_000L

        fun superResolutionAllowed(rawPixels: Long): Boolean =
            rawPixels <= 0 || rawPixels <= MAX_SUPER_RESOLUTION_RAW_PIXELS

        /** The user's choice stays saved; only this shot drops to 1× (LK-R crop zooms keep their sensor-size solve off too). */
        fun clampSuperResolutionForRaw(settings: MfsrSettings, rawPixels: Long): MfsrSettings =
            if (superResolutionAllowed(rawPixels)) settings
            else settings.copy(mfsrFullRes = false, lkrFullRes = false,
                lkrZoom = if (settings.lkrZoom == LkrZoom.FULL_2X) LkrZoom.X1 else settings.lkrZoom)

        const val KEY_ENABLED = "mfsr_enabled"
        fun fromPreferences(values: Map<String, *>): MfsrSettings = MfsrSettings(
            enabled = values[KEY_ENABLED] as? Boolean ?: false,
            keepSourceBurst = values["mfsr_keep_source_burst"] as? Boolean ?: false,
            mfsrv2Output = Mfsrv2Output.entries.firstOrNull { it.name == values["mfsrv2_output"] } ?: Mfsrv2Output.AUTO,
            engine = MfsrEngine.entries.firstOrNull { it.name == values["mfsr_engine"] } ?: MfsrEngine.MFSR,
            lkrDctPrior = false,   // legacy DCT switches removed 2026-12-06: the learned path always runs; stored values ignored
            // Default: on for phones with an NPU (nearly free there; colour-only since d1affb09, no luma
            // sharpening), off otherwise (the Vulkan fallback costs GPU time). Caught here: LkrBridge's class
            // init loads the native library (absent in JVM tests).
            lkrNetwork = false,   // retired 2026-12-05 (in-loop UNet); the stored value is ignored
            lkrNpuDenoise = false,
            lkrNoPrior = false,
            lkrHighlightRecovery = values["lkr_highlight_rec"] as? Boolean ?: true,
            lkrBlockCfa = values["lkr_block_cfa"] as? Boolean ?: true,
            lkrDenoiseStrength = ((values["lkr_denoise_strength"] as? Number)?.toFloat() ?: 0.6f).coerceIn(0.1f, 3f),
            lkrMiddleReference = values["lkr_middle_reference"] as? Boolean ?: true,
            // Legacy FULL_2X (zoom and resolution in one value) splits into 1x + full res.
            lkrZoom = (LkrZoom.entries.firstOrNull { it.name == values["lkr_zoom"] } ?: LkrZoom.X1)
                .let { if (it == LkrZoom.FULL_2X) LkrZoom.X1 else it },
            lkrFullRes = values["lkr_full_res"] as? Boolean ?: (values["lkr_zoom"] == LkrZoom.FULL_2X.name),
            mfsrFullRes = values["mfsr_full_res"] as? Boolean ?: false,
            lkrHdr = LkrHdrMode.entries.firstOrNull { it.name == values["lkr_hdr"] } ?: LkrHdrMode.OFF
        )

        /** LK-R Lite v2 on tiles, chips and status lines; Settings and the photo info use the full name. */
        const val LKR_SHORT_NAME = "LK-R v2"
        /** MFSRv2 on tiles, chips, status lines and in Settings. */
        const val SHORT_NAME = "MFSR v2"
        const val MIN_MERGE_FRAMES = 2
        const val MAX_MERGE_FRAMES = 30
        /** LK-R at x1 follows the largest burst the app captures. */
        const val MAX_LKR_FRAMES = 59
        /**
         * LK-R Lite x2 modes (1.5x, 2x, full 2x): tiled solving and FP16 GPU frame
         * storage use a 30-frame cap, lower than x1 for input and solver memory.
         */
        const val MAX_LKR_FRAMES_X2 = 30

        fun maxFrames(engine: MfsrEngine, zoom: LkrZoom = LkrZoom.X1): Int = when {
            engine != MfsrEngine.LKR -> MAX_MERGE_FRAMES
            zoom == LkrZoom.X1 -> MAX_LKR_FRAMES
            else -> MAX_LKR_FRAMES_X2
        }
    }
}

/**
 * LK-R zoom: [factor] of the centre crop. 1x solves the full frame at x1;
 * 1.5x and 2x solve the centre 1/factor crop at x2 (2x lands exactly on the
 * sensor size, 1.5x is area-downsampled to it), so the output is always
 * sensor resolution with real super-resolved detail.
 */
enum class LkrZoom(val factor: Float, val label: String) {
    X1(1f, "1×"), X1_5(1.5f, "1.5×"), X2(2f, "2×"),
    /** Whole frame solved at x2: no crop, output is twice the sensor size on each side. */
    FULL_2X(1f, "Full 2×");

    fun next(): LkrZoom = entries[(ordinal + 1) % entries.size]

    /** Viewfinder zoom chip cycle: 1x -> 1.5x -> 2x -> 1x (resolution is separate). */
    fun nextZoom(): LkrZoom = when (this) { X1 -> X1_5; X1_5 -> X2; else -> X1 }

    /** Centre crop `[x, y, w, h]` (even) of a [w]x[h] sensor, or null at 1x. */
    fun crop(w: Int, h: Int): IntArray? {
        if (factor == 1f) return null
        val cw = (Math.round(w / factor / 2f) * 2).coerceAtMost(w)
        val ch = (Math.round(h / factor / 2f) * 2).coerceAtMost(h)
        return intArrayOf(((w - cw) / 2) and 1.inv(), ((h - ch) / 2) and 1.inv(), cw, ch)
    }
}

/** LK-R HDR capture mode (see [MfsrSettings.lkrHdr]). */
enum class LkrHdrMode(val label: String) { AUTO("Auto"), ON("On"), OFF("Off") }

/** Merge engine of the MFSR shutter path (see [MfsrSettings.engine]). */
enum class MfsrEngine { MFSR, LKR }
