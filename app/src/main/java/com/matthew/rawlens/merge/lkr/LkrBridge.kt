// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer

/**
 * JNI surface of `liblkrpipeline.so` (LK-R Lite v2: tools/merge/lkr-v2 on the front end of tools/merge/lkr-lite): LK-Reloaded burst
 * super-resolution (Lecouat, Ponce, Mairal, ICCV 2021) on Vulkan.
 *
 * [nativeMerge] reads the caller's direct uint16 RAW buffers in place and
 * returns a malloc'd direct buffer of interleaved float RGB in sensor
 * coordinates, or null on failure. Free it with [SrpBridge.nativeFreeDirect]
 * (the [MfsrMerge.MfsrResult.release] contract).
 */
internal object LkrBridge {
    init {
        System.loadLibrary("srpipeline")
        System.loadLibrary("lkrpipeline")
    }

    /** A photo capture starts: LK-R tile workers wait at their next tile (6 s at most). Returns the token to end it. */
    @JvmStatic external fun nativeBeginShot(): Long
    @JvmStatic external fun nativeEndShot(token: Long)

    /** true: the running merge fails at its next tile; false before each merge. */
    @JvmStatic external fun nativeStopMerge(stop: Boolean)

    /** Finished tiles of the running merge in percent, -1 when no tile is being solved. */
    @JvmStatic external fun nativeTilePercent(): Int

    /** Consumes diagnostics of the last merge on this calling thread, including failures. */
    @JvmStatic external fun nativeLastProfile(): String

    /** Indices into the `stats` array filled by [nativeMerge]. */
    const val STAT_TILES = 0
    const val STAT_SIGMA = 1
    const val STAT_NOISE_A = 2
    const val STAT_NOISE_B = 3
    const val STAT_MS_NOISE = 4
    const val STAT_MS_COARSE = 5
    const val STAT_MS_TILES = 6
    const val STAT_MS_GPU = 7
    const val STAT_MS_PRIOR = 8
    const val STAT_MS_TOTAL = 9
    const val STAT_PRIOR_CALLS = 10
    const val STAT_OUT_W = 11
    const val STAT_OUT_H = 12
    const val STAT_BACKEND = 13
    /** HDR bracket merges: output level of the sensor clip (> 1); 1 for a normal merge. */
    const val STAT_HDR_WHITE = 14
    const val STATS_SIZE = 16

    /** Same full-resolution green-gradient score as BurstSharpness.measure; NaN for unsupported buffers. */
    @JvmStatic external fun nativeSharpness(
        src: ByteBuffer, width: Int, height: Int, rowStridePx: Int, cfa: IntArray, black: FloatArray
    ): Double

    /**
     * @param frames reference first; each holds `rowStridePx * height` uint16.
     * @param cfa LibRaw codes of the 2x2 cell, row-major (0 R, 1 G, 2 B).
     * @param black per CFA cell in the same order; [white] the white level.
     * @param wb R, G, B gains with G = 1 (1 / AsShotNeutral).
     * @param crop `[x, y, w, h]` sensor sub-rectangle, or null for full frame.
     * @param dctPrior regularise with the Vulkan sliding-DCT x-step; false = no prior.
     * @param tuning LK-R Lite v2 Lab overrides ([LkrTuning.overrides]): NaN = code default; null = all defaults.
     * @param outWidth / [outHeight] requested output size (area-resampled if the solve differs), 0 = as solved.
     */
    @JvmStatic external fun nativeMerge(
        frames: Array<ByteBuffer>, width: Int, height: Int, rowStridePx: Int,
        cfa: IntArray, black: FloatArray, white: Float, wb: FloatArray,
        scale: Int, tile: Int, overlap: Int, crop: IntArray?,
        dctPrior: Boolean, stats: FloatArray,
        tuning: FloatArray?, outWidth: Int, outHeight: Int
    ): ByteBuffer?

    /**
     * Folder for the compiled Vulkan pipelines (use the app's code cache directory): without it
     * every new process recompiles the shaders on its first merge. Call before [nativeMerge].
     */
    /**
     * Copies one RAW16 frame out of its camera buffer into native memory, rows tight
     * ([width] samples). [bits] 1..15 packs losslessly at that depth and returns null
     * when a sample needs more bits (or memory is short); 16 keeps plain uint16.
     * Free the result with [SrpBridge.nativeFreeDirect].
     */
    @JvmStatic external fun nativeStage(src: ByteBuffer, width: Int, height: Int, rowStridePx: Int, bits: Int): ByteBuffer?

    /** [nativeMerge] over frames from [nativeStage]; [packedBits] 0 = plain uint16 rows. */
    @JvmStatic external fun nativeMergeStaged(
        frames: Array<ByteBuffer>, width: Int, height: Int, packedBits: Int,
        cfa: IntArray, black: FloatArray, white: Float, wb: FloatArray,
        scale: Int, tile: Int, overlap: Int, crop: IntArray?,
        dctPrior: Boolean, stats: FloatArray,
        tuning: FloatArray?, outWidth: Int, outHeight: Int
    ): ByteBuffer?


    /**
     * HDR bracket for the NEXT merge on this thread: exposure (ExposureTime x ISO) of each frame in merge
     * order, frame 0 = the reference; null = normal merge. The result is in reference units with the clip
     * at [STAT_HDR_WHITE].
     */
    @JvmStatic external fun nativeSetExposures(exposures: FloatArray?)

    /**
     * Block-CFA merge for the NEXT merge on this thread: [block] 2 (Quad) / 4 (4x4) and, per frame in merge
     * order, a direct buffer with the sensor's own samples laid out and packed like the frames that merge
     * gets (which are then Bayer views of them). The fit reads only the originals; alignment, noise and the
     * start image use the views. block 1 / null = off. Keep the buffers alive until that merge returns.
     */
    @JvmStatic external fun nativeSetCfaBlock(block: Int, originals: Array<java.nio.ByteBuffer>?)

    /** LR tile edge the merge uses for a [w] x [h] frame at [scale] (LK-R HDR Auto: smallest clipped area). */
    @JvmStatic external fun nativeAutoTileSize(w: Int, h: Int, scale: Int): Int

    /** Settings -> Merge -> "Network": learned post-fit prior (NPU: MediaTek MDLA / Qualcomm Hexagon via
     *  NNAPI; no NPU: Vulkan fallback). */
    @JvmStatic external fun nativeSetPrior(enabled: Boolean)

    /**
     * LK-R Lite v2 tile solver for one output scale, 1x or 2x (tools/merge/lkr-v2): model = the files' common path (model.txt,
     * model.hgf.bin). Once per process, after nativeSetCacheDir; false = Lite solver.
     */
    @JvmStatic external fun nativeSetV2(model: String): Boolean

    /** Learned rejection weights model (asset lkr_wnet.bin); null = LK-R's hand rules + rescue. */
    @JvmStatic external fun nativeSetWnet(path: String?)

    /** Select the NPU denoiser for the next merge on this thread. */
    @JvmStatic external fun nativeSetNpuDenoise(enabled: Boolean, noPrior: Boolean)

    /** One tile worker with short pauses for the merges of this thread: lower load, longer merge, same image. */
    @JvmStatic external fun nativeSetBatterySaver(enabled: Boolean)

    /** Local-colour highlight recovery for the NEXT merge on this thread (true = default). */
    @JvmStatic external fun nativeSetHighlightRecovery(enabled: Boolean)
    /** The next merge leaves clipped pixels as measured; the caller rebuilds them on the whole picture ([HighlightNet]). */
    @JvmStatic external fun nativeSetHighlightLater(later: Boolean)
    /** AI denoiser strength (in-loop UNet), 0.1-3; default 0.6. */
    @JvmStatic external fun nativeSetDenoiseStrength(strength: Float)

    @JvmStatic external fun nativeSetCacheDir(dir: String)

    /** Builds every LK-R Lite v2 pipeline into the persistent cache in [dir]; wall ms, -1 = no Vulkan. */
    @JvmStatic external fun nativePrewarm(dir: String): Long

    /**
     * Learned per-device noise model (RawNoiseModel store file, [iso]) for the next
     * [nativeMerge] / [nativeMergeStaged] on the calling thread: it refines the burst's
     * own noise fit as in HDR+. Null path = burst fit only. Consumed by that merge.
     */
    @JvmStatic external fun nativeSetNoiseModel(path: String?, iso: Float)

    /** Native defaults of the LK-R Lite v2 Lab table (index layout: lkrl_tuning.h / [LkrTuning.Entry]). */
    @JvmStatic external fun nativeTuningDefaults(): FloatArray
}
