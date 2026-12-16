// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.stages

/**
 * MFSR (Wronski / IPOL engine) tuning, shared by the app's MFSR lab
 * (Settings -> Merge) and the desktop tuning sweeps, so a value tuned on the
 * Mac is exactly what the phone runs.
 *
 * SNR-tuned kernel values (Wronski supplement S.2 / IPOL update_snr_config:
 * kDetail, kDenoise, Dth, Dtr) are exposed as MULTIPLIERS of the per-burst
 * SNR value ([BurstConfig.finalize]), so 1.0 keeps the automatic tuning at
 * every light level. Everything else is the value itself.
 * The neutral constructor is the lab's original baseline. [APP_DEFAULT]
 * is the starting point for app settings and desktop app-mode renders.
 */
data class SrTuning(
    /** x kDetail (base kernel std, S.1): lower = sharper and noisier. */
    val kDetailScale: Float = 1f,
    /** x kDenoise (kernel growth in flat areas): higher = smoother flats. */
    val kDenoiseScale: Float = 1f,
    /** x Dth (denoise threshold in the D map). */
    val dThScale: Float = 1f,
    /** x Dtr (transition from denoise to detail). */
    val dTrScale: Float = 1f,
    /** Kernel stretch along edges (S.1 kstretch). */
    val kStretch: Float = 3f,
    /** Kernel shrink across edges (S.1 kshrink). */
    val kShrink: Float = 2f,
    /** Minimum kernel std, px (C26 checker fix; 0 = paper). */
    val kMin: Float = 0.64f,
    /** Robustness threshold t (Eq. 5). */
    val t: Float = 0.12f,
    /** Robustness scale where the flow varies (M > Mt), Eq. 8 (IPOL order). */
    val s1: Float = 2f,
    /** Robustness scale elsewhere, Eq. 8. */
    val s2: Float = 12f,
    /** Motion threshold Mt (px), Eq. 7-8. */
    val mt: Float = 0.8f,
    /** S.3 variance-loss ratio threshold. */
    val s3Rho: Float = 0.1f,
    /** S.3 minimum variance in noise units. */
    val s3K: Float = 16f,
    /** Noise-corrected robustness (Eq. 6) when a noise LUT exists. */
    val noiseCorrection: Boolean = true,
    /** ICA (Lucas-Kanade) iterations per pyramid level (paper: 3). */
    val icaIterations: Int = 3,
    /**
     * R/B kernel width relative to green at 2x (colour-difference merge).
     * The 2x zipper is aliasing from incomplete sub-pixel coverage
     * (ZipperRootCauseTest): green keeps the narrow kernel for detail, the
     * colour differences get x1.5 (R/B zipper 1.38/1.30 -> 1.15/1.17 on the
     * reported burst, green unchanged). 1 = one kernel for all channels.
     */
    val chromaScale2x: Float = 1.5f,
    /** R/B (colour-difference) kernel width relative to green at 1x; 1 = one kernel. */
    val chromaScale1x: Float = 1f,
    /** Merge frame equalization gamma (0 = Wronski weights, 1 = equal frames). */
    val frameEqualize: Float = 0f,
    /** Noise energy for experimental weak-edge gating in GAT units. Zero disables it. */
    val weakEdgeNoise: Float = 0f,
    /** Anchor flat width to the untuned per-burst detail width. */
    val independentWidths: Boolean = false,
    /**
     * 1x "film" kernel (rawr Rexture's widths, measured on 33TJ 2026-12-02): k_detail 0.20, k_denoise 1.6, D 0.71 / 1.0,
     * stretch 1.75, shrink 2, floor 0.25, no flat width; R/B 1.2x green; kernel-regression green. Each output pixel then takes
     * about one sample per frame: the residual noise stays fine and uncorrelated (film-like grain) instead of 2 - 8 px colour
     * blotches, and static texture keeps its crispness (road luma bands = rawr's). Overrides the scales above at 1x; 2x keeps them.
     */
    val filmKernel1x: Boolean = false,
    /**
     * Noise-adaptive widths (research/kernelnet run2, 2026-12-05): kernel width follows the burst's relative noise
     * n = 10^(-snrDb/20) / sqrt(frames), r = n / 0.01: kDetail 0.065 r^0.36, floor 0.37 r^0.36, flat 0.0374 r^0.62 x
     * kDetail, stretch 2.61, shrink 3.69 (merge_app units). Fitted on 90 synthetic scenes with realistic align error /
     * rejection / 3-8 frames: -9 % loss vs the best single setting, -35 % vs the old widths. Replaces the scales above
     * (film kernel still wins when on). SRP_KADAPT=1 turns it on (off by default).
     */
    val noiseAdaptive: Boolean = false,
) {
    companion object {
        /** R/B kernel width relative to green with the 1x film kernel (rawr RB_WIDEN). */
        const val FILM_RB_WIDEN = 1.4f   // 1.2 (rawr's number) left 1 px colour speckle 1.2-1.4x rawr in our units; 1.4 matches at +3 EV
        /** Pre-film default (user 2026-12-04): paper kernels, kStretch 3, sharper base x0.85, smoother flats x1.30. */
        val APP_DEFAULT = SrTuning(
            kDetailScale = 0.85f,
            kDenoiseScale = 1.30f,
            independentWidths = true,
            kStretch = 3f,
            filmKernel1x = false,
            noiseAdaptive = System.getenv("SRP_KADAPT") == "1",   // OFF: lost to one tuned setting on held-out scenes (run2)
        )

        /** Fitted law of [noiseAdaptive]: (kDetail, kDenoise, kMin, kStretch, kShrink) for a burst. */
        fun adaptiveWidths(snrDb: Double, frames: Int): FloatArray {
            val n = Math.pow(10.0, -snrDb / 20.0) / Math.sqrt(frames.coerceAtLeast(1).toDouble())
            val r = (n / 0.01).coerceIn(0.05, 50.0)
            val w = Math.pow(r, 0.356)
            return floatArrayOf((0.0652 * w).toFloat(), (0.0374 * Math.pow(r, 0.62)).toFloat(), (0.368 * w).toFloat(), 2.61f, 3.69f)
        }
    }

    /** R/B width factor for an output [scale]. */
    fun chromaScale(scale: Float): Float = if (scale > 1f) chromaScale2x else if (filmKernel1x) (System.getenv("SRP_RB_WIDEN")?.toFloatOrNull() ?: FILM_RB_WIDEN) else chromaScale1x

    /** Kernel-regression green (merge_app pad[4]): the film kernel's green at 1x. */
    fun greenKernel(scale: Float): Boolean = filmKernel1x && scale <= 1f


    /**
     * Kernel-width experiment override (research/kernelnet): SRP_KW="kDetail,kDenoise,kMin" replaces those three
     * (sensor px, merge_app's unit); flatSigma follows kDetail x kDenoise when independentWidths is on.
     */
    fun kernelParams(fin: BurstConfig.Final, scale: Float = 2f, frames: Int = 8): KernelParams = kernelParamsBase(fin, scale, frames).let { k ->
        val o = System.getenv("SRP_KW")?.split(",")?.mapNotNull { it.trim().toFloatOrNull() }?.takeIf { it.size == 3 } ?: return@let k
        k.copy(kDetail = o[0], kDenoise = o[1], kMin = o[2], flatSigma = if (k.flatSigma > 0f) o[0] * o[1] else 0f)
    }

    private fun kernelParamsBase(fin: BurstConfig.Final, scale: Float, frames: Int): KernelParams = if (filmKernel1x && scale <= 1f) KernelParams(
        kDetail = 0.20f, kDenoise = System.getenv("SRP_FILM_KDEN")?.toFloatOrNull() ?: 3.2f,   // rawr 1.6; 3.2 = flat-area kernel 2x wider: 1 px luma noise -20 %, colour -50 %, edges keep the narrow cross-edge width (detail -1.5 %)
        dTh = 0.71f, dTr = 1.0f, kStretch = 1.75f, kShrink = 2f,
        kMin = 0.25f, weakEdgeNoise = weakEdgeNoise, flatSigma = 0f,
    ) else if (noiseAdaptive) adaptiveWidths(fin.rawSnr, frames).let { a ->
        KernelParams(
            kDetail = a[0], kDenoise = a[1], dTh = (fin.dTh * dThScale).toFloat(), dTr = (fin.dTr * dTrScale).toFloat(),
            kStretch = a[3], kShrink = a[4], kMin = a[2], weakEdgeNoise = weakEdgeNoise, flatSigma = a[0] * a[1],
        )
    } else KernelParams(
        kDetail = (fin.kDetail * kDetailScale).toFloat(),
        kDenoise = (fin.kDenoise * kDenoiseScale).toFloat(),
        dTh = (fin.dTh * dThScale).toFloat(),
        dTr = (fin.dTr * dTrScale).toFloat(),
        kStretch = kStretch,
        kShrink = kShrink,
        kMin = kMin,
        weakEdgeNoise = weakEdgeNoise,
        flatSigma = if (independentWidths) (fin.kDetail * fin.kDenoise * kDenoiseScale).toFloat() else 0f,
    )

    fun robustnessParams(haveNoiseLut: Boolean, s3: Boolean): RobustnessParams = RobustnessParams(
        t = t, s1 = s1, s2 = s2, mt = mt,
        noiseCorrection = haveNoiseLut && noiseCorrection,
        s3 = s3, s3Rho = s3Rho, s3K = s3K,
    )
}
