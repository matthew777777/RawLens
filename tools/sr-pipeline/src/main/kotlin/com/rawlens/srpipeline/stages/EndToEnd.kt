// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-FileCopyrightText: 2023 Jamy Lafenetre <jamy.lafenetre@ens-paris-saclay.fr>
// SPDX-License-Identifier: Apache-2.0 AND MIT

package com.rawlens.srpipeline.stages

/**
 * End-to-end pipeline wiring (Algorithm 1).
 *
 * Mirrors `main` in `handheld_super_resolution/super_resolution.py`:
 * 1. reference grey (`compute_grey_images`) + reference alignment
 *    initialisation (gaussian pyramid, per-level ICA gradients/Hessians);
 * 2. reference local stats (`init_robustness`) when robustness is enabled;
 * 3. reference kernels + merge of the reference frame (zero flow, `r = 1`);
 * 4. per comparison frame: grey -> align -> robustness -> kernels -> merge;
 * 5. final `divide(num, den)` in place.
 *
 * Python config contract ([PipelineConfig]): `scale` (`config.scale`),
 * `bayer` (`config.mode == 'bayer'`), `greyMethod`
 * (`config.alignment.grey_method`), `factors` / `tileSizes`
 * (`config.alignment`, fine-to-coarse), `kernelParams`
 * (`config.merging`), `robustnessParams` + `sigmaSqCurve` / `dSqCurve`
 * (`config.robustness` / `config.noise_model`), `robustnessEnabled`
 * (`config.robustness.enabled`).
 *
 * Every stage that exists in this repo is called for real ([Grey],
 * [Resample], [Hessian], [Gat] kernel preprocessing, [computeGuideImage] /
 * [computeLocalStats], [Grad], [eigen2x2]/[computeK], [merge],
 * [computeRobustness], [divide], and the coarse-to-fine alignment loop
 * ([initAlignment]/[alignLevels]: moving pyramid, per-level L1/L2 + ICA,
 * flow upscaling)). Pass a custom [alignFrame] to override the default
 * loop wiring; the reference-frame merge and the final divide always run.
 */
interface MobileCpuMatcher : AutoCloseable {
    fun estimate(raw: java.nio.ByteBuffer, columns: Int, rows: Int, tile: Int): FloatArray?
}

data class PipelineConfig(
    val scale: Float = 2f,
    val bayer: Boolean = true,
    val greyMethod: String = "FFT",
    val factors: List<Int> = listOf(1, 2, 4),
    /** Fine-to-coarse tile sizes, cf. `config.alignment.tile_sizes`. */
    val tileSizes: List<Int> = listOf(16, 16, 16),
    /**
     * Fine-to-coarse search radii, cf. `config.alignment.search_radii`.
     * Null selects the Python-pattern default (`1` finest, `4` elsewhere).
     */
    val searchRadii: List<Int>? = null,
    val kernelParams: KernelParams = KernelParams(),
    /**
     * Kernel gradient preprocessing, cf. `config.merging.preprocessing`
     * (`"gat"`, `"sqrt"`/`"gamma"`, or null for none). `"gat"` uses
     * [kernelAlpha]/[kernelBeta], cf. `config.noise_model`.
     */
    val kernelPreprocessing: String? = "gat",
    val kernelAlpha: FloatArray = floatArrayOf(1e-4f, 1e-4f, 1e-4f, 1e-4f),
    val kernelBeta: FloatArray = floatArrayOf(1e-6f, 1e-6f, 1e-6f, 1e-6f),
    val robustnessParams: RobustnessParams = RobustnessParams(),
    val robustnessEnabled: Boolean = true,
    val sigmaSqCurve: FloatArray = floatArrayOf(0f, 0f),
    val dSqCurve: FloatArray = floatArrayOf(0f, 0f),
    /** ICA iterations, cf. `config.alignment.ica.n_iter`. */
    val icaIterations: Int = 3,
    /** Clip the ICA step to the search radius, cf. `config.alignment.ica.clip`. */
    val icaClip: Boolean = true,
    /** Flow upscaling mode, cf. `config.alignment.flow_upscale_mode`. */
    val flowUpscaleMode: String = "bilinear",
    /**
     * Non-linearity applied to the *reference* pyramid only, cf.
     * `config.alignment.preprocessing` (null by default, mirroring Python).
     */
    val alignmentPreprocessing: String? = null,
    /**
     * Memory-tight host discipline for the 512 MB on-device ceiling:
     * collects after every merged frame (all per-frame transients are
     * dead then), so GC timing cannot decide survival at the ragged
     * edge. Values-identical (collection changes no values); desktop
     * defaults to false (allocation rate is not the binding constraint
     * there, wall time is).
     */
    val memoryTight: Boolean = false,
    /**
     * MobileMerge low-memory mode (4 GB phones): one frame upload buffer + RAW image instead of two (the next frame
     * is no longer decoded and aligned while this one merges) and 128-row KernelNet bands instead of 384. Same
     * output, ~6 B per sensor pixel less at the frame-loop peak, slower. GPU alignment only (no CPU matcher).
     */
    val lowMemory: Boolean = false,
    /**
     * Continuous motion handling: regularized finest-grid flow, B-spline
     * flow / strength sampling, bilinear robustness lookup and soft
     * motion-membership rejection. False keeps Wronski IPOL-exact.
     */
    val continuousMotion: Boolean = false,
    /**
     * Detail reconstruction for Wronski's per-frame kernels (Vulkan bayer
     * path): 7x7 faded gather, separate green detail reconstruction and
     * green frame weights (with [colourDiff]). False keeps Wronski IPOL-exact.
     */
    val detailReconstruction: Boolean = false,
    /**
     * Even out merged noise where motion rejection left fewer effective
     * frames (noise_even.comp): green-guided smoothing blended to the noise
     * of a fully accepted pixel under the same frame weights. Vulkan bayer
     * path with [colourDiff] only; false = plain merge.
     */
    val noiseEvening: Boolean = false,
    /**
     * Lateral chromatic aberration: radial R/B scale fitted on the merged
     * output's edges (LateralCa), corrected by ca_warp.comp when visible.
     * Vulkan bayer path with [colourDiff] only.
     */
    val lateralCa: Boolean = false,
    /**
     * Ghost mask: morphological opening of each frame's rejection (drops
     * isolated false rejections), grown by half a flow tile past the
     * continuous-motion smoothing, then capping robustness. Fixes the trail
     * leak continuous motion adds (synthetic trail 53.5 -> ~60 dB). Vulkan
     * bayer robustness path only.
     */
    val ghostGrow: Boolean = false,
    /**
     * Blurry-frame weighting: each comparison frame's robustness is scaled by
     * min(1, E/E_ref)^gamma, E = noise-corrected green detail energy
     * (FrameSharpness). 0 = off. Vulkan bayer path.
     */
    val blurGamma: Float = 0f,
    /**
     * Per-comparison exposure gain (reference exposure / frame exposure, exposure = time x sensitivity), applied to the
     * normalised raw before alignment; null or 1 = same exposure. Vulkan path.
     */
    val exposureGains: FloatArray? = null,
    /** Kernel-regression green in the mobile merge (SrTuning.greenKernel; SRP_GREEN_KERNEL=1 forces it on, 0 off). */
    val greenKernel: Boolean = false,
    /**
     * Per-burst black pedestal (BlackPedestal): subtract the neutral floor the
     * reference frame's darkest blocks show above the metadata black, from
     * the merged output. Vulkan bayer path with [colourDiff].
     */
    val blackPedestal: Boolean = false,
    /**
     * Alignment v2 (hmfsr b71c534 port): binomial pyramid, parent-candidate
     * flow hand-off and a 3x3 median of the final flow
     * ([AlignLoopConfig.binomialPyramid] / flowTransfer / flowMedian). The
     * caller supplies the v2 levels ([BurstConfig.alignV2Levels]). The hand-off
     * needs [AlignGpu.Spirvs.flowPick]; without it [upscaleLvl] is used.
     * SRP_ALIGN2_OFF=binomial,transfer,median drops parts (A/B).
     */
    val alignV2: Boolean = false,
    val refineMobileCpuFlow: Boolean = true,
    val mobileCpuMatcher: ((java.nio.ByteBuffer, Int, Int) -> MobileCpuMatcher?)? = null,
    /** Opt-in pooled polynomial green / colour-difference fitting (CPU prototype). */
    val organicReconstruction: Boolean = false,
    /** Mobile separable polynomial equivalent-kernel path; Vulkan only. */
    val mobilePolynomial: Boolean = false,
    /** Per-frame merge weight equalization gamma (0 = Wronski; 1 = equal frames, full temporal averaging). */
    val frameEqualize: Float = 0f,
    /** See [AlignLoopConfig.edgeExtendFlow]; false = Python-exact. */
    val edgeExtendFlow: Boolean = true,
    /**
     * Colour-difference accumulation (Z1 zipper fix, [ColourDiff]): the
     * (wbR, wbB) white-balance gains, or null for the plain Wronski Eq. 1
     * accumulation (Python-exact, today's merge). Bayer only.
     */
    val colourDiff: FloatArray? = null,
    /**
     * Vulkan merge: R/B kernel width relative to green (colour-difference
     * merge only; 1 = Wronski, one kernel for all channels). Zipper fix at 2x
     * without blurring luma: the zipper there is chroma aliasing.
     */
    val chromaScale: Float = 1f,
    /** Reduce luminance averaging uniformly to retain source grain; 0 disables (KernelNet colour differences). */
    val grainRetention: Float = DEFAULT_GRAIN_RETENTION,
    /**
     * Vulkan bayer merge: two-band reconstruction (merge_twoband +
     * twoband_resolve + twoband_dct) instead of per-frame kernels. Needs
     * colourDiff. [TwoBandReconstruction] is the CPU reference.
     */
    val twoBand: TwoBandReconstruction.Params? = null,
) {
    init {
        require(kernelParams.weakEdgeNoise.isFinite() && kernelParams.weakEdgeNoise >= 0f)
        require(kernelParams.weakEdgeNoise == 0f || (bayer && kernelPreprocessing == "gat")) {
            "Weak-edge gating requires Bayer input with GAT kernel preprocessing"
        }
    }

    companion object {
        /**
         * Owner choice 2026-11-20: 0.5 (was 1). Known-truth bench, static,
         * PSNR 1x clean/iso100/dim: 1 = 47.86/44.27/37.50, 0.5 =
         * 48.13/44.85/38.30, 0 = 47.75/44.96/38.83; owner A/B on hdrplus 133623.
         */
        const val DEFAULT_GRAIN_RETENTION = 0.5f
    }
}

object EndToEnd {

    /**
     * Loop config for [config], cf. `config.alignment` (fine-to-coarse).
     * A null [PipelineConfig.searchRadii] selects the Python-pattern
     * default (`1` finest, `4` elsewhere); metrics default to `L1` finest
     * then `L2`, cf. `config.alignment.block_matching.metrics`.
     */
    private val align2Off: Set<String> =
        System.getenv("SRP_ALIGN2_OFF")?.split(',')?.map { it.trim() }?.toSet() ?: emptySet()

    fun loopConfig(config: PipelineConfig): AlignLoopConfig {
        val nLevels = config.factors.size
        val radii = config.searchRadii
            ?: List(nLevels) { if (it == 0) 1 else 4 }
        require(radii.size == nLevels) {
            "searchRadii must hold $nLevels levels (got ${radii.size})"
        }
        return AlignLoopConfig(
            factors = config.factors,
            tileSizes = config.tileSizes,
            searchRadii = radii,
            nIter = config.icaIterations,
            icaClip = config.icaClip,
            flowUpscaleMode = config.flowUpscaleMode,
            preprocessing = config.alignmentPreprocessing,
            edgeExtendFlow = config.edgeExtendFlow,
            binomialPyramid = config.alignV2 && "binomial" !in align2Off,
            flowTransfer = config.alignV2 && "transfer" !in align2Off,
            flowMedian = config.alignV2 && "median" !in align2Off,
        )
    }

    /**
     * Runs the burst pipeline.
     *
     * @param reference reference raw frame `[H][W]` (`J_1`).
     * @param comparisons remaining burst frames (`J_2..J_N`) as decode
     *   thunks, consumed once in order (same bytes and order as an
     *   upfront list; only one comparison is ever live).
     * @param alignFrame per-frame alignment (`frameGrey -> flow`); defaults
     * to the coarse-to-fine loop ([alignLevels]) over the reference
     * initialisation below, cf. `alignment.align`.
     * @return merged RGB image `[H*scale][W*scale][3]` after `divide`.
     */
    fun run(
        reference: Array<FloatArray>,
        comparisons: List<() -> Array<FloatArray>>,
        config: PipelineConfig = PipelineConfig(),
        alignFrame: ((frameGrey: Array<FloatArray>) -> Array<Array<FloatArray>>)? = null,
    ): Array<Array<FloatArray>> {
        requireRectImage(reference, "reference")
        require(!config.organicReconstruction || (config.bayer && config.colourDiff?.let { it.size == 2 && it.all { g -> g.isFinite() && g > 0f } } == true)) {
            "polynomial reconstruction requires Bayer and valid white-balanced colour differences"
        }
        require(config.factors.size == config.tileSizes.size) {
            "factors and tileSizes must match level counts " +
                "(got ${config.factors.size} vs ${config.tileSizes.size})"
        }
        val tile = config.tileSizes.first()
        val loop = loopConfig(config)

        // 1. Reference grey + alignment initialisation (circular pad,
        //    gaussian pyramid with preprocessing, per-level ICA
        //    gradients/Hessians plus tiled spectra), cf. `init_alignment`.
        val refGrey = if (config.bayer) Grey.computeGreyImages(reference, config.greyMethod) else reference
        val refInit = initAlignment(refGrey, loop)
        val finestTiles = refInit.hessians.last()
        val align = alignFrame ?: { frameGrey -> alignLevels(refInit, frameGrey, loop) }

        // 2. Reference local stats.
        val (refMeans, refVars) = if (config.bayer) {
            computeLocalStats(computeGuideImage(reference))
        } else {
            computeLocalStats(arrayOf(reference))
        }

        // 3. Reference kernels + merge (zero flow, r = 1).
        val outH = (reference.size * config.scale).toInt()
        val outW = (reference[0].size * config.scale).toInt()
        val num = Array(outH) { Array(outW) { FloatArray(3) } }
        val den = Array(outH) { Array(outW) { FloatArray(3) } }
        val zeroFlow = Array(finestTiles.size) { Array(finestTiles[0].size) { floatArrayOf(0f, 0f) } }
        val onesR = Array(reference.size) { FloatArray(reference[0].size) { 1f } }
        val cd = config.colourDiff?.takeIf { config.bayer }
        fun splatIn(f: Array<FloatArray>) = if (cd == null) f else ColourDiff.toRows(f, cd[0], cd[1])
        val organic = if (config.organicReconstruction) PolynomialReconstruction(outW, outH, config.scale, tile, config.kernelAlpha.average().toFloat(), config.kernelBeta.average().toFloat()) else null
        val lumaWeights = LumaFrameWeights.forBurst(comparisons.size + 1, config.grainRetention)
        var frameIndex = 0
        fun reconstruct(frame: Array<FloatArray>, flow: Array<Array<FloatArray>>, r: Array<FloatArray>) {
            val splat = splatIn(frame)
            merge(splat, flow, frameKernels(frame, config), r, num, den, config.bayer, config.scale, tile)
            organic?.add(splat, flow, r, lumaWeights[frameIndex])
            frameIndex++
        }
        reconstruct(reference, zeroFlow, onesR)

        // 4. Per comparison frame (decoded just in time).
        for (frameThunk in comparisons) {
            val frame = frameThunk()
            val frameGrey = if (config.bayer) Grey.computeGreyImages(frame, config.greyMethod) else frame
            val flow = align(frameGrey)
            val robustness = if (config.robustnessEnabled) {
                computeRobustness(
                    frame, refMeans, refVars, flow,
                    config.sigmaSqCurve, config.dSqCurve,
                    tile, config.bayer, config.robustnessParams,
                )
            } else {
                Array(frame.size) { FloatArray(frame[0].size) { 1f } }
            }
            reconstruct(frame, flow, robustness)
        }

        // 5. Normalise in place.
        divide(num, den)
        organic?.finish(num)
        if (cd != null) ColourDiff.reconstruct(num, cd[0], cd[1])
        return num
    }

    /**
     * Per-frame kernel covariances, cf. `estimate_kernels` /
     * `cpu_estimate_kernel`: [PipelineConfig.kernelPreprocessing] first
     * (`gat` by default, cf. `config.merging.preprocessing`), decimating
     * grey in bayer mode, `kerngrad` gradients, then one covariance per
     * *grey* pixel (`[gH][gW][2][2]`) from the 2x2 structure-tensor window
     * into `full_grads` (partial windows at the borders, `iso` writes
     * `diag(kDetail)`).
     *
     * Note: this loops over grey pixels like the Python stage; the existing
     * [estimateKernelCovariances] covers `full_grads` granularity instead.
     */
    fun frameKernels(frame: Array<FloatArray>, config: PipelineConfig): Array<Array<Array<FloatArray>>> {
        requireRectImage(frame, "frame")
        val pre = when (config.kernelPreprocessing) {
            null -> frame
            "gat" -> Gat.gat(frame, config.kernelAlpha, config.kernelBeta)
            "sqrt", "gamma" -> Grad.preprocess(frame, config.kernelPreprocessing)
            else -> throw IllegalArgumentException(
                "Unknown kernel preprocessing: ${config.kernelPreprocessing}",
            )
        }
        val kernelGrey = if (config.bayer) Decimate.decimateToGrey(pre) else pre
        val params = config.kernelParams
        if (params.iso) {
            return Array(kernelGrey.size) { Array(kernelGrey[0].size) {
                arrayOf(floatArrayOf(params.kDetail, 0f), floatArrayOf(0f, params.kDetail))
            } }
        }
        val fullGrads = Grad.kernelGradients(kernelGrey)
        val gh = kernelGrey.size
        val gw = kernelGrey[0].size
        val fh = fullGrads.size
        val fw = fullGrads[0].size
        return Array(gh) { py ->
            Array(gw) { px ->
                var s00 = 0f
                var s01 = 0f
                var s11 = 0f
                for (i in 0..1) {
                    for (j in 0..1) {
                        val y = py - 1 + i
                        val x = px - 1 + j
                        if (y in 0 until fh && x in 0 until fw) {
                            val gx = fullGrads[y][x][0]
                            val gy = fullGrads[y][x][1]
                            s00 += gx * gx
                            s01 += gx * gy
                            s11 += gy * gy
                        }
                    }
                }
                val eig = eigen2x2(s00, s01, s11)
                val (k1, k2) = computeK(eig.l1, eig.l2, params)
                val k1sq = k1 * k1
                val k2sq = k2 * k2
                val e1 = eig.e1
                val e2 = eig.e2
                arrayOf(
                    floatArrayOf(k1sq * e1[0] * e1[0] + k2sq * e2[0] * e2[0], k1sq * e1[0] * e1[1] + k2sq * e2[0] * e2[1]),
                    floatArrayOf(k1sq * e1[0] * e1[1] + k2sq * e2[0] * e2[1], k1sq * e1[1] * e1[1] + k2sq * e2[1] * e2[1]),
                )
            }
        }
    }
}
