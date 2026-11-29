// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.rawlens.srpipeline.SrpBridge
import com.rawlens.srpipeline.stages.AlignGpu
import com.rawlens.srpipeline.stages.BurstConfig
import com.rawlens.srpipeline.stages.DngRead
import com.rawlens.srpipeline.stages.KernelParams
import com.rawlens.srpipeline.stages.NoiseLut
import com.rawlens.srpipeline.stages.NoiseLutGen
import com.rawlens.srpipeline.stages.PipelineConfig
import com.rawlens.srpipeline.stages.RobustnessParams
import com.rawlens.srpipeline.stages.VulkanPipeline
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Full-res burst through the app-integrated pipeline
 * ([VulkanPipeline.run] from the shared tools module, same config
 * recipe as the desktop CLI: full 3060x4080 frames, scale 1, LUT on).
 * Frame count via `-e rawlensSrpCount N` (default: all pushed DNGs,
 * cycling the burst in sorted order when N exceeds it); writes
 * `merged-device-fullres[N].dng` to the
 * app external dir. Pull it and compare against the desktop reference
 * run over the same cycled sequence under the envelope gate. Test
 * asserts rc==0s + output exists + logs wall/heap; pixel identity is
 * checked on the host (no multi-MB blob in test output).
 *
 * Burst + LUT must be pushed beforehand to /data/local/tmp/sr-burst
 * (world-readable, survives app reinstalls).
 *
 * Opt-in: `-e rawlensSrpFullres true`.
 */
@RunWith(AndroidJUnit4::class)
class SrpPipelineFullresDeviceTest {
    private fun assetBytes(name: String): ByteArray {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // -e rawlensSrpSpvDir <dir>: shader A/B without reinstalling.
        InstrumentationRegistry.getArguments().getString("rawlensSrpSpvDir")?.let { dir ->
            File(dir, "$name.spv").takeIf { it.isFile }?.let { return it.readBytes() }
        }
        return context.assets.open("sr_spv/$name.spv").use { it.readBytes() }
    }

    @Test fun burstFullresMergesOnDevice() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e rawlensSrpFullres true to run the on-device full-res burst",
            args.getString("rawlensSrpFullres") == "true",
        )
        try {
            SrpBridge.loadLibrary()
        } catch (e: UnsatisfiedLinkError) {
            assumeTrue("libsrpipeline.so unavailable: ${e.message}", false)
        }
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // Phase heap + stage clock: the live-set curve is load-bearing
        // under the 512 MB ceiling (set before first VulkanPipeline use).
        System.setProperty("srpipeline.profile", "true")
        // Change one precision policy per headless A/B run.
        for ((argument, property) in listOf(
            "rawlensSrpHalfRaw" to "srpipeline.halfRaw",
            "rawlensSrpHalfAcc" to "srpipeline.halfAcc",
            "rawlensSrpHalfStorage" to "srpipeline.half",
        )) {
            args.getString(argument)?.let { System.setProperty(property, it) }
        }
        // -e rawlensSrpDump DIR: per-frame flows and robustness maps of either path.
        System.setProperty("srpipeline.rDump", args.getString("rawlensSrpDump") ?: "")
        System.setProperty("srpipeline.sync", args.getString("rawlensSrpSync") ?: "false")
        // Burst dir + frame count are runner args so proofs are not tied
        // to one staging dir (`-e rawlensSrpDir /data/local/tmp/...`,
        // `-e rawlensSrpCount N`); the LUT is the single `*.npz` in the
        // dir, validated against the burst like the desktop CLI does.
        val burstDir = File(args.getString("rawlensSrpDir") ?: "/data/local/tmp/sr-burst")
        val listing = burstDir.list() ?: emptyArray()
        Log.i("SrpFullresDevice", "burst dir ${burstDir.absolutePath} lists ${listing.size}: " +
            listing.sorted().take(10).joinToString(","))
        val frames = listing.filter { it.lowercase().endsWith(".dng") }
            .map { File(burstDir, it) }.filter { it.isFile }.sortedBy { it.name }
        // Frame count (default: all pushed DNGs): longer proofs cycle
        // the burst in sorted order (frame[i] = frames[i % size]), so
        // the sequence matches a desktop dir with the same cycling.
        // Memory is per-frame steady, so count costs wall time, not heap.
        val count = args.getString("rawlensSrpCount")?.toIntOrNull() ?: frames.size
        require(count in 2..64) { "rawlensSrpCount must hold 2..64 frames" }
        assumeTrue("push burst DNGs to ${burstDir.absolutePath} first", frames.isNotEmpty())
        val seq = (0 until count).map { frames[it % frames.size] }
        Log.i("SrpFullresDevice", "frame count $count (cycled over ${frames.size})")
        val lutFiles = listing.filter { it.lowercase().endsWith(".npz") }
            .map { File(burstDir, it) }.filter { it.isFile }
        // The pushed LUT is only read without `-e rawlensSrpLut gen`.
        val genLut = args.getString("rawlensSrpLut") == "gen"
        assumeTrue("push exactly one noise LUT (*.npz) next to the burst first",
            genLut || lutFiles.size == 1)
        val lutFile = lutFiles.firstOrNull()
        val outDir = context.getExternalFilesDir(null)
            ?: context.filesDir

        val t0 = System.nanoTime()
        val handle = SrpBridge.nativeCreate()
        assumeTrue("no Vulkan compute device", handle != 0L)
        try {
            Log.i("SrpFullresDevice", "device: ${SrpBridge.nativeDeviceInfo(handle)}")
            val refPath = seq[0].absolutePath
            val refMeta = DngRead.readMeta(refPath)
            // The reference decodes through a temp (dead before the
            // pipeline's init window); the shared decode staging is
            // allocated lazily by the first comparison thunk, so it is
            // not live during init either. Every decode fully rewrites
            // the buffer, so reuse is aliasing-safe.
            var refBox: Array<FloatArray>? =
                DngRead.readNormalized(refPath, refMeta)
            // Frames decode into the pipeline-lent staging (same bytes
            // as a private buffer): no 50 MB decode staging lives
            // alongside the loop state.
            val compImgs = seq.drop(1).map { f ->
                { stage: java.nio.ByteBuffer ->
                    DngRead.readNormalizedInto(f.absolutePath, DngRead.readMeta(f.absolutePath), stage)
                }
            }
            val h = refBox!!.size
            val w = refBox!![0].size
            // Our own noise estimate, never the DNG NoiseProfile (as MfsrMerge).
            val (alpha, beta) = com.rawlens.srpipeline.stages.SceneNoise.estimate(refBox!!)
            // -e rawlensSrpLut gen: the in-app generator (cached per
            // profile, as MfsrMerge) instead of the pushed Python LUT.
            val curves = if (args.getString("rawlensSrpLut") == "gen") {
                val t0 = android.os.SystemClock.elapsedRealtime()
                NoiseLutGen.cached(java.io.File(context.cacheDir, "noise_lut"), alpha, beta).also {
                    Log.i("SrpFullresDevice", "noise LUT gen ${android.os.SystemClock.elapsedRealtime() - t0} ms")
                }
            } else NoiseLut.load(lutFile!!.absolutePath, alpha, beta)
            val srpScale = args.getString("rawlensSrpScale")?.toFloatOrNull() ?: 1f
            val snr = args.getString("rawlensSrpSnr")?.toDoubleOrNull() ?: BurstConfig.estimateSnr(refBox!!, alpha, beta)
            val fin = BurstConfig.finalize(snr)
            // -e rawlensSrpAlignV2 true: alignment v2 (binomial pyramid, candidate hand-off, flow median).
            val alignV2 = args.getString("rawlensSrpAlignV2") == "true"
            val twoBand = args.getString("rawlensSrpTwoBand") == "true"
            val levels = if (alignV2) BurstConfig.alignV2Levels(fin.tileSize, h, w)
                else BurstConfig.AlignLevels(listOf(1, 2, 4, 4), fin.tileSizes, List(4) { if (it == 0) 1 else 4 })
            val factors = levels.factors
            BurstConfig.sanitize(1f, fin.tileSize, factors, levels.tileSizes, h, w)
            // -e rawlensSrpApp true: the exact app recipe (MfsrMerge.runEngine defaults, kMin etc.
            // from SrTuning), so timings and the output hash stand for the shutter path.
            val app = args.getString("rawlensSrpApp") == "true"
            val tuning = com.rawlens.srpipeline.stages.SrTuning.APP_DEFAULT
            val config = if (app) PipelineConfig(
                scale = srpScale, bayer = true, factors = factors, tileSizes = levels.tileSizes,
                searchRadii = levels.searchRadii, alignV2 = alignV2,
                greyMethod = "FIR7",
                refineMobileCpuFlow = args.getString("rawlensSrpHalideRefine") != "false",
                mobileCpuMatcher = if (args.getString("rawlensSrpHalide") == "true") {
                    { raw, width, height -> HalideAlignmentProbe.open(raw, width, height) }
                } else null,
                kernelParams = tuning.kernelParams(fin),
                kernelPreprocessing = "gat",
                kernelAlpha = FloatArray(4) { alpha[it].toFloat() },
                kernelBeta = FloatArray(4) { beta[it].toFloat() },
                robustnessParams = tuning.robustnessParams(haveNoiseLut = true, s3 = true),
                robustnessEnabled = true,
                sigmaSqCurve = curves.sigmaSq, dSqCurve = curves.dSq,
                memoryTight = true, colourDiff = floatArrayOf(1.9f, 1.7f),
                chromaScale = tuning.chromaScale(srpScale), icaIterations = tuning.icaIterations,
                continuousMotion = true, detailReconstruction = true, noiseEvening = true,
                lateralCa = true, ghostGrow = true, blurGamma = 1f, blackPedestal = true,
            ) else PipelineConfig(
                // -e rawlensSrpScale 2: 2x super-resolution output (default 1).
                scale = srpScale, bayer = true, factors = factors, tileSizes = levels.tileSizes,
                searchRadii = levels.searchRadii, alignV2 = alignV2,
                // -e rawlensSrpGrey FIR7|FIR11|FIR15 (mobile FIR grey) or FFT (default).
                greyMethod = args.getString("rawlensSrpGrey") ?: "FFT",
                kernelParams = KernelParams(
                    kDetail = fin.kDetail.toFloat(), kDenoise = fin.kDenoise.toFloat(),
                    dTh = fin.dTh.toFloat(), dTr = fin.dTr.toFloat()),
                kernelPreprocessing = "gat",
                kernelAlpha = FloatArray(4) { alpha[it].toFloat() },
                kernelBeta = FloatArray(4) { beta[it].toFloat() },
                robustnessParams = RobustnessParams(noiseCorrection = true),
                robustnessEnabled = true,
                sigmaSqCurve = curves.sigmaSq, dSqCurve = curves.dSq,
                icaIterations = 3,
                // Collect after every frame: GC timing must not decide
                // survival at the 512 MB ceiling (values-identical).
                memoryTight = true,
                // -e rawlensSrpColourDiff true: the app's default zipper-fix
                // colour-difference merge (WB 1,1: same cost as the app).
                colourDiff = if (twoBand || args.getString("rawlensSrpColourDiff") == "true") floatArrayOf(1f, 1f) else null,
                // -e rawlensSrpTwoBand true: opt into experimental two-band reconstruction (implies colourDiff).
                twoBand = if (twoBand) com.rawlens.srpipeline.stages.TwoBandReconstruction.Params() else null,
            )
            Log.i("SrpFullresDevice", "fullres ${w}x$h snr=%.2f tile=%d".format(snr, fin.tileSize))
            val fft = assetBytes("fft")
            // The thunk hands the decoded reference to the pipeline and
            // releases it: the 50 MB frame dies with the ref phase.
            val refThunk = {
                val r = refBox!!
                refBox = null
                r
            }
            val greenFit = if (app && srpScale == 1f) com.rawlens.srpipeline.stages.GreenNormalTile.createResident(
                handle, assetBytes("green_residual"), assetBytes("green_normal_resident"),
                w, h, config.tileSizes.first(), count) else null
            val tMerge = System.nanoTime()
            val rgb = VulkanPipeline.run(
                refThunk, compImgs, config, handle,
                AlignGpu.Spirvs(
                    align = assetBytes("align"), corr = assetBytes("corr"),
                    fft = fft, ica = assetBytes("ica"), corrDirect = assetBytes("corr_direct"), icaWg = assetBytes("ica_wg"),
                    // -e rawlensSrpAlignWg true: workgroup-per-tile L1 search.
                    alignWg = if (app || args.getString("rawlensSrpAlignWg") == "true") assetBytes("align_wg") else null,
                    argminWg = if (app || args.getString("rawlensSrpArgminWg") == "true") assetBytes("corr_argmin_wg") else null,
                    l2Fused = if (app || args.getString("rawlensSrpL2Fused") == "true") assetBytes("corr_l2_fused") else null,
                    flowPick = if (alignV2) assetBytes("flow_pick") else null),
                VulkanPipeline.Spirvs(
                    gat = assetBytes("gat"), grad = assetBytes("grad"),
                    kernels = assetBytes("kernels"), divide = assetBytes("divide"),
                    robust = assetBytes("robustness"),
                    mergeSplat = assetBytes("merge_splat"),
                    fft = fft, corr = assetBytes("corr"), greyFft = assetBytes("grey_fft"), greyFir = assetBytes("grey_fir"),
                    // -e rawlensSrpResident true: resident grey + GPU moving pyramid.
                    pyrDown = if (app || args.getString("rawlensSrpResident") == "true") assetBytes("pyr_down") else null,
                    mergeTwoBand = if (twoBand) assetBytes("merge_twoband") else null,
                    twoBandResolve = if (twoBand) assetBytes("twoband_resolve") else null,
                    twoBandDct = if (twoBand) assetBytes("twoband_dct") else null,
                    twoBandTensor = if (twoBand) assetBytes("twoband_tensor") else null,
                    robFeather = if (twoBand) assetBytes("rob_feather") else null,
                    noiseAcc = if (app) assetBytes("noise_acc") else null,
                    noiseEven = if (app) assetBytes("noise_even") else null,
                    caWarp = if (app) assetBytes("ca_warp") else null,
                    // -e rawlensSrpMobile false: staged path for A/B; rawlensSrpSync true: fenced stage timings.
                    mobile = if (app && args.getString("rawlensSrpMobile") != "false")
                        VulkanPipeline.MobileSpirvs.load(::assetBytes) else null),
                // Native output like MfsrMerge: a 2x frame (600 MB) cannot be a heap direct buffer.
                output = SrpBridge.nativeFloats((w * srpScale).toInt() * (h * srpScale).toInt() * 3),
                greenFit = greenFit,
            )
            greenFit?.close()
            // Wall of VulkanPipeline.run and a hash of the raw float output (bit-exact A/B gate).
            val mergeS = (System.nanoTime() - tMerge) / 1e9
            val crc = java.util.zip.CRC32().also { c -> rgb.rewind(); c.update(rgb); rgb.rewind() }.value
            Log.i("SrpFullresDevice", "merge wall %.2fs crc=%08x bytes=%d".format(mergeS, crc, rgb.capacity()))
            val outH = (h * srpScale).toInt()
            val outW = (w * srpScale).toInt()
            VulkanPipeline.nanToBlack(rgb.asFloatBuffer(), outH * outW * 3)
            rgb.rewind()
            VulkanPipeline.flipRowsInPlace(rgb.asFloatBuffer(), outW, outH)
            val profile = SrpBridge.readDngColorProfile(refPath)
            val orientation = SrpBridge.readDngOrientation(refPath)
            val outName = if (count == 8) "merged-device-fullres.dng"
                else "merged-device-fullres$count.dng"
            val out = File(outDir, outName).absolutePath
            val rc = SrpBridge.writeDng(out, outW, outH, rgb, profile.make, profile.model,
                profile.colorMatrix, profile.neutral, profile.illuminant, orientation)
            assertEquals("writeDng status", 0, rc)
            val wall = (System.nanoTime() - t0) / 1e9
            val rt = Runtime.getRuntime()
            val javaMb = (rt.totalMemory() - rt.freeMemory()) / 1048576.0
            Log.i("SrpFullresDevice",
                "wrote $out (${outW}x$outH) in %.1fs javaHeap=%.0fMB nativeHeap=%.0fMB".format(
                    wall, javaMb, Debug.getNativeHeapAllocatedSize() / 1048576.0))
            assertTrue("output missing", File(out).length() > 0)
        } finally {
            SrpBridge.nativeDestroy(handle)
        }
    }
}
