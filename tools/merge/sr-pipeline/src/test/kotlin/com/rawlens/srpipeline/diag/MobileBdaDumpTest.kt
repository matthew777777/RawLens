// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.diag

import com.rawlens.srpipeline.SrpBridge
import com.rawlens.srpipeline.stages.AlignGpu
import com.rawlens.srpipeline.stages.BurstConfig
import com.rawlens.srpipeline.stages.KernelParams
import com.rawlens.srpipeline.stages.PipelineConfig
import com.rawlens.srpipeline.stages.RobustnessParams
import com.rawlens.srpipeline.stages.VulkanPipeline
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * MobileMerge output dump for the device-address (srp:bda) check: run once plain and once with
 * -PsrpBda=1, then compare the two dump folders byte for byte. The bda path only changes how the
 * output-sized buffers are addressed, so the outputs must be identical.
 * Run: ./gradlew :tools:sr-pipeline:test --tests '*MobileBdaDumpTest*' -PsrpDiag=1
 *      -PsrpLib=$PWD/tools/merge/sr-pipeline/build/host/libsrpipeline_jni.dylib [-PsrpBda=1] -i
 */
class MobileBdaDumpTest {
    private val spvDir = System.getProperty("srpipeline.spvdir")?.takeIf { it.isNotEmpty() } ?: "build/host"
    private fun spv(name: String) = File(spvDir, "$name.spv").readBytes()

    @Test
    fun dumpMobileOutputs() {
        assumeTrue(System.getProperty("srpipeline.diag", "").isNotEmpty())
        val lib = System.getProperty("srpipeline.lib", "")
        assumeTrue("needs -PsrpLib", lib.isNotEmpty())
        System.load(lib)
        val bda = System.getProperty("srpipeline.bda", "").let { it == "1" || it == "true" }
        val img = System.getProperty("srpipeline.img", "").let { it == "1" || it == "true" }   // -PsrpImg=1: flat output images
        val out = File("build/bda-dump/" + if (img) "img" else if (bda) "bda" else "plain").apply { mkdirs() }
        val handle = SrpBridge.nativeCreate()
        check(handle != 0L) { "no Vulkan device" }
        try {
            val align = AlignGpu.Spirvs(align = spv("align"), corr = spv("corr"), fft = spv("fft"), ica = spv("ica"),
                corrDirect = spv("corr_direct"), icaWg = spv("ica_wg"), alignWg = spv("align_wg"),
                argminWg = spv("corr_argmin_wg"), l2Fused = spv("corr_l2_fused"))
            val stages = VulkanPipeline.Spirvs(gat = spv("gat"), grad = spv("grad"), kernels = spv("kernels"),
                divide = spv("divide"), robust = spv("robustness"), mergeSplat = spv("merge_splat"), fft = spv("fft"),
                corr = spv("corr"), greyFft = spv("grey_fft"), greyFir = spv("grey_fir"), pyrDown = spv("pyr_down"),
                noiseAcc = spv("noise_acc"), noiseEven = spv("noise_even"), caWarp = spv("ca_warp"),
                mobile = VulkanPipeline.MobileSpirvs.load(::spv))
            val t = Sr2xTruthTest()
            val (a0, b0) = 8e-4 to 2e-5
            val rng = java.util.Random(5)
            val shifts = listOf(0.0 to 0.0) + List(7) { (rng.nextDouble() * 6 - 3) to (rng.nextDouble() * 6 - 3) }
            val frames = shifts.mapIndexed { k, (sx, sy) -> t.frame(sx, sy, a0, b0, 100L + k) }
                .map { f -> Array(2 * f.size) { y -> FloatArray(2 * f[0].size) { x -> f[y % f.size][x % f[0].size] } } }
            val fin = BurstConfig.finalize(BurstConfig.estimateSnr(frames[0], DoubleArray(4) { a0 }, DoubleArray(4) { b0 }))
            for (halfAcc in listOf("1", "0")) for (scale in listOf(1f, 2f)) {
                System.setProperty("srpipeline.halfAcc", halfAcc)
                val c = PipelineConfig(scale = scale, bayer = true, greyMethod = "FIR7", factors = listOf(1, 2, 4, 4),
                    tileSizes = listOf(32, 32, 32, 16),
                    kernelParams = KernelParams(fin.kDetail.toFloat(), fin.kDenoise.toFloat(), fin.dTh.toFloat(), fin.dTr.toFloat()),
                    kernelPreprocessing = "gat", kernelAlpha = FloatArray(4) { a0.toFloat() }, kernelBeta = FloatArray(4) { b0.toFloat() },
                    robustnessParams = RobustnessParams(noiseCorrection = false, s3 = true), robustnessEnabled = true,
                    icaIterations = 3, colourDiff = floatArrayOf(1f, 1f), chromaScale = if (scale > 1f) 2f else 1f,
                    continuousMotion = true, detailReconstruction = true, noiseEvening = true, lateralCa = true)
                val buf = VulkanPipeline.run({ frames[0].map { it.copyOf() }.toTypedArray() },
                    frames.drop(1).map { f -> { _: ByteBuffer -> f.map { it.copyOf() }.toTypedArray() } },
                    c, handle, align, stages)
                buf.rewind()
                val bytes = ByteArray(buf.remaining()); buf.order(ByteOrder.LITTLE_ENDIAN).get(bytes)
                File(out, "acc${halfAcc}_x${scale.toInt()}.f32").writeBytes(bytes)
                println("bda-dump ${out.name} acc=$halfAcc x$scale ${bytes.size} bytes")
            }
        } finally {
            System.clearProperty("srpipeline.halfAcc")
            SrpBridge.nativeDestroy(handle)
        }
    }
}
