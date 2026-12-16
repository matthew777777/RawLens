// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
package com.rawlens.srpipeline.stages

import com.rawlens.srpipeline.SrpBridge
import com.rawlens.srpipeline.SrpBridge.SAMPLED
import com.rawlens.srpipeline.SrpBridge.STORAGE
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Callable
import java.util.concurrent.Executors

/**
 * Mobile path of [VulkanPipeline.run] for the app recipe (1 context, Bayer,
 * colour differences, FIR grey, Wronski kernels): same stages and formulas,
 * reorganised for Mali and Adreno.
 *
 * - Everything after alignment is recorded into one command buffer per frame
 *   and submitted without waiting; a worker decodes the next frame straight
 *   into that frame's mapped upload buffer meanwhile (two frame slots).
 * - Robustness, kernels, colour differences, the green fit and noise evening
 *   read each other's device buffers: no readback or re-upload.
 * - Per-frame inputs live in images: the texture unit serves the gathers, which
 *   otherwise bind the load/store unit on Mali (merge 43 -> 6 cycles per pixel).
 * - Scratch is aliased between stages whose lifetimes do not overlap; batches
 *   run in order with a barrier before every dispatch.
 */
internal class MobileMerge(
    private val handle: Long,
    private val config: PipelineConfig,
    private val spirvs: VulkanPipeline.Spirvs,
    private val mobile: VulkanPipeline.MobileSpirvs,
    private val greenFit: GreenNormalTile?,
    private val w: Int,
    private val h: Int,
    private val frames: Int,
) : AutoCloseable {
    companion object {
        private const val HOLE_PROBES = 128
        /** Groups of 256 per [runGrid] dispatch: 8.4 M items, half the 65535 limit. */
        private val CHUNK_GROUPS get() = System.getProperty("srpipeline.chunkGroups")?.toIntOrNull()?.coerceIn(1, 32768) ?: 32768

        /** Set `-Dsrpipeline.mobile=false` for the staged path, `srpipeline.sync=true` to fence every dispatch. */
        private val enabled get() = System.getProperty("srpipeline.mobile", "true") == "true"

        fun supports(c: PipelineConfig, s: VulkanPipeline.Spirvs): Boolean =
            enabled && s.mobile != null && s.greyFir != null && s.pyrDown != null && c.bayer && c.colourDiff != null &&
                c.twoBand == null && !c.mobilePolynomial && c.continuousMotion && c.detailReconstruction &&
                c.robustnessEnabled && c.kernelPreprocessing == "gat" && c.frameEqualize == 0f &&
                c.alignmentPreprocessing == null && c.factors.first() == 1 && c.greyMethod.startsWith("FIR") &&
                c.run { !alignV2 && flowUpscaleMode == "bilinear" && edgeExtendFlow &&
                    EndToEnd.loopConfig(this).let { l -> l.metrics.indices.all { i ->
                        l.searchRadii[i] <= (if (l.metrics[i] == BlockMetric.L1) 1 else 4) && l.tileSizes[i] % (if (l.metrics[i] == BlockMetric.L1) 4 else 2) == 0 } } } &&
                c.kernelParams.selection != SelectionLaw.PAPER && !c.kernelParams.paperAnisotropy
    }

    private val sync = System.getProperty("srpipeline.sync", "false") == "true"
    private val profile = System.getProperty("srpipeline.profile", "false") == "true"
    private val clock = LinkedHashMap<String, Long>()
    private val owned = ArrayList<Long>()
    private val mapped = ArrayList<Long>()
    private val images = ArrayList<Long>()
    /** SrpImageAlias views (view only) -> owner image; freed before their owner. */
    private val aliases = HashMap<Long, Long>()

    private fun <T> timed(what: String, block: () -> T): T {
        val t0 = System.nanoTime()
        try { return block() } finally { synchronized(clock) { clock[what] = (clock[what] ?: 0L) + System.nanoTime() - t0 } }
    }
    private fun ok(what: String, rc: Int) = require(rc == 0) { "MobileMerge: $what failed with status $rc" }
    private fun own(r: Long, bytes: Long = 0L): Long {
        require(r != 0L) { "MobileMerge: buffer allocation failed" }; owned.add(r); track(r, bytes); return r }
    private fun res(n: Long) = own(SrpBridge.createResident(handle, n), 4 * n)
    private fun host(n: Long) = own(SrpBridge.nativeCreateHostResident(handle, n), 4 * n)

    /** SRP_MEM_LOG=1: live / peak GPU bytes of this merge, and what is alive at the peak (by source line). */
    private val memLog = System.getenv("SRP_MEM_LOG") == "1" || System.getProperty("srpipeline.memLog") == "1"
    private val liveBytes = HashMap<Long, Pair<Int, Long>>()
    private var live = 0L
    private var peak = 0L
    private var peakSet: List<Pair<Int, Long>> = emptyList()
    private fun track(r: Long, bytes: Long) {
        if (!memLog || bytes <= 0L) return
        val line = Throwable().stackTrace.firstOrNull { it.className.startsWith(MobileMerge::class.java.name) &&
            it.methodName !in setOf("track", "own", "res", "host", "image", "halfImage", "upload") && !it.methodName.startsWith("access") }?.lineNumber ?: -1
        liveBytes[r]?.let { live -= it.second }
        liveBytes[r] = line to bytes; live += bytes
        if (live > peak) { peak = live; peakSet = liveBytes.values.toList() }
    }
    private fun untrack(r: Long) { if (memLog) liveBytes.remove(r)?.let { live -= it.second } }
    private fun memReport(at: String) {
        if (!memLog) return
        println("sr-pipeline mem $at: live %.0f MB, peak %.0f MB (%.1f B/px)".format(live / 1048576.0, peak / 1048576.0, peak.toDouble() / px))
        if (at == "end") for ((line, b) in peakSet.groupBy({ it.first }, { it.second }).mapValues { it.value.sum() }.entries.sortedByDescending { it.value })
            println("  line %4d  %7.1f MB  %5.2f B/px".format(line, b / 1048576.0, b.toDouble() / px))
    }
    private fun mapOf(r: Long, n: Long): ByteBuffer {
        val b = requireNotNull(SrpBridge.nativeMapResident(handle, r, n)) { "MobileMerge: map failed" }
        mapped.add(r)
        return b.order(ByteOrder.nativeOrder())
    }

    private val scale = config.scale

    /**
     * Stage probes (always at 2x; srpipeline.probe=1 / SRP_PROBE=1 at 1x): sample an output-sized host buffer in place
     * after the frame merge, the divide, the evening and the finish and log, per third of its length (~ image rows),
     * the fraction of finite and non-zero values and the mean. Adreno 830/840 2x came out ~all zero with every
     * merge switch off (Test Lab S26 2026-12-09); a tester's logcat then names the stage that zeroes it.
     */
    private val probeOn = scale > 1f || System.getenv("SRP_PROBE") == "1" || System.getProperty("srpipeline.probe") == "1"
    private fun probe(stage: String, r: Long, packed: Boolean = false) {
        if (!probeOn || imgOut || r == 0L || r in mapped) return
        // Map, sample, unmap (Vulkan memory maps once at a time; the CA fit maps the same buffer later).
        val b = SrpBridge.nativeMapResident(handle, r, total) ?: return println("sr-pipeline probe $stage: map failed")
        try {
            val ints = b.order(ByteOrder.nativeOrder()).asIntBuffer()
            val step = maxOf(1L, total / 300_000L) or 1L
            val parts = (0 until 3).joinToString(" ") { t ->
                var n = 0L; var finite = 0L; var nonZero = 0L; var sum = 0.0
                var i = total * t / 3
                val end = total * (t + 1) / 3
                while (i < end) {
                    val bits = ints.get(i.toInt()); n++
                    if (packed) { if (bits != 0) nonZero++; finite++ } else {
                        val v = Float.fromBits(bits)
                        if (v.isFinite()) { finite++; sum += v; if (v != 0f) nonZero++ }
                    }
                    i += step
                }
                "%s[f=%.3f nz=%.3f m=%.4g]".format(listOf("top", "mid", "bot")[t], finite.toDouble() / n, nonZero.toDouble() / n, sum / maxOf(1L, finite))
            }
            println("sr-pipeline probe $stage ${outW}x$outH: $parts")
        } catch (e: RuntimeException) {
            println("sr-pipeline probe $stage failed: $e")
        } finally { SrpBridge.nativeUnmapResident(handle, r) }
    }
    private fun probeAcc(stage: String) = if (packedAcc) probe("$stage acc(fp16)", accRes, packed = true)
        else { probe("$stage num", numRes); probe("$stage den", denRes) }
    private val outW = (w * scale).toInt()
    private val outH = (h * scale).toInt()
    private val px = w.toLong() * h
    private val gw = w / 2
    private val gh = h / 2
    private val n = gw.toLong() * gh
    private val outPx = outW.toLong() * outH
    private val total = 3 * outPx
    private val tile = config.tileSizes.first()
    private val loop = EndToEnd.loopConfig(config)
    private val wb = config.colourDiff!!
    private val rp = config.robustnessParams

    private fun image(iw: Int, ih: Int, channels: Int) = SrpBridge.nativeCreateImage(handle, iw, ih, channels).also {
        require(it != 0L) { "MobileMerge: image allocation failed" }; images.add(it)
        track(it, iw.toLong() * ih * (channels and 0xff) * (if (channels and 0x100 != 0) 2 else 4)) }
    /**
     * fp16 storage for the RAW images and the quarter-res maps: decided once, by allocating the
     * first such image. Needs every writer's twin and R16F/RGBA16F storage (native refuses otherwise).
     */
    private val half: Boolean = VulkanPipeline.halfStorage && mobile.hasHalf && listOf(1, 4).all { c ->
        // Probe both formats before any real allocation: the shader set is chosen once for all images.
        val r = SrpBridge.nativeCreateImage(handle, 1, 1, c or 0x100)
        if (r != 0L) SrpBridge.nativeFreeImage(handle, r)
        r != 0L
    }.also { if (!it && VulkanPipeline.halfStorage && mobile.hasHalf) println("sr-pipeline mobile: fp16 images unsupported, using fp32") }
    private fun halfImage(iw: Int, ih: Int, channels: Int): Long = image(iw, ih, if (half) channels or 0x100 else channels)
    /** RAW images in fp16 too (alignment reads them): separate switch, see [VulkanPipeline.halfRaw]. */
    private val rawHalf = half && VulkanPipeline.halfRaw && config.mobileCpuMatcher == null
    /** Alignment pyramid, grey temp and colour difference (+ green) in fp16: their writers' _h twins. */
    private val pyrHalf = half && VulkanPipeline.halfPyramid && mobile.hasPyrHalf
    private fun pyrImage(iw: Int, ih: Int) = if (pyrHalf) halfImage(iw, ih, 1) else image(iw, ih, 1)
    /**
     * Frame upload buffers (two: the next frame packs while this one merges). With [rawHalf] they hold the
     * frame as packed fp16 (rounded on the CPU, read by raw_image_h): 2 B per sensor pixel each instead of 4,
     * the same values the fp16 RAW images would get anyway. The CPU matcher reads fp32 and keeps them fp32.
     */
    private val stageFloats = if (rawHalf) (px + 1) / 2 else px
    /**
     * [PipelineConfig.lowMemory]: both slots alias one upload buffer and one RAW image; on the GPU the frame loop runs
     * serially (the next frame's CPU decode still overlaps the current merge).
     */
    // srpipeline.lowMem=0/1 overrides the plan (device A/B, MergeMemoryDeviceTest.mfsrVariants).
    private val lowMem = (System.getProperty("srpipeline.lowMem")?.let { it == "1" } ?: config.lowMemory) && config.mobileCpuMatcher == null
    private val frameRes = if (lowMem) res(stageFloats).let { r -> LongArray(2) { r } } else LongArray(2) { res(stageFloats) }
    private val frameMap = if (lowMem) mapOf(frameRes[0], stageFloats).let { m -> Array(2) { m } }
        else Array(2) { mapOf(frameRes[it], stageFloats) }
    private fun padded(v: Int) = (v + loop.tileSize - 1) / loop.tileSize * loop.tileSize
    /** Alignment on the half-res Bayer-quad grey ([VulkanPipeline.halfAlign]): levels 4x smaller, flow x 2 on download. */
    private val halfAlign = VulkanPipeline.halfAlign && mobile.has("grey_half_img") && config.mobileCpuMatcher == null
    private val alignScale = if (halfAlign) 2 else 1
    /** Coarse-first level shapes (rows, cols) of the circularly padded frame (half size with [halfAlign]). */
    private val shapes = Resample.pyramidShapes(padded(h) / alignScale, padded(w) / alignScale, loop.factors, loop.binomialPyramid)
    private val levels = loop.factors.size
    /** Raw image of the frame being merged and of the next one, already aligning. */
    private val rawImg = (if (lowMem) 1 else 2).let { k -> LongArray(k) { if (rawHalf) halfImage(w, h, 1) else image(w, h, 1) } }
        .let { if (lowMem) LongArray(2) { _ -> it[0] } else it }
    /** Colour differences; before that the FIR grey and pyramid temporary. */
    private val cdImg = pyrImage(padded(w), padded(h))
    private val refLevels = shapes.map { (lh, lw) -> pyrImage(lw, lh) }
    private val movLevels = shapes.map { (lh, lw) -> pyrImage(lw, lh) }
    /** Finest tile halves with [halfAlign]: the same tile grid in sensor pixels. */
    private fun tileOf(p: Int) = loop.tileSizes[levels - 1 - p] / (if (p == levels - 1) alignScale else 1)
    // At least one tile per level: small frames with large (low-SNR) tiles left coarse levels empty.
    private fun tilesX(p: Int) = maxOf(1, shapes[p].second / tileOf(p))
    private fun tilesY(p: Int) = maxOf(1, shapes[p].first / tileOf(p))
    private val ftx = tilesX(levels - 1)
    private val fty = tilesY(levels - 1)
    private val flowN = 2L * ftx * fty
    private val hessRes = LongArray(levels) { res(4L * tilesX(it) * tilesY(it)) }
    /** Flow of the coarser levels; the finest is [flowRes]. */
    private val coarseFlow = LongArray(levels - 1) { res(2L * tilesX(it) * tilesY(it)) }
    private val tieRes = res((0 until levels).maxOf { tilesX(it).toLong() * tilesY(it) })
    private val flowRes = LongArray(2) { res(flowN) }
    private val flowMap = Array(2) { mapOf(flowRes[it], flowN) }
    private val fieldImg = image(ftx, fty, 4)
    /** Green at every sensor site (directional fill); during alignment the finest moving level. */
    private val greenImg = if (halfAlign) pyrImage(padded(w), padded(h)) else movLevels.last()
    /** Kernel covariances; before that the frame's local means. */
    private val covImg = halfImage(gw, gh, 4)
    /** Periodic-texture guard for the kernel green (period_guard.comp, SRP_PERIOD_GUARD=1): one weight per 16 px tile. */
    private val periodGuard = VulkanPipeline.periodGuard && mobile.has("period_guard") && !halfAlign
    private val guardW = (w + 15) / 16
    private val guardH = (h + 15) / 16
    private val guardImg = image(if (periodGuard) guardW else 1, if (periodGuard) guardH else 1, 1)
    private val refImg = halfImage(gw, gh, 4)
    private val kernGrey = halfImage(gw, gh, 1)
    private val rTmp = halfImage(gw, gh, 1)
    private val ghost = halfImage(gw, gh, 1)
    private val work = halfImage(gw, gh, 1)
    /** rob_window2d cannot run in place (halo reads): the ghost mean lands here, then the dilation reads it. */
    private val ghost2 = if (mobile.has("rob_window2d")) halfImage(gw, gh, 1) else 0L
    private val rImg = halfImage(gw, gh, 1)
    private val scoreW = maxOf(1, w / 8)
    private val scoreH = maxOf(1, h / 8)
    private val scores = res(scoreW.toLong() * scoreH)
    private val coverage = res(n)
    /** S.3 map of the reference (unused without S.3). */
    private val hfImg = if (rp.s3) halfImage(gw, gh, 1) else kernGrey
    /**
     * Packed fp16 accumulators (rawr): numerator + denominator in one 12 B/out-px buffer, added in
     * fp32 and rounded once per frame. The fp32 num/den pair only exists in [finish], after the
     * frame loop's working set is freed, so the loop peak drops by 12 B per output pixel.
     */
    private val packedAcc = half && VulkanPipeline.halfAcc && mobile.hasAcc
    /**
     * Output-sized buffers (num/den or the packed accumulator, and the image after the divide) beyond the
     * device's maxStorageBufferRange: Adreno reports 128 MiB, MFSR needs 144 MB at 12 MP 1x and 576 MB at
     * 2x. A descriptor only reaches the first 128 MiB (the rest read 0: black output on the S24 Ultra),
     * so the srp:bda twins take those buffers by device address. Elsewhere nothing changes.
     */
    private val storageLimit = SrpBridge.nativeMaxStorageRange(handle)
    /**
     * Image mode (Eszdman's suggestion, 2026-12-09; Zenfone 9 / Adreno 730 driver 0615 has no buffer device
     * address): the output-sized arrays become flat R32 storage images (texel i = (i mod L, i / L), log2 L in push
     * word 24), which maxStorageBufferRange does not bound on Adreno or Mali; the srp:bda shaders' _i / _ai twins
     * read them. SRP_IMG=1 forces it (desktop parity test).
     */
    private val imgOut: Boolean = (System.getenv("SRP_IMG") ?: System.getProperty("srpipeline.img")).let { it == "1" || it == "true" } ||
        (4 * total > storageLimit && !VulkanPipeline.forceBda && !(SrpBridge.nativeHasBda(handle) && mobile.hasBda(half && VulkanPipeline.halfAcc && mobile.hasAcc)))
    /** log2 of the flat images' row length: the smallest that keeps the rows within maxImageDimension2D. */
    private val lgL: Int = if (!imgOut) 0 else {
        val maxDim = SrpBridge.nativeMaxImageDim(handle).toLong()
        var lg = 12
        while (lg < 30 && ((total + (1L shl lg) - 1) shr lg) > maxDim) ++lg
        require((1L shl lg) <= maxDim) { "MobileMerge: ${(4 * total) shr 20} MiB output exceeds maxStorageBufferRange " +
            "(${storageLimit shr 20} MiB) and a ${maxDim}-texel image" }
        require(mobile.hasImg(half && VulkanPipeline.halfAcc && mobile.hasAcc)) { "MobileMerge: image twins (_i) missing" }
        println("sr-pipeline mobile: output arrays as images (${(4 * total) shr 20} MiB, maxStorageBufferRange ${storageLimit shr 20} MiB, " +
            "row ${1 shl lg}, maxImageDimension2D $maxDim)")
        lg
    }
    /** An output-sized array of [total] 32-bit values: a host resident, or in [imgOut] a flat R32F (R32UI: [uint]) image. */
    private fun outArray(uint: Boolean = false, mutable: Boolean = false): Long = if (!imgOut) host(total) else
        image(1 shl lgL, ((total + (1L shl lgL) - 1) shr lgL).toInt(), if (uint) 0x201 else if (mutable) 0x401 else 1)
    /** den: in [imgOut] with the evening twins, a mutable-format image so the evening's packed scratch is an R32UI alias. */
    private fun denArray(): Long = outArray(mutable = imgOut && mobile.img("pyr_even") != null)
    private fun freeOut(r: Long) {
        if (imgOut) { SrpBridge.nativeFreeImage(handle, r); images.remove(r) } else { SrpBridge.freeResident(handle, r); owned.remove(r) }
        untrack(r)
    }
    /** Binding size of an output array: [total] floats, or a storage image. */
    private val outSize: Long get() = if (imgOut) STORAGE else total
    private val bda: Boolean = !imgOut && (4 * total > storageLimit || VulkanPipeline.forceBda).also { on ->
        // Every other buffer is per sensor pixel or smaller and must fit one descriptor.
        val other = 4 * maxOf(px, 4 * n, if (VulkanPipeline.rexture && scale == 1f) px else 0L)
        require(other <= storageLimit) {
            "MobileMerge: ${other shr 20} MiB input buffers exceed this GPU's maxStorageBufferRange (${storageLimit shr 20} MiB)" }
        if (on && !imgOut) {
            require(mobile.hasBda(packedAcc)) { "MobileMerge: ${(4 * total) shr 20} MiB output exceeds maxStorageBufferRange " +
                "(${storageLimit shr 20} MiB) and the srp:bda shaders are missing" }
            require(SrpBridge.nativeResidentAddress(handle, frameRes[0]) != 0L) { "MobileMerge: ${(4 * total) shr 20} MiB output " +
                "exceeds maxStorageBufferRange (${storageLimit shr 20} MiB) and buffer device address is unavailable" }
            println("sr-pipeline mobile: output buffers by device address (${(4 * total) shr 20} MiB, maxStorageBufferRange " +
                "${storageLimit shr 20} MiB${if (4 * total <= storageLimit) ", forced" else ""})")
        }
    }
    private val accRes = if (packedAcc) outArray(uint = true) else 0L
    private var numRes = if (packedAcc) 0L else outArray()
    private var denRes = if (packedAcc) 0L else denArray()
    /** Address slot [slot] of a srp:bda shader (push words 24 + 2 slot, 25 + 2 slot) = [res]; [imgOut]: word 24 = log2 L. */
    private fun IntArray.addr(slot: Int, res: Long): IntArray {
        if (imgOut) { this[24] = lgL; return this }
        if (!bda) return this
        val a = SrpBridge.nativeResidentAddress(handle, res)
        require(a != 0L) { "MobileMerge: no device address for resident $res" }
        this[24 + 2 * slot] = a.toInt(); this[25 + 2 * slot] = (a ushr 32).toInt()
        return this
    }
    /** srp:bda twin of [what] when [bda] is on, else [plain]. */
    private fun bdaOr(what: String, plain: ByteArray): ByteArray = when {
        bda -> requireNotNull(mobile.bda(what, packedAcc)) { "$what _b missing" }
        imgOut -> requireNotNull(mobile.img(what, packedAcc && plain === mobile.acc(what))) { "$what _i missing" }
        else -> plain
    }
    private val evening = config.noiseEvening && spirvs.noiseEven != null
    /** Evening sums per guide px: packed fp16 half2 x 2 (noise_acc_img.comp), 2 words; was 4 fp32. */
    private val evenAccWords = 2 * n
    private val evenAcc = if (evening) res(evenAccWords) else 0L
    /**
     * pyr_even.comp in place of noise_even (scratch = den after the divide; cells: m + 2 ref grids, vec2). Not in [bda]
     * mode (it binds the image by descriptor): noise_even's srp:bda twin runs there. [imgOut]: its srp:img twins
     * (Adreno 830/840 2x, where buffers past 192 MiB are not reached).
     */
    private val pyrEven = evening && !bda && (!imgOut || mobile.img("pyr_even") != null) && VulkanPipeline.pyrEven && mobile.has("pyr_even")
    private val evenCell = 4 * maxOf(1, kotlin.math.round(scale).toInt())
    private val evenCellsRes = if (pyrEven) {
        val mx = (outW + evenCell - 1) / evenCell; val my = (outH + evenCell - 1) / evenCell
        res(2L * (mx.toLong() * my + 2L * ((mx + 1) / 2) * ((my + 1) / 2)))
    } else 0L
    /** Rexturation (rawr detail fit, rexture_fit.comp): 1x only; 16 B/px + 1 B/px while on. */
    private val rexture = VulkanPipeline.rexture && scale == 1f && mobile.has("rexture_fit")
    // Separate coefficient planes, one packed half2 per pixel (4 B/px each; was 2 fp32 = 8 B/px): 200 MB less at 12.5 MP.
    private val fitPlaneSize = if (rexture) px else 1L
    private val fitWeightSize = if (rexture) n else 1L
    private val fitBg = res(fitPlaneSize)
    /** ref_fallback.comp (rawr rx_finalize idea): few-frame areas blend toward a demosaic of the reference; not in [bda] mode. */
    private val fallback = evening && !bda && (!imgOut || mobile.img("ref_fallback") != null) &&
        VulkanPipeline.fallbackRange != null && mobile.has("ref_fallback")
    private val fitCenter = res(fitPlaneSize)
    private val fitAxial = res(fitPlaneSize)
    private val fitDiagonal = res(fitPlaneSize)
    private val fitW = res(fitWeightSize)
    private val lutN = config.sigmaSqCurve.size
    private val lutRes = upload(config.sigmaSqCurve + config.dSqCurve)
    private val abRes = upload(config.kernelAlpha + config.kernelBeta)
    private val kpRes = config.kernelParams.let { kp ->
        upload(floatArrayOf(kp.kDetail, kp.kDenoise, kp.dTh, kp.dTr, kp.kStretch, kp.kShrink,
            Float.fromBits(if ((System.getenv("SRP_KSEL") ?: "") == "linear" || kp.selection != SelectionLaw.HARD_THRESHOLD) 1 else 0),
            Float.fromBits(if (kp.iso) 1 else 0),
            // SRP_KMIN_AREA=1: kMin floors the kernel AREA (negative = area mode in kern_cov), keeps Wronski's edge shape
            if (System.getenv("SRP_KMIN_AREA") == "1") -kp.kMin else kp.kMin, kp.weakEdgeNoise, kp.flatSigma))
    }
    private val firRadius = when (config.greyMethod) { "FIR", "FIR7" -> 7; "FIR11" -> 11; else -> 15 }
    private val firTaps = Grey.halfBandTaps(firRadius).let { t ->
        FloatArray((firRadius + 1) / 2 + 1) { i -> if (i == 0) t[0] else t[2 * i - 1] }
    }
    private val greenWeights = LumaFrameWeights.forBurst(frames, config.grainRetention)
    private var evenSumG = 0.0
    private var evenSumG2 = 0.0

    private fun upload(v: FloatArray): Long {
        val r = res(v.size.toLong())
        val b = SrpBridge.directFloats(v.size)
        b.asFloatBuffer().put(v)
        ok("upload", SrpBridge.uploadResident(handle, r, b, v.size.toLong()))
        return r
    }

    /** One push word per (index, value); indices >= 11 are the shaders' pad words. */
    private fun push(vararg kv: Pair<Int, Any>) = IntArray(32).also { p ->
        for ((i, v) in kv) p[i] = if (v is Float) v.toRawBits() else v as Int
    }
    private fun run(what: String, spirv: ByteArray, b: LongArray, sizes: LongArray, push: IntArray, items: Long) {
        timed("gpu.$what") { ok(what, SrpBridge.dispatchRes(handle, spirv, b, sizes, push, items)) }
    }
    /**
     * [run] for the output-sized passes (mfsr_divide, noise_even, ca_warp, mfsr_finish): a 2D grid of
     * 256-wide groups that holds every item once, rows of `gx * 256` items in push word 31 and the grid
     * size in word 30 (the shaders' SRP_FIRST / SRP_STRIDE). The 1D grid caps at 65535 groups and needs
     * a second grid-stride pass past 16.7 M items (2x output); on the S26 Ultra (Adreno 840) only the
     * first pass landed, so everything below it read back black.
     */
    private fun runGrid(what: String, spirv: ByteArray, b: LongArray, sizes: LongArray, push: IntArray, items: Long) {
        // OnePlus 13 (Adreno 830) 2x 50 MP 2026-12-09: with one 65535 x 4 grid only the y == 1 slice landed
        // (output black except sensor rows 2048..4096). Now several plain 1D dispatches of <= 32768 groups,
        // gy == 1, each told its first item in word 23 (pad[12]); stride word 30 ends the loop after one item.
        require(items <= Int.MAX_VALUE) { "MobileMerge: $what too large ($items items)" }
        val chunk = CHUNK_GROUPS * 256L
        push[31] = (CHUNK_GROUPS * 256L).toInt()
        push[30] = Int.MAX_VALUE
        timed("gpu.$what") {
            var base = 0L
            while (base < items) {
                val groups = ((minOf(chunk, items - base) + 255) / 256).toInt()
                push[23] = base.toInt()
                ok(what, SrpBridge.nativeDispatchRes(handle, spirv, b, sizes, push, 256, groups or (1 shl 16)))
                base += chunk
            }
        }
    }
    private fun begin(slot: Int) { if (!sync) ok("batch begin", SrpBridge.nativeBatchBegin(handle, slot)) }
    private fun submit() { if (!sync) ok("batch submit", SrpBridge.nativeBatchSubmit(handle)) }
    private fun waitFor(slot: Int) { if (!sync) ok("batch wait", SrpBridge.nativeBatchWait(handle, slot)) }

    private fun run2d(what: String, b: LongArray, sizes: LongArray, push: IntArray, gridW: Int, gridH: Int, outTwin: Boolean = true) {
        val spirv = (if (bda) mobile.bda(what, packedAcc) else null)
            ?: (if (imgOut && outTwin) mobile.img(what, packedAcc) else null) ?: (if (packedAcc) mobile.acc(what) else null)
            ?: (if (half && (what != "raw_image" || rawHalf) && (what !in VulkanPipeline.MobileSpirvs.PYR_HALF_NAMES || pyrHalf))
                mobile.half(what) else null) ?: mobile[what]
        timed("gpu.$what") { ok(what, SrpBridge.dispatch2d(handle, spirv, b, sizes, push, gridW, gridH)) }
    }

    /** Raw image and finest grey level (with the aligner's circular padding) of frame [slot]. */
    private fun rawAndGrey(slot: Int, level0: Long) {
        run2d("raw_image", longArrayOf(frameRes[slot], rawImg[slot]), longArrayOf(stageFloats, STORAGE), push(0 to w, 1 to h), w, h)
        if (halfAlign) {
            val (lh, lw) = shapes.last()
            run2d("grey_half_img", longArrayOf(rawImg[slot], level0), longArrayOf(SAMPLED, STORAGE),
                push(0 to w, 1 to h, 3 to lw, 4 to lh), lw, lh)
            return
        }
        for (mode in 0..1) {
            val p = push(0 to w, 1 to h, 3 to padded(w), 4 to padded(h), 10 to mode, 11 to firRadius)
            for ((j, t) in firTaps.withIndex()) p[12 + j] = t.toRawBits()
            run2d("grey_fir_img", if (mode == 0) longArrayOf(rawImg[slot], cdImg) else longArrayOf(cdImg, level0),
                longArrayOf(SAMPLED, STORAGE), p, padded(w), padded(h))
        }
    }

    /** Grey and all pyramid levels of frame [slot] into [into] (coarse first). */
    private fun pyramid(slot: Int, into: List<Long>) {
        rawAndGrey(slot, into.last())
        for (p in levels - 2 downTo 0) {
            val f = loop.factors[levels - 1 - p]
            val (oh, ow) = shapes[p]
            if (f == 1) { run2d("pyr_img", longArrayOf(into[p + 1], into[p]), longArrayOf(SAMPLED, STORAGE),
                push(0 to ow, 1 to oh, 10 to 1, 17 to 1, 18 to 1, 19 to 1f), ow, oh); continue }
            val k = Resample.pyramidKernel(f, loop.binomialPyramid)
            for (mode in 1..2) {
                val width = if (mode == 1) shapes[p + 1].second else ow
                val c = push(0 to width, 1 to oh, 10 to mode, 17 to f, 18 to k.size)
                for (i in 0..k.size / 2) c[19 + i] = k[k.size / 2 + i].toRawBits()
                run2d("pyr_img", if (mode == 1) longArrayOf(into[p + 1], cdImg) else longArrayOf(cdImg, into[p]),
                    longArrayOf(SAMPLED, STORAGE), c, width, oh)
            }
        }
    }

    private fun tiles(what: String, b: LongArray, sizes: LongArray, push: IntArray, count: Int) = timed("gpu.$what") {
        ok(what, SrpBridge.nativeDispatchRes(handle, mobile[what], b, sizes, push, 64, minOf(count, 65535))) }

    /** Coarse-to-fine block matching and ICA (AlignGpu.alignLevelsGpuResident), all on the GPU. */
    /** CPU-seeded refinement experiments: wider finest search (srpipeline.cpuRadius), neighbour candidates (srpipeline.cpuCand). */
    private val cpuRadius = System.getProperty("srpipeline.cpuRadius")?.toIntOrNull()
    private val cpuCand = System.getProperty("srpipeline.cpuCand") == "1"
    private val seedRes = if (config.mobileCpuMatcher != null && cpuCand) res(flowN) else 0L
    private val seedMap = if (seedRes != 0L) mapOf(seedRes, flowN) else null

    private fun align(slot: Int, firstLevel: Int = 0, radiusOverride: Int? = null, seed: Long = 0L) {
        for (p in firstLevel until levels) {
            val c = levels - 1 - p
            val (lh, lw) = shapes[p]
            val nx = tilesX(p); val ny = tilesY(p); val count = nx * ny; val ts = tileOf(p)
            val flow = if (c == 0) flowRes[slot] else coarseFlow[p]
            val flowSize = 2L * count
            if (p == 0) run2d("flow_up", longArrayOf(flow, flow), longArrayOf(flowSize, flowSize), push(0 to nx, 1 to ny, 10 to 1), nx, ny)
            else if (seed != 0L && p == firstLevel && mobile.has("flow_cand")) {
                // CPU seed: each tile starts from the best of its 3x3 neighbours' CPU motions and zero (flow_cand, f = 1).
                tiles("flow_cand", longArrayOf(refLevels[p], movLevels[p], seed, flow),
                    longArrayOf(SAMPLED, SAMPLED, flowSize, flowSize),
                    push(0 to lw, 1 to lh, 3 to count, 5 to ts, 7 to 1f, 11 to nx, 12 to ny,
                        13 to nx, 14 to ny, 15 to 1, 16 to VulkanPipeline.flowCandMargin.coerceAtLeast(0f)), (count + 3) / 4)
            }
            else if (p > firstLevel) {
                val f = loop.factors[c + 1]
                run2d("flow_up", longArrayOf(coarseFlow[p - 1], flow), longArrayOf(2L * tilesX(p - 1) * tilesY(p - 1), flowSize),
                    push(0 to nx, 1 to ny, 7 to f.toFloat(), 11 to tilesX(p - 1), 12 to tilesY(p - 1),
                        13 to f * tileOf(p - 1) / ts), nx, ny)
                // Pick each fine tile's start among the coarse neighbours' motions (flow_cand.comp).
                val margin = VulkanPipeline.flowCandMargin
                if (margin >= 0f && mobile.has("flow_cand")) tiles("flow_cand",
                    longArrayOf(refLevels[p], movLevels[p], coarseFlow[p - 1], flow),
                    longArrayOf(SAMPLED, SAMPLED, 2L * tilesX(p - 1) * tilesY(p - 1), flowSize),
                    push(0 to lw, 1 to lh, 3 to count, 5 to ts, 7 to f.toFloat(), 11 to nx, 12 to ny,
                        13 to tilesX(p - 1), 14 to tilesY(p - 1), 15 to f * tileOf(p - 1) / ts, 16 to margin), (count + 3) / 4)   // 4 tiles per group
            }
            val l1 = loop.metrics[c] == BlockMetric.L1
            val radius = radiusOverride ?: loop.searchRadii[c]
            // Word 21: keep the best shift next to the coarser estimate unless a far minimum costs < ratio x it (repeating
            // texture: plate letters jumped one glyph). Not at the coarsest level, whose prior is zero motion.
            val match = push(0 to lw, 1 to lh, 3 to count, 5 to ts, 12 to (if (l1) radius else nx), 13 to (if (l1) nx else radius),
                21 to (if (p > 0) VulkanPipeline.bmPriorRatio else 0f))
            for (pass in if (l1) listOf("align_l1_img", "align_l1_tie") else listOf("align_l2_img", if (ts <= 32) "align_l2_tie" else "align_l2_tie64"))
                tiles(pass, longArrayOf(refLevels[p], movLevels[p], flow, tieRes),
                    longArrayOf(SAMPLED, SAMPLED, flowSize, count.toLong()), match, count)
            val clip = if (ts == 64 || !loop.icaClip) 32767f else radius.toFloat()
            tiles("ica_img", longArrayOf(refLevels[p], movLevels[p], hessRes[p], flow),
                longArrayOf(SAMPLED, SAMPLED, 4L * count, flowSize),
                push(0 to lw, 1 to lh, 3 to count, 5 to ts, 12 to nx, 13 to clip, 14 to loop.nIter), count)
        }
    }

    private var wronskiDumped = false
    /** The reference's Wronski covariance (xx, xy, yy planes, gw x gh) -> dir/wronski_cov.f32 (self-supervised baseline). */
    private fun dumpCov(dir: String) {
        submit(); begin(0)
        val r = res(3 * gw.toLong() * gh)
        run2d("img_dump", longArrayOf(covImg, r), longArrayOf(SAMPLED, 3L * gw * gh), push(0 to gw, 1 to gh, 7 to 1f, 10 to 3), gw, gh)
        submit(); waitFor(0); begin(0)
        val b = SrpBridge.directFloats(3 * gw * gh)
        ok("cov dump", SrpBridge.downloadResident(handle, r, b, 3L * gw * gh))
        writeFloats(java.io.File(dir, "wronski_cov.f32"), FloatArray(3 * gw * gh).also { b.asFloatBuffer().get(it) })
    }
    /** Self-supervised KernelNet data (SRP_FRAMES_DUMP=dir): frame_NN.f32 = the merge's normalised rows (h x w), NN 00 = reference. */
    private fun dumpFrame(dir: String, f: Int, rows: Array<FloatArray>) {
        java.io.File(dir).mkdirs()
        val out = FloatArray(w * h)
        for (y in 0 until h) System.arraycopy(rows[y], 0, out, y * w, w)
        writeFloats(java.io.File(dir, "frame_%02d.f32".format(f)), out)
    }

    /** KernelNet v1 (resources/kernelnet_v1.bin, research/kernelnet/export.py): one covariance from the reference. */
    /** kernelnet_q.bin = PhotonCamera-v3 layout (first conv stride 2, map on the quarter-res grid, ~4x cheaper); else v1 (half-res). */
    /** 2x KernelNet (kernelnet_2x.bin, research/kernelnet/kn2x_green.py --blend --floor): q layout + blend head, trained for
     *  kernel green at 2x with the coverage floor. With it, kernel green is on by default at 2x (SRP_GREEN_KERNEL=0 = off,
     *  which also falls back to kernelnet_q.bin); 1x keeps kernelnet_q.bin and the tuning's choice. */
    private val kn2x = scale > 1f && VulkanPipeline.kernelNet && MobileMerge::class.java.getResource("/kernelnet_2x.bin") != null
    private val greenKernelOn = VulkanPipeline.greenKernelOverride ?: (config.greenKernel || kn2x)
    private val knRes = when {
        kn2x && greenKernelOn -> "/kernelnet_2x.bin"
        MobileMerge::class.java.getResource("/kernelnet_q.bin") != null -> "/kernelnet_q.bin"
        else -> "/kernelnet_v1.bin"
    }
    private val knS0 = if (knRes != "/kernelnet_v1.bin") 2 else 1
    private val knOn = VulkanPipeline.kernelNet && listOf("kn_in", "kn_conv", "kn_out").all { mobile.has(it) } &&
        MobileMerge::class.java.getResource(knRes) != null
    init { VulkanPipeline.lastKernel = if (knOn) "KernelNet" else "Wronski" }
    private val knWeights: Long = if (!knOn) 0L else {
        val bytes = requireNotNull(MobileMerge::class.java.getResourceAsStream(knRes)).use { it.readBytes() }
        upload(FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) })
    }
    /** Input planes: v1 (round 2) = 3, round 3 adds the output scale = 4; read from the weight count. */
    private val knWeightCount = if (!knOn) 0L else
        (MobileMerge::class.java.getResource(knRes)!!.openConnection().contentLengthLong / 4)
    private val knCin = if (knWeightCount > 28731L) 4 else 3
    /** Blend head (kn2x_green --blend, 17 extra floats after head): per-pixel weight kernel green -> interpolated green in cov.w,
     *  merge_app mixes by it (pad[7]); replaces the period guard. */
    private val knBlend = knWeightCount == 28731L + (knCin - 3) * 16 * 9 + 17
    /** Conv layers (in, out, flat weight offset) of the 6 kn_conv passes, for [knPack]. */
    private val knLayers by lazy { val o = (knCin - 3) * 16 * 9
        listOf(Triple(knCin, 16, 0), Triple(16, 24, 448 + o), Triple(24, 24, 3928 + o), Triple(24, 24, 9136 + o),
            Triple(24, 24, 14344 + o), Triple(24, 24, 19552 + o)) }
    /** kn_conv4 layout: per layer bias [out], then per 8-output group, input channel, tap: the 8 weights (2 vec4). */
    private var knPackedFloats = 0L
    private val knPacked: Pair<Long, IntArray> by lazy {
        val bytes = requireNotNull(MobileMerge::class.java.getResourceAsStream(knRes)).use { it.readBytes() }
        val f = FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
        val out = ArrayList<Float>(); val offs = IntArray(knLayers.size)
        for ((l, t) in knLayers.withIndex()) {
            val (ci, co, off) = t
            offs[l] = out.size / 4
            for (c in 0 until co) out.add(f[off + co * ci * 9 + c])
            for (g in 0 until co / 8) for (ic in 0 until ci) for (tap in 0 until 9) for (j in 0 until 8)
                out.add(f[off + ((g * 8 + j) * ci + ic) * 9 + tap])
            while (out.size % 4 != 0) out.add(0f)
        }
        // kn_out4 block (vec4 units at knOutOffset): fine bias | fine [ic][tap] x 16 | up bias [sub] x 16 | up [sub][k] x 16 |
        // head [j] x 16 | head bias (3 + pad). Flat indices as kn_out.comp: fine fo + (c * 16 + ic) * 9 + tap, bias fo + 2304 + c;
        // up uo + (c * 4 + sub) * 24 + k, bias uo + 1536 + c * 4 + sub; head ho + j * 16 + c, bias ho + 48 + j.
        val fo = 26360 + knShift; val uo = 24760 + knShift; val ho = 28680 + knShift
        knOutOffset = out.size / 4
        for (c in 0 until 16) out.add(f[fo + 2304 + c])
        for (ic in 0 until 16) for (tap in 0 until 9) for (c in 0 until 16) out.add(f[fo + (c * 16 + ic) * 9 + tap])
        for (sub in 0 until 4) for (c in 0 until 16) out.add(f[uo + 1536 + c * 4 + sub])
        for (sub in 0 until 4) for (k in 0 until 24) for (c in 0 until 16) out.add(f[uo + (c * 4 + sub) * 24 + k])
        for (j in 0 until 3) for (c in 0 until 16) out.add(f[ho + j * 16 + c])
        for (j in 0 until 4) out.add(if (j < 3) f[ho + 48 + j] else 0f)
        if (knBlend) { for (c in 0 until 16) out.add(f[ho + 51 + c]); out.add(f[ho + 67]); repeat(3) { out.add(0f) } }
        knPackedFloats = out.size.toLong()
        upload(out.toFloatArray()) to offs
    }
    private var knOutOffset = 0
    private val knConv4 = VulkanPipeline.kernelNetConv4 && mobile.has("kn_conv4")
    /** kn_out4.comp (vec4 weights, 2 px per item); SRP_KN_OUT4=0 = scalar kn_out. */
    private val knOut4 = knConv4 && mobile.has("kn_out4") && (System.getenv("SRP_KN_OUT4") ?: System.getProperty("srpipeline.knOut4")) != "0"
    private val knShift = (knCin - 3) * 16 * 9   // every offset after c0 moves by the extra c0 weights
    private val knBlendOn get() = knOn && knBlend
    /** Sub-pixel coverage floor (blend_floor.comp, research/kernelnet/hole.py): kernel green beads where the frames sample the
     *  same green sites (still / OIS parts of a burst, night 194618). Per alignment tile the largest hole in the green cell left by
     *  the reference + the frames merged so far -> floor on cov.w, so the merge mixes to the interpolated green there. */
    private val blendFloor = knOn && VulkanPipeline.blendFloor && mobile.has("blend_floor") &&
        greenKernelOn
    private val floorTh = VulkanPipeline.blendFloorTh
    private val blendCopy by lazy { image(knXw, knXh, 1) }
    private val floorRes by lazy { LongArray(2) { res(ftx.toLong() * fty) } }
    private val floorMap by lazy { Array(2) { mapOf(floorRes[it], ftx.toLong() * fty) } }
    /** Per tile x probe: distance to the nearest green sample so far (probes: 16 x 8 grid over one quincunx cell [0,2) x [0,1)). */
    private val holeMin by lazy { FloatArray(ftx * fty * HOLE_PROBES) }
    private fun holeAdd(flow: FloatArray?) {
        val t = ftx * fty
        for (i in 0 until t) {
            var fx = 0f; var fy = 0f
            // The motion the merge samples with at the tile centre (its cubic B-spline over the tiles), not the tile's own.
            if (flow != null) {
                if (VulkanPipeline.blendFloorSmooth) {
                    val tx = i % ftx; val ty = i / ftx
                    for (dy in -1..1) for (dx in -1..1) {
                        val k = 2 * ((ty + dy).coerceIn(0, fty - 1) * ftx + (tx + dx).coerceIn(0, ftx - 1))
                        val g = (if (dx == 0) 4f else 1f) * (if (dy == 0) 4f else 1f) / 36f
                        fx += g * flow[k]; fy += g * flow[k + 1]
                    }
                } else { fx = flow[2 * i]; fy = flow[2 * i + 1] }
            }
            for (q in 0 until HOLE_PROBES) {
                val dx = ((q % 16) + 0.5f) / 8f - fx; val dy = ((q / 16) + 0.5f) / 8f - fy
                val u = (dx + dy) / 2f; val v = (dx - dy) / 2f
                val du = u - kotlin.math.round(u); val dv = v - kotlin.math.round(v)
                val d = 1.4142135f * kotlin.math.sqrt(du * du + dv * dv)
                val k = i * HOLE_PROBES + q
                if (flow == null || d < holeMin[k]) holeMin[k] = d
            }
        }
    }
    /** Writes the current floor (smoothstep(h0, h1, largest hole)) of every tile into [floorMap] of [slot] (batch open: the slot's
     *  previous reader is done) and runs blend_floor ([mode] 1, or 2 for the reference). */
    private fun floorPass(slot: Int, mode: Int) {
        val out = FloatArray(ftx * fty)
        for (i in out.indices) {
            var h = 0f
            for (q in 0 until HOLE_PROBES) h = maxOf(h, holeMin[i * HOLE_PROBES + q])
            val x = ((h - floorTh[0]) / (floorTh[1] - floorTh[0])).coerceIn(0f, 1f)
            out[i] = x * x * (3f - 2f * x)
        }
        floorMap[slot].duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer().put(out)
        blendFloorPass(slot, mode)
    }
    /** blend_floor.comp: [mode] 0 saves the learned blend + structure gate, 1 / 2 apply the floor. */
    private fun blendFloorPass(slot: Int, mode: Int) {
        val gate = VulkanPipeline.blendFloorGate
        run2d("blend_floor", longArrayOf(knCov, blendCopy, floorRes[slot], coverage, refImg, lutRes),
            longArrayOf(STORAGE, STORAGE, ftx.toLong() * fty, n, SAMPLED, 2L * lutN),
            push(0 to knXw, 1 to knXh, 2 to ftx, 3 to fty, 4 to tile, 5 to 2 * knS0, 6 to mode, 7 to gw, 8 to gh,
                9 to (if (gate != null && rp.noiseCorrection) lutN else 0), 10 to (gate?.get(0) ?: 0f), 11 to (gate?.get(1) ?: 0f),
                12 to (if (VulkanPipeline.blendFloorSmooth) 1 else 0)), knXw, knXh)
    }
    private val knN = gw.toLong() * gh
    /** Banded run: 384 written rows + 32-row halo each side (receptive field ~22 half-res rows); scratch ~12.5 floats x gw x
     *  448 (~46 MB at 12 MP) instead of x gh. Band starts are even so the stride-2 grid matches the whole-image net.
     *  64-row bands computed 2x the rows (halo) in 24 submits: G615 net 1.6 s -> 0.8 s with kn_out4. SRP_KN_BAND overrides. */
    private val knBand = (System.getenv("SRP_KN_BAND") ?: System.getProperty("srpipeline.knBand"))?.toIntOrNull() ?: if (lowMem) 128 else 384
    private val knHalo = 32
    private val knBh = minOf(gh, knBand + 2 * knHalo)
    private val knBn = gw.toLong() * knBh
    /** x0 grid (half-res, or quarter-res with knS0 = 2) and the context grid (half of x0). */
    private val knXw = (gw + knS0 - 1) / knS0
    private val knXh = (gh + knS0 - 1) / knS0
    private val knXbn = knXw.toLong() * ((knBh + knS0 - 1) / knS0)
    private val knQw = (knXw + 1) / 2
    private val knQn = knQw.toLong() * (((knBh + knS0 - 1) / knS0 + 1) / 2)
    private val knIn = if (knOn) res(4 * knBn) else 0L
    private val knX0 = if (knOn) res(16 * knXbn) else 0L
    private val knY = if (knOn) LongArray(3) { res(24 * knQn) } else LongArray(0)
    private val knCov = if (knOn) image(knXw, knXh, 4) else 0L
    private val knDbg = if (knOn && VulkanPipeline.dumpDir != null) res(3L * knXw * knXh) else 0L
    /** Reference covariance from KernelNet into [knCov], band by band; rawImg[0] holds the reference. [sc] = its mean. */
    private fun kernelNet(sc: Float) {
        val a = config.kernelAlpha[1]; val b = config.kernelBeta[1]
        val q24 = 24 * knQn
        val o = knShift
        var start = 0
        val m = 2 * knS0   // band starts on the context grid
        while (start < gh) {
            val y0 = maxOf(0, start - knHalo) / m * m
            val y1 = minOf(gh, start + knBand + knHalo)
            val bh = y1 - y0
            val bn = gw.toLong() * bh
            val xh = (bh + knS0 - 1) / knS0
            val xbn = knXw.toLong() * xh
            val qh = (xh + 1) / 2
            submit(); begin(0)   // a batch holds 64 descriptor sets; one band is 8 dispatches
            runGrid("kn_in", mobile["kn_in"], longArrayOf(rawImg[0], knIn), longArrayOf(SAMPLED, 4 * knBn),
                push(0 to gw, 1 to bh, 2 to maxOf(sc, 1e-3f), 3 to a, 4 to b, 5 to frames / 8f, 6 to knCin, 7 to (scale - 1f), 8 to y0), bn)
            var layer = 0
            fun conv(src: Long, srcN: Long, dst: Long, dstN: Long, ci: Int, co: Int, iw: Int, ih: Int, ow: Int, oh: Int, st: Int,
                     off: Int, res: Long = 0L) {
                val packed = if (knConv4) knPacked else null
                runGrid(if (packed != null) "kn_conv4" else "kn_conv", mobile[if (packed != null) "kn_conv4" else "kn_conv"],
                    longArrayOf(src, dst, packed?.first ?: knWeights, if (res != 0L) res else src),
                    longArrayOf(srcN, dstN, if (packed != null) knPackedFloats else knWeightCount, if (res != 0L) dstN else srcN),
                    push(0 to ci, 1 to co, 2 to iw, 3 to ih, 4 to ow, 5 to oh, 6 to st, 7 to 3, 8 to (packed?.second?.get(layer) ?: off), 9 to 1,
                        10 to (if (res != 0L) 1 else 0)), (co / 8).toLong() * ow * oh)
                layer++
            }
            conv(knIn, 4 * knBn, knX0, 16 * knXbn, knCin, 16, gw, bh, knXw, xh, knS0, 0)
            conv(knX0, 16 * knXbn, knY[0], q24, 16, 24, knXw, xh, knQw, qh, 2, 448 + o)
            conv(knY[0], q24, knY[1], q24, 24, 24, knQw, qh, knQw, qh, 1, 3928 + o)
            conv(knY[1], q24, knY[2], q24, 24, 24, knQw, qh, knQw, qh, 1, 9136 + o, res = knY[0])
            conv(knY[2], q24, knY[1], q24, 24, 24, knQw, qh, knQw, qh, 1, 14344 + o)
            conv(knY[1], q24, knY[0], q24, 24, 24, knQw, qh, knQw, qh, 1, 19552 + o, res = knY[2])
            val dbg = knDbg != 0L
            val out4 = knOut4 && knPacked.first != 0L
            runGrid(if (out4) "kn_out4" else "kn_out", mobile[if (out4) "kn_out4" else "kn_out"],
                longArrayOf(knX0, knY[0], if (out4) knPacked.first else knWeights, knCov, if (dbg) knDbg else knX0, guardImg),
                longArrayOf(16 * knXbn, q24, if (out4) knPackedFloats else knWeightCount, STORAGE, if (dbg) 3L * knXw * knXh else 16 * knXbn, SAMPLED),
                push(0 to knXw, 1 to xh, 2 to knQw, 3 to qh, 8 to (if (out4) knOutOffset else 26360 + o), 9 to 24760 + o, 10 to 28680 + o,
                    11 to (if (dbg) 1 else 0), 12 to y0 / knS0, 13 to (start - y0) / knS0,
                    14 to (minOf(gh, start + knBand) - y0 + knS0 - 1) / knS0, 15 to knXh, 20 to (if (periodGuard) 1 else 0), 21 to (if (knBlend) 1 else 0)),
                if (out4) knXw.toLong().plus(1) / 2 * xh else xbn)
            start += knBand
        }
    }
    /** Parity (SRP_R_DUMP + srpipeline.sync): kn_cov.f32 = (xx, xy, yy) planes, gw x gh, after the banded net. */
    private fun knDump(name: String) {
        if (knDbg == 0L || !sync) return
        val n3 = 3L * knXw * knXh
        val b = SrpBridge.directFloats(n3.toInt())
        ok("kn dump", SrpBridge.downloadResident(handle, knDbg, b, n3))
        writeFloats(java.io.File(VulkanPipeline.dumpDir!!, "${name}_${knXw}x${knXh}.f32"), FloatArray(n3.toInt()).also { b.asFloatBuffer().get(it) })
    }

    /** AlignNet weights (research/alignnet/export.py) and layer table: the student s1 (resources/alignnet_s1.bin,
     *  1.2 M MAC per tile, 2026-12-05) when present, else v2 (19.6 M). Rows: in, out, input size, stride. */
    private val anRes = if (MobileMerge::class.java.getResource("/alignnet_s1.bin") != null) "/alignnet_s1.bin" else "/alignnet_v2.bin"
    private val anLayers = if (anRes == "/alignnet_s1.bin")
        listOf(intArrayOf(2, 8, 40, 2), intArrayOf(8, 16, 20, 1), intArrayOf(16, 16, 20, 2), intArrayOf(16, 16, 10, 1),
            intArrayOf(16, 24, 10, 2), intArrayOf(24, 24, 5, 1))
    else listOf(intArrayOf(2, 24, 40, 1), intArrayOf(24, 24, 40, 1), intArrayOf(24, 32, 40, 2), intArrayOf(32, 32, 20, 1),
        intArrayOf(32, 48, 20, 2), intArrayOf(48, 48, 10, 1), intArrayOf(48, 64, 10, 2))
    private val anHeadN = anLayers.last()[1] * 25
    private val anOn = VulkanPipeline.alignNetPasses > 0 && !halfAlign && tileOf(levels - 1) == 16 &&
        listOf("alignnet_in", "alignnet_conv", "alignnet_head").all { mobile.has(it) } &&
        MobileMerge::class.java.getResource(anRes) != null
    private val anChunk = VulkanPipeline.alignNetChunk.coerceIn(16, 4096)
    private val anWeights: Long = if (!anOn) 0L else {
        val bytes = requireNotNull(MobileMerge::class.java.getResourceAsStream(anRes)).use { it.readBytes() }
        upload(FloatArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) })
    }
    private val anWeightCount = anLayers.sumOf { (ci, co) -> co * ci * 9L + co } + 3L * anHeadN + 3
    private val anAct = if (anOn) LongArray(2) { res(anChunk * 38400L) } else LongArray(0)
    private val anDbg = if (anOn && VulkanPipeline.dumpDir != null) res(3L * ftx * fty) else 0L

    /**
     * AlignNet refinement of frame [slot]'s finest flow (after [align]) in batch [batch], which is open on entry and
     * on return. Each chunk gets its own submission: a batch holds 64 descriptor sets, a frame needs thousands.
     */
    private fun alignNet(slot: Int, batch: Int) {
        if (!anOn) return
        val (lh, lw) = shapes.last()
        val count = ftx * fty
        val flow = flowRes[slot]
        val act = anAct; val chunkF = anChunk * 38400L
        repeat(VulkanPipeline.alignNetPasses) {
            var start = 0
            while (start < count) {
                val n = minOf(anChunk, count - start)
                submit(); begin(batch)
                tiles("alignnet_in", longArrayOf(refLevels.last(), movLevels.last(), flow, act[0]),
                    longArrayOf(SAMPLED, SAMPLED, flowN, chunkF), push(0 to lw, 1 to lh, 2 to ftx, 3 to start, 4 to n, 5 to count), n)
                val parity = sync && anDbg != 0L && !anParityDone && start == 0
                if (parity) anParity("an_in.f32", act[0], 64L * 38400)
                var off = 0; var cur = 0
                for (l in anLayers) {
                    val (ci, co, si, st) = l.toList()
                    val so = (si + 2 - 3) / st + 1
                    run("alignnet_conv", mobile["alignnet_conv"], longArrayOf(act[cur], act[1 - cur], anWeights),
                        longArrayOf(chunkF, chunkF, anWeightCount), push(0 to ci, 1 to co, 2 to si, 3 to so, 4 to st, 5 to off, 6 to n),
                        n.toLong() * (co / 8) * so * so)
                    off += co * ci * 9 + co; cur = 1 - cur
                }
                tiles("alignnet_head", longArrayOf(act[cur], flow, anWeights, if (anDbg != 0L) anDbg else act[1 - cur]),
                    longArrayOf(chunkF, flowN, anWeightCount, if (anDbg != 0L) 3L * count else chunkF),
                    push(3 to start, 4 to n, 5 to count, 6 to off, 7 to (if (anDbg != 0L) 1 else 0), 8 to 3f, 9 to anHeadN), n)
                if (parity) { anParity("an_out.f32", anDbg, 3L * 64); anParityDone = true }
                start += n
            }
        }
    }
    private var anParityDone = false
    /** Parity dump (srpipeline.sync + SRP_R_DUMP): the first 64 tiles' network input / raw output, frame 1 pass 1. */
    private fun anParity(name: String, r: Long, count: Long) {
        val b = SrpBridge.directFloats(count.toInt())
        ok("alignnet dump", SrpBridge.downloadResident(handle, r, b, count))
        writeFloats(java.io.File(VulkanPipeline.dumpDir!!, name), FloatArray(count.toInt()).also { b.asFloatBuffer().get(it) })
    }

    private fun window(src: Long, dst: Long, axis: Int, kind: Int, taps: Int, span: Int, ramp: Boolean = false, cap: Long = 0L, gain: Float = 1f, coverageMode: Int = 0) =
        run2d("rob_window", longArrayOf(src, dst, if (cap != 0L) cap else src, coverage),
            longArrayOf(SAMPLED, STORAGE, SAMPLED, n),
            push(0 to gw, 1 to gh, 7 to gain, 10 to coverageMode, 11 to axis, 12 to kind, 13 to taps, 14 to span,
                15 to (if (ramp) 1 else 0), 16 to (if (cap != 0L) 1 else 0)), gw, gh)

    private fun motionField(slot: Int) = run2d("motion_field", longArrayOf(flowRes[slot], fieldImg),
        longArrayOf(2L * ftx * fty, STORAGE), push(0 to ftx, 1 to fty, 11 to rp.mt, 12 to rp.s1, 13 to rp.s2, 14 to w.toFloat(), 15 to h.toFloat()), ftx, fty)

    /** rob_window2d.comp: a dense x + y window pair (mean / min, half span <= 3) in one shared-memory dispatch.
     *  SRP_ROB2D=0 / srpipeline.rob2d=0 = two rob_window passes. Needs its fp16 twin when the maps are fp16. */
    private val rob2d = mobile.has("rob_window2d") && (!half || mobile.half("rob_window2d") != null) &&
        (System.getenv("SRP_ROB2D") ?: System.getProperty("srpipeline.rob2d")) != "0"
    private fun window2(src: Long, dst: Long, kind: Int, span: Int, cap: Long = 0L, gain: Float = 1f, coverageMode: Int = 0) {
        if (!rob2d) {
            window(src, work, 0, kind, 2 * span + 1, span)
            window(work, dst, 1, kind, 2 * span + 1, span, cap = cap, gain = gain, coverageMode = coverageMode)
            return
        }
        run2d("rob_window2d", longArrayOf(src, dst, if (cap != 0L) cap else src, coverage),
            longArrayOf(SAMPLED, STORAGE, SAMPLED, n),
            push(0 to gw, 1 to gh, 7 to gain, 10 to coverageMode, 12 to kind, 14 to span, 16 to (if (cap != 0L) 1 else 0)),
            gw, gh)
    }

    private fun robustness(slot: Int, blur: Float, first: Boolean) {
        run2d("rob_means", longArrayOf(rawImg[slot], covImg), longArrayOf(SAMPLED, STORAGE), push(0 to gw, 1 to gh), gw, gh)
        val noiseA = VulkanPipeline.GHOST_VISIBILITY * (config.kernelAlpha[1] + config.kernelAlpha[3]) / 2f / frames
        val noiseB = VulkanPipeline.GHOST_VISIBILITY * (config.kernelBeta[1] + config.kernelBeta[3]) / 2f / frames
        run2d("rob_test", longArrayOf(covImg, refImg, fieldImg, lutRes, hfImg, rTmp, ghost, scores),
            longArrayOf(SAMPLED, SAMPLED, SAMPLED, 2L * lutN, SAMPLED, STORAGE, STORAGE, scoreW.toLong() * scoreH),
            push(0 to gw, 1 to gh, 5 to tile / 2, 11 to lutN, 12 to rp.t, 13 to (if (rp.s3) 1 else 0), 14 to rp.s1,
                15 to (if (rp.noiseCorrection) 1 else 0), 16 to ftx, 17 to fty,
                18 to (if (config.ghostGrow) 1 else 0), 19 to noiseA, 20 to noiseB,
                21 to VulkanPipeline.robMinVarK, 22 to VulkanPipeline.robTexStrict), gw, gh)
        if (config.ghostGrow) {
            val meanGhost = if (rob2d) ghost2 else ghost
            window2(ghost, meanGhost, 0, 3)
            // Max over +-dilate as a 7-tap pass plus taps at most 7 apart.
            val dilate = 3 + maxOf(1, tile / 2)
            val taps = maxOf(2, (2 * dilate + 1 + 6) / 7)
            for (axis in 0..1) {
                window(if (axis == 0) meanGhost else ghost, work, axis, 1, 7, 3, ramp = axis == 0)
                window(work, ghost, axis, 1, taps, dilate - 3)
            }
        }
        // 1x keeps rawr's plain 5x5 min: the opening's 3x3 max erases thin rejected shapes (walking legs -> see-through
        // ghosts, 33TJ crowd ghost 1.91 vs 2.22 with it). 2x keeps the opening (noise-trip squares). SRP_ROB_OPEN=1/0 forces.
        val open = when (System.getenv("SRP_ROB_OPEN")) { "1" -> true; "0" -> false; else -> VulkanPipeline.robOpen && scale > 1f }
        if (open) {
            // Opening of the rejection: a 3 x 3 maximum of R first drops rejections smaller than 3 x 3 guide px (noise
            // trips of the test, dense in dark areas), which the minimum below grew into 5 x 5 squares of single-frame
            // grain inside clean merge (speckle, enlarged at 2x). The minimum is 7 x 7 instead of 5 x 5 so a real
            // rejected area keeps the same +2 px margin.
            window(rTmp, work, 0, 1, 3, 1)
            window(work, rTmp, 1, 1, 3, 1)
            window2(rTmp, rImg, 2, 3, cap = if (config.ghostGrow) ghost else 0L, gain = blur, coverageMode = if (first) 1 else 2)
        } else {
            window2(rTmp, rImg, 2, 2, cap = if (config.ghostGrow) ghost else 0L, gain = blur, coverageMode = if (first) 1 else 2)
        }
    }

    /** rexture_fit.comp op [mode]; [tex] is the mode's sampled input, [rgb] the merged image (modes 1, 2). */
    private fun fit(mode: Int, tex: Long, gridW: Int, gridH: Int, rgb: Long = fitBg, rgbSize: Long = fitPlaneSize) =
        run2d("rexture_fit", longArrayOf(tex, fieldImg, fitBg, fitW, fitCenter, rgb, fitAxial, fitDiagonal),
            longArrayOf(SAMPLED, SAMPLED, fitPlaneSize, fitWeightSize, fitPlaneSize, rgbSize, fitPlaneSize, fitPlaneSize),
            push(0 to w, 1 to h, 5 to tile, 7 to config.kernelAlpha[1], 8 to config.kernelBeta[1],
                10 to mode, 12 to ftx, 13 to fty, 14 to (if (VulkanPipeline.rextureTexGate) 1 else 0), 15 to VulkanPipeline.rextureFloor).addr(0, rgb), gridW, gridH,
            outTwin = rgb != fitBg)

    private fun merge(index: Int, auxiliaryOnly: Boolean = false) {
        val raw = rawImg[index and 1]
        run2d("colour_diff", longArrayOf(raw, cdImg, greenImg), longArrayOf(SAMPLED, STORAGE, STORAGE),
            push(0 to w, 1 to h, 7 to wb[0], 8 to wb[1]), w, h)
        val isReference = index == 0
        val greenW = greenWeights[index]
        if (auxiliaryOnly || !isReference) {
            greenFit?.let { timed("gpu.greenFit") { it.recordImages(mobile[if (it.scale == 2) "green_gather2x" else "green_gather"], cdImg, fieldImg, rImg) } }
            if (rexture) {
                if (isReference) fit(0, greenImg, w, h)
                else fit(3, cdImg, gw, gh)
            }
            if (evening) {
                run2d("noise_acc_img", longArrayOf(rImg, evenAcc), longArrayOf(SAMPLED, evenAccWords),
                    push(0 to gw, 1 to gh, 8 to greenW, 10 to (if (isReference) 1 else 0)), gw, gh)
                evenSumG += greenW
                evenSumG2 += greenW.toDouble() * greenW
            }
        }
        if (auxiliaryOnly) return

        if (!knOn) {
            run2d("kern_pre", longArrayOf(raw, kernGrey, abRes), longArrayOf(SAMPLED, STORAGE, 8), push(0 to w, 1 to h), gw, gh)
            run2d("kern_cov", longArrayOf(kernGrey, covImg, kpRes, guardImg), longArrayOf(SAMPLED, STORAGE, 11, SAMPLED),
                push(0 to gw, 1 to gh, 11 to (if (periodGuard) 1 else 0)), gw, gh)
            if (isReference && VulkanPipeline.framesDump != null && !wronskiDumped) { wronskiDumped = true; dumpCov(VulkanPipeline.framesDump!!) }
        }
        val narrow = isReference && greenW == 1f
        val num = if (packedAcc) accRes else numRes
        val den = if (packedAcc) accRes else denRes
        val bindings = longArrayOf(cdImg, if (narrow) cdImg else fieldImg, if (knOn) knCov else covImg,
            if (narrow) cdImg else rImg, num, den, greenImg)
        val sizes = longArrayOf(SAMPLED, SAMPLED, SAMPLED, SAMPLED, outSize, outSize, SAMPLED)
        // The reference never uses the rexturation weights. Reuse that binding for coverage.
        val mode = when {
            isReference -> if (frames == 1) 2 else 3
            index == 1 -> 1
            else -> 0
        }
        run2d(if (narrow) "merge_app_ref" else "merge_app",
            bindings + if (narrow) longArrayOf(coverage) else
                longArrayOf(fitCenter, if (isReference) coverage else fitW, fitBg, fitAxial, fitDiagonal),
            sizes + if (narrow) longArrayOf(n) else
                longArrayOf(fitPlaneSize, if (isReference) n else fitWeightSize, fitPlaneSize, fitPlaneSize, fitPlaneSize),
            push(0 to w, 1 to h, 5 to tile, 6 to scale, 7 to config.chromaScale, 8 to greenW, 10 to mode,
                12 to ftx, 13 to outW, 14 to outH, 15 to (if (greenKernelOn) 1 else 0),
                16 to (if (rexture && !isReference) 1 else 0), 17 to (if (knOn) knS0 else 0), 18 to (if (periodGuard || knBlendOn || blendFloor) 1 else 0)).addr(0, num).addr(1, den), outW, outH)
    }

    private fun pack(rows: Array<FloatArray>, buf: ByteBuffer) {
        java.util.stream.IntStream.range(0, 4).parallel().forEach { part ->
            if (rawHalf) {
                // w is even (Bayer), so every row starts a whole fp16 pair: pixel i -> short i.
                val sb = buf.duplicate().order(ByteOrder.nativeOrder()).asShortBuffer()
                val line = ShortArray(w)
                for (y in h * part / 4 until h * (part + 1) / 4) {
                    val r = rows[y]
                    for (x in 0 until w) line[x] = Fp16.fromFloat(r[x])
                    sb.position(y * w); sb.put(line)
                }
            } else {
                val fb = buf.duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer()
                for (y in h * part / 4 until h * (part + 1) / 4) { fb.position(y * w); fb.put(rows[y]) }
            }
        }
    }

    private fun writeFloats(file: java.io.File, v: FloatArray) =
        file.writeBytes(ByteBuffer.allocate(v.size * 4).order(ByteOrder.LITTLE_ENDIAN).also { b -> v.forEach { b.putFloat(it) } }.array())

    private fun setFlow(slot: Int, flat: FloatArray) {
        flowMap[slot].duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer().put(flat)
    }

    private class Ready(val blur: Float, val motion: java.util.concurrent.Future<FloatArray?>?)

    fun run(reference: Array<FloatArray>, comparisons: List<(ByteBuffer) -> Array<FloatArray>>,
            staging: ByteBuffer, output: () -> ByteBuffer): ByteBuffer {
        val start = System.nanoTime()
        val sharpA = (config.kernelAlpha[1] + config.kernelAlpha[3]) / 2f
        val sharpB = (config.kernelBeta[1] + config.kernelBeta[3]) / 2f
        val pool = Executors.newFixedThreadPool(3)
        var result: ByteBuffer? = null
        var matcher: MobileCpuMatcher? = null
        try {
            VulkanPipeline.framesDump?.let { dir ->
                dumpFrame(dir, 0, reference)
                java.io.File(dir, "meta.txt").writeText("w $w\nh $h\ntile $tile\nftx $ftx\nfty $fty\nframes $frames\n" +
                    "alpha ${config.kernelAlpha.joinToString(" ")}\nbeta ${config.kernelBeta.joinToString(" ")}\n")
            }
            val refFuture = reference.let { r ->
                val ped = pool.submit(Callable { if (config.blackPedestal) timed("cpu.pedestal") { BlackPedestal.estimate(r, config.kernelAlpha, config.kernelBeta) } else null })
                val energy = pool.submit(Callable { if (config.blurGamma > 0f) timed("cpu.sharpness") { FrameSharpness.energy(r, sharpA, sharpB) } else 0.0 })
                ped to energy
            }
            config.mobileCpuMatcher?.let { create ->
                timed("cpu.pack") { pack(reference, frameMap[0]) }
                matcher = timed("cpu.matcherReference") { create(frameMap[0], w, h) }
            }
            // Frame f (1-based) owns upload buffer, raw image and batches f & 1; its upload buffer is
            // free again once the alignment of frame f - 2 is done.
            fun prepare(f: Int) = pool.submit(Callable {
                val rows = timed("cpu.decode") { comparisons[f - 1](staging) }
                VulkanPipeline.framesDump?.let { dir -> dumpFrame(dir, f, rows) }
                // An exposure-scaled frame (gain g) has noise variance g a v + g^2 b: correct with its own model, not the reference's.
                val g = config.exposureGains?.getOrNull(f - 1) ?: 1f
                val energy = if (config.blurGamma > 0f) timed("cpu.sharpness") { FrameSharpness.energy(rows, sharpA * g, sharpB * g * g) } else 0.0
                timed("cpu.pack") { pack(rows, frameMap[f and 1]) }
                val ref = refFuture.second.get()
                val blur = if (ref > 0.0) FrameSharpness.weight(energy, ref, config.blurGamma).also {
                    println("sr-pipeline frame sharpness %.3f of reference -> weight %.3f".format(energy / ref, it)) } else 1f
                val motion = matcher?.let { cpu -> pool.submit(Callable {
                    timed("cpu.matcher") { cpu.estimate(frameMap[f and 1], ftx, fty, tile) }
                }) }
                Ready(blur, motion)
            })
            // Low memory: frame 1 packs into the reference's (aliased) upload buffer, so only after the reference is on the GPU.
            val first = if (comparisons.isEmpty() || lowMem) null else prepare(1)
            if (config.mobileCpuMatcher == null) timed("cpu.pack") { pack(reference, frameMap[0]) }
            begin(2)
            pyramid(0, refLevels)
            if (periodGuard) {
                // Grey noise ~ half the raw green's (FIR low-pass); lo/hi from SRP_PERIOD_GUARD_TH (research default 0.15,0.35).
                val th = System.getenv("SRP_PERIOD_GUARD_TH")?.split(",")?.mapNotNull { it.toFloatOrNull() }?.takeIf { it.size == 2 } ?: listOf(0.15f, 0.35f)
                run2d("period_guard", longArrayOf(refLevels.last(), guardImg), longArrayOf(SAMPLED, STORAGE),
                    push(0 to w, 1 to h, 7 to 0.5f * config.kernelAlpha[1].toFloat(), 8 to 0.5f * config.kernelBeta[1].toFloat(),
                        11 to th[0], 12 to th[1]), guardW * 16, guardH * 16)
            }
            for (p in 0 until levels) run("hess_img", mobile["hess_img"], longArrayOf(refLevels[p], hessRes[p]),
                longArrayOf(SAMPLED, 4L * tilesX(p) * tilesY(p)),
                push(0 to shapes[p].second, 1 to shapes[p].first, 3 to tilesX(p) * tilesY(p), 5 to tileOf(p), 12 to tilesX(p)),
                tilesX(p).toLong() * tilesY(p))
            submit()
            begin(0)
            run2d("ref_stats", longArrayOf(rawImg[0], refImg), longArrayOf(SAMPLED, STORAGE), push(0 to gw, 1 to gh), gw, gh)
            if (knOn) timed("gpu.kernelNet") {
                val sc = reference.sumOf { r -> r.sum().toDouble() }.div(w.toDouble() * h).toFloat()
                println("sr-pipeline KernelNet: reference mean %.5f, frames %d".format(sc, frames))
                kernelNet(sc)
                knDump("kn_cov")
                if (blendFloor) {
                    holeAdd(null)
                    blendFloorPass(0, 0)
                }
            }
            if (rp.s3) run2d("ref_hf", longArrayOf(refImg, hfImg), longArrayOf(SAMPLED, STORAGE),
                push(0 to gw, 1 to gh, 15 to rp.s3Rho, 16 to rp.s3K,
                    17 to config.kernelAlpha[0], 18 to config.kernelAlpha[1], 19 to config.kernelAlpha[2],
                    20 to config.kernelBeta[0], 21 to config.kernelBeta[1], 22 to config.kernelBeta[2]), gw, gh)
            setFlow(0, FloatArray(flowN.toInt()))
            motionField(0)
            window(work, rImg, 0, 3, 0, 0)   // r = 1
            if (comparisons.isNotEmpty()) run2d("unblocker", longArrayOf(rawImg[0], scores),
                longArrayOf(SAMPLED, scoreW.toLong() * scoreH),
                push(0 to w, 1 to h, 7 to sharpA, 8 to sharpB), scoreW, scoreH)
            if (greenFit != null || rexture || evening) merge(0, auxiliaryOnly = true)
            if (comparisons.isEmpty()) { if (blendFloor) floorPass(0, 2); merge(0) }
            submit()
            fun alignAsync(f: Int) {
                if (matcher != null) return
                begin(2 + (f and 1))
                pyramid(f and 1, movLevels)
                align(f and 1)
                alignNet(f and 1, 2 + (f and 1))
                submit()
            }
            val last = comparisons.size
            if (lowMem && last > 0) { waitFor(2); waitFor(0) }
            var current = if (last > 0) timed("cpu.waitDecode") { (first ?: prepare(1)).get() } else null
            if (last > 0) alignAsync(1)
            // Structure-tensor confidence for the motion field.
            timed("cpu.refWait") { waitFor(2) }
            var next = if (last > 1 && !lowMem) prepare(2) else null
            val hess = FloatArray(4 * ftx * fty).also { out ->
                val b = SrpBridge.directFloats(out.size)
                ok("motion confidence", SrpBridge.downloadResident(handle, hessRes[levels - 1], b, out.size.toLong()))
                b.asFloatBuffer().get(out)
            }
            val field = MotionField(ftx, fty, hess)
            for (f in 1..last) {
                val slot = f and 1
                if (matcher == null) timed("align") { waitFor(slot + 2) }
                // Low memory: the shared upload buffer is free once frame f's alignment (its only reader) is done, so
                // frame f + 1 decodes and packs on the CPU while the GPU merges frame f; only its alignment (which
                // rewrites the shared RAW image) waits for the merge. Same GPU work in the same order.
                if (lowMem && f < last) next = prepare(f + 1)
                val cpuFlow = timed("cpu.waitMatcher") { current!!.motion?.get() }
                if (matcher != null) {
                    if (cpuFlow == null) timed("gpu.matcherFallback") {
                        println("sr-pipeline CPU matcher fallback for frame $f")
                        begin(slot + 2)
                        pyramid(slot, movLevels)
                        align(slot)
                        alignNet(slot, slot + 2)
                        submit()
                        waitFor(slot + 2)
                    } else {
                        begin(slot + 2)
                        setFlow(slot, cpuFlow)
                        seedMap?.let { it.duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer().put(cpuFlow) }
                        if (config.refineMobileCpuFlow && System.getenv("SRP_CPU_REFINE") != "0") {   // SRP_CPU_REFINE=0: raw CPU flow (A/B)
                            rawAndGrey(slot, movLevels.last())
                            align(slot, levels - 1, cpuRadius, seedRes)
                        } else {
                            run2d("raw_image", longArrayOf(frameRes[slot], rawImg[slot]),
                                longArrayOf(stageFloats, STORAGE), push(0 to w, 1 to h), w, h)
                        }
                        submit()
                        waitFor(slot + 2)
                    }
                }
                val flow = FloatArray(flowN.toInt()).also {
                    flowMap[slot].duplicate().order(ByteOrder.nativeOrder()).asFloatBuffer().get(it)
                    if (halfAlign) for (i in it.indices) it[i] *= 2f   // half-res level px -> sensor px
                }
                val dump = VulkanPipeline.dumpDir
                dump?.let { writeFloats(java.io.File(it, "pre_%02d.f32".format(f - 1)), flow) }
                val blur = current!!.blur
                // Queue the next alignment first: it keeps the GPU busy while the CPU regularises this flow.
                if (f < last && !lowMem) {
                    current = timed("cpu.waitDecode") { next!!.get() }
                    next = if (f + 2 <= last) prepare(f + 2) else null
                    alignAsync(f + 1)
                }
                if (VulkanPipeline.flowRegularize) timed("cpu.motionField") { field.regularizeNative(flow, rp.mt) }
                setFlow(slot, flow)
                begin(slot)
                motionField(slot)
                robustness(slot, blur, first = f == 1)
                if (blendFloor) { holeAdd(flow); floorPass(slot, 1) }
                merge(f)
                submit()
                if (f == 1 && probeOn) { waitFor(slot); probeAcc("frame1") }
                if (lowMem && f < last) {
                    // One upload buffer and RAW image: frame f must be merged before frame f + 1 is packed and aligned.
                    timed("gpu.lowMemWait") { waitFor(slot) }
                    current = timed("cpu.waitDecode") { next!!.get() }
                    next = null
                    alignAsync(f + 1)
                }
                dump?.let { dir ->
                    // Same files as the staged path: regularised flow and the robustness map before the blur weight.
                    writeFloats(java.io.File(dir, "flow_%02d_%dx%d.f32".format(f - 1, ftx, fty)), flow)
                    waitFor(slot)
                    val r = res(n)
                    begin(slot); run2d("img_dump", longArrayOf(rImg, r), longArrayOf(SAMPLED, n), push(0 to gw, 1 to gh, 7 to 1f / blur), gw, gh); submit(); waitFor(slot)
                    val b = SrpBridge.directFloats(n.toInt())
                    ok("dump", SrpBridge.downloadResident(handle, r, b, n))
                    writeFloats(java.io.File(dir, "r_%02d_%dx%d.f32".format(f - 1, gw, gh)), FloatArray(n.toInt()).also { b.asFloatBuffer().get(it) })
                }
            }
            timed("cpu.finalWait") { for (s in 0..3) waitFor(s) }
            if (last > 0) {
                VulkanPipeline.dumpDir?.let { dir ->
                    val buffer = SrpBridge.directFloats(n.toInt())
                    ok("coverage dump", SrpBridge.downloadResident(handle, coverage, buffer, n))
                    val values = FloatArray(n.toInt())
                    buffer.asFloatBuffer().get(values)
                    writeFloats(java.io.File(dir, "accumulated_rejection_${gw}x${gh}.f32"), values)
                    if (periodGuard) {
                        val gn = guardW.toLong() * guardH
                        val r = res(gn)
                        begin(0)   // after the final wait no batch is open
                        run2d("img_dump", longArrayOf(guardImg, r), longArrayOf(SAMPLED, gn), push(0 to guardW, 1 to guardH, 7 to 1f, 10 to 1), guardW, guardH)
                        submit(); waitFor(0)
                        val gb = SrpBridge.directFloats(gn.toInt())
                        ok("guard dump", SrpBridge.downloadResident(handle, r, gb, gn))
                        writeFloats(java.io.File(dir, "period_guard_${guardW}x$guardH.f32"), FloatArray(gn.toInt()).also { gb.asFloatBuffer().get(it) })
                    }
                }
                // The comparison uploads reuse both RAW slots. Restore the reference for the final gather.
                timed("cpu.pack") { pack(reference, frameMap[0]) }
                setFlow(0, FloatArray(flowN.toInt()))
                begin(0)
                run2d("raw_image", longArrayOf(frameRes[0], rawImg[0]), longArrayOf(stageFloats, STORAGE),
                    push(0 to w, 1 to h), w, h)
                motionField(0)
                window(work, rImg, 0, 3, 0, 0)
                if (blendFloor) floorPass(0, 2)
                merge(0)
                submit()
                waitFor(0)
                probeAcc("merged")
            }
            val ped = refFuture.first.get()?.also {
                println("sr-pipeline black pedestal %.5f (R %.5f G %.5f B %.5f, se %.6f, %d blocks, neutral %b)".format(
                    it.pedestal, it.r, it.g, it.b, it.sigma, it.blocks, it.neutral)) }?.pedestal ?: 0f
            memReport("loop")
            result = finish(ped, output)
            memReport("end")
        } finally {
            pool.shutdownNow()
            if (pool.awaitTermination(60, java.util.concurrent.TimeUnit.SECONDS)) matcher?.close()
        }
        if (profile) {
            println("sr-pipeline mobile %.0f ms%s".format((System.nanoTime() - start) / 1e6, if (sync) " (sync)" else ""))
            for ((k, v) in clock.entries.sortedByDescending { it.value }) println("  %.1f %s".format(v / 1e6, k))
        }
        return result!!
    }

    /**
     * Frees every image and resident except [keep] once the GPU is idle. The merge's peak is the
     * frame loop; releasing its working set before the output exists keeps the output (12 B per
     * output pixel, 48 B per sensor pixel at 2x) out of that peak. Numerics are unchanged.
     */
    private fun releaseAllBut(vararg keep: Long) {
        for (s in 0..3) SrpBridge.nativeBatchWait(handle, s)
        for (r in mapped) if (r !in keep) SrpBridge.nativeUnmapResident(handle, r)
        mapped.retainAll { it in keep }
        aliases.entries.removeAll { (a, owner) -> (owner !in keep).also { if (it) SrpBridge.nativeFreeImage(handle, a) } }
        for (i in images) if (i !in keep) { SrpBridge.nativeFreeImage(handle, i); untrack(i) }
        images.retainAll { it in keep }
        for (r in owned) if (r !in keep) { SrpBridge.freeResident(handle, r); untrack(r) }
        owned.retainAll { it in keep }
    }

    /** pyr_even.comp ops 0..10 on [img] in place; [scratch] = the free den buffer ([total] floats). */
    private fun pyramidEven(img: Long, scratch: Long) {
        // Per-op variants when shipped (fewer registers, shared memory only where used); else the all-ops module.
        fun spirvFor(op: Int): ByteArray {
            val v = when (op) { in 0..5 -> "cells"; 6 -> "down"; 8, 9 -> "gain"; else -> "up" }
            if (imgOut) return mobile.img("pyr_even_$v") ?: requireNotNull(mobile.img("pyr_even")) { "pyr_even_i missing" }
            return if (mobile.has("pyr_even_$v")) mobile["pyr_even_$v"] else mobile["pyr_even"]
        }
        val t = VulkanPipeline.evenTargets
        // Noise-model gains (luma, colour) over the synthetic-burst table: handheld merges carry ~2x the colour
        // noise energy of a static burst at the same m (33TJ, 2026-12-02); SRP_EVEN_G=l,c overrides.
        val gain = System.getenv("SRP_EVEN_G")?.split(',')?.map { it.toFloat() } ?: listOf(2f, 12f)   // 2026-12-03, film kernels: colour 12 matches rawr's 2-8 px colour noise on moving subjects at +3 EV (3 left 1.3-1.4x); colour detail kept
        val mx = (outW + evenCell - 1) / evenCell; val my = (outH + evenCell - 1) / evenCell
        val rx = (mx + 1) / 2; val ry = (my + 1) / 2
        fun lv(l: Int) = Pair((outW + (1 shl l) - 1) shr l, (outH + (1 shl l) - 1) shr l)
        val atlas = (1..6).sumOf { lv(it).first.toLong() * lv(it).second }
        val need = 2 * (3 * atlas + lv(1).first.toLong() * lv(1).second + lv(2).first.toLong() * lv(2).second)
        require(need <= total) { "pyr_even scratch $need > $total" }
        val cellsSize = 2L * (mx.toLong() * my + 2L * rx * ry)
        val bufs = longArrayOf(img, evenAcc, scratch, evenCellsRes)
        val sizes = longArrayOf(outSize, evenAccWords, outSize, cellsSize)
        fun go(op: Int, level: Int, gw2: Int, gh2: Int) = timed("gpu.pyrEven.$op.$level") {
            ok("pyr_even", SrpBridge.dispatch2d(handle, spirvFor(op), bufs, sizes,
                push(0 to outW, 1 to outH, 2 to outPx.toInt(), 4 to level, 5 to evenCell, 6 to scale,
                    7 to (config.kernelAlpha[1] + config.kernelAlpha[3]) / 2f, 8 to (config.kernelBeta[1] + config.kernelBeta[3]) / 2f,
                    10 to op, 11 to gw, 12 to gh, 13 to wb[0], 14 to wb[1], 15 to (if (scale >= 1.5f) 1 else 0),
                    16 to t[0], 17 to t[1], 18 to t[2], 19 to t[3],
                    20 to (if (System.getenv("SRP_EVEN_DEBUG") == "1") 1 else 0), 21 to gain[0], 22 to gain[1], 24 to lgL), gw2, gh2))
        }
        go(0, 0, mx, my)
        for (op in 1..5) go(op, 0, rx, ry)
        for (l in 1..6) go(6, l, lv(l).first, lv(l).second)
        for (l in 0..5) { go(8, l, lv(l + 1).first, lv(l + 1).second); go(9, l, lv(l + 1).first, lv(l + 1).second) }
        for (l in 5 downTo 0) go(10, l, lv(l).first, lv(l).second)
    }

    private fun finish(pedestal: Float, output: () -> ByteBuffer): ByteBuffer {
        if (packedAcc) {
            // Free the frame loop's images/buffers (accumulator + evening sums stay), then unpack.
            releaseAllBut(accRes, evenAcc, evenCellsRes, if (fallback) frameRes[0] else 0L, fitBg, fitCenter, fitAxial, fitDiagonal, fitW, cdImg, fieldImg)
            numRes = outArray()
            begin(0)
            runGrid("mfsr_divide", bdaOr("mfsr_divide", mobile.acc("mfsr_divide")!!), longArrayOf(accRes, numRes), longArrayOf(outSize, outSize),
                push(2 to total.toInt()).addr(0, accRes).addr(1, numRes), outPx)
            submit(); waitFor(0)
            probe("divide", numRes)
            freeOut(accRes)
            denRes = denArray()
            begin(0)
        } else {
            begin(0)
            runGrid("mfsr_divide", bdaOr("mfsr_divide", mobile["mfsr_divide"]), longArrayOf(numRes, denRes), longArrayOf(outSize, outSize),
                push(2 to total.toInt()).addr(0, numRes).addr(1, denRes), total)
            if (probeOn) { submit(); waitFor(0); probe("divide", numRes); begin(0) }
        }
        var img = numRes
        if (fallback && frames > 1 && evenSumG2 > 0.0) {
            val (lo, hi) = VulkanPipeline.fallbackRange!!
            fun spirv(op: Int) = (if (op == 0) "ref_fallback_demosaic" else "ref_fallback_blend").let {
                if (imgOut) mobile.img(it) ?: requireNotNull(mobile.img("ref_fallback")) { "ref_fallback_i missing" }
                else if (mobile.has(it)) mobile[it] else mobile["ref_fallback"] }
            val bufs = longArrayOf(frameRes[0], numRes, evenAcc, denRes)
            val sizes = longArrayOf(stageFloats, outSize, evenAccWords, outSize)
            for (op in 0..1) timed("gpu.fallback.$op") { ok("ref_fallback", SrpBridge.dispatch2d(handle, spirv(op), bufs, sizes,
                push(0 to w, 1 to h, 6 to scale, 7 to wb[0], 8 to wb[1], 10 to op, 11 to gw, 12 to gh,
                    13 to outW, 14 to outH, 15 to lo, 16 to hi, 17 to (if (rawHalf) 1 else 0), 24 to lgL), if (op == 0) w else outW, if (op == 0) h else outH)) }
        }
        if (pyrEven && frames > 1 && evenSumG2 > 0.0) {
            if (imgOut) {
                // The scratch holds packed fp16 pairs: an R32UI view of den's memory (float stores could flush the
                // denormal bit patterns); den is rewritten as float afterwards (fallback scratch / finish).
                val scratch = SrpBridge.nativeImageAlias(handle, denRes, true)
                require(scratch != 0L) { "MobileMerge: R32UI alias of den failed" }
                aliases[scratch] = denRes
                pyramidEven(numRes, scratch)
            } else pyramidEven(numRes, denRes)
        } else if (evening && frames > 1 && evenSumG2 > 0.0) {
            runGrid("noiseEven", bdaOr("noise_even", spirvs.noiseEven!!), longArrayOf(numRes, denRes, evenAcc), longArrayOf(outSize, outSize, evenAccWords),
                push(0 to outW, 1 to outH, 2 to outPx.toInt(), 6 to scale, 11 to gw, 12 to gh,
                    13 to (evenSumG * evenSumG / evenSumG2).toFloat(), 14 to frames.toFloat(),
                    15 to (config.kernelAlpha[1] + config.kernelAlpha[3]) / 2f, 16 to (config.kernelBeta[1] + config.kernelBeta[3]) / 2f,
                    17 to kotlin.math.round(2f * scale).toInt().coerceIn(2, 6), 18 to VulkanPipeline.NOISE_EVEN_RANGE).addr(0, numRes).addr(1, denRes), outPx)
            img = denRes
        }
        if (probeOn) { submit(); waitFor(0); probe("evening", img); begin(0) }
        // The green solve binds the output by descriptor: skipped when that cannot reach all of it.
        if ((bda || imgOut) && greenFit != null) println("sr-pipeline mobile: green fit skipped (output beyond maxStorageBufferRange)")
        greenFit?.takeIf { !bda && !imgOut }?.let { timed("greenSolve") { it.solveResident(img, if (img == numRes) denRes else numRes,
            config.kernelAlpha[1], config.kernelBeta[1], pedestal, wb) } }
        if (rexture && frames > 1) {
            fit(1, cdImg, w, h, img, outSize)   // the step's change into fitBg.x
            fit(2, cdImg, w, h, img, outSize)   // added as grey
        }
        submit()
        timed("cpu.solveWait") { waitFor(0) }
        begin(1)
        // imgOut: the CA fit reads the output on the host, so download it into the result buffer first.
        var out: ByteBuffer? = null
        if (config.lateralCa && spirvs.caWarp != null) {
            val f = timed("cpu.lateralCa") { requireNotNull(if (!imgOut) SrpBridge.nativeLateralCaFit(handle, img, outW, outH, scale) else {
                val o = timed("cpu.caAlloc") { output() }.also { out = it }
                timed("cpu.caDownload") { ok("download", SrpBridge.downloadResident(handle, img, o, total)) }
                o.rewind()
                timed("cpu.caFit") { SrpBridge.nativeLateralCaFitBuffer(o, outW, outH, scale) }
            }) }
            val ca = LateralCa.Fit(f[0], f[1], f[2], f[3], f[4].toInt())
            val shift = ca.cornerShift(outW, outH)
            println("sr-pipeline lateralCa kR=%.6f kB=%.6f nccR=%.3f nccB=%.3f points=%d cornerShift=%.2fpx".format(
                ca.kR, ca.kB, ca.nccR, ca.nccB, ca.points, shift))
            if (shift >= LateralCa.MIN_CORNER_SHIFT_PX) {
                val dst = if (img == numRes) denRes else numRes
                runGrid("caWarp", bdaOr("ca_warp", spirvs.caWarp), longArrayOf(img, dst), longArrayOf(outSize, outSize),
                    push(0 to outW, 1 to outH, 2 to outPx.toInt(), 6 to scale, 7 to ca.kR, 8 to ca.kB, 11 to w, 12 to h).addr(0, img).addr(1, dst), outPx)
                img = dst
            }
        }
        if (VulkanPipeline.zipGateK > 0f && frames > 1 && mobile.has("zip_gate")) {
            val dst = if (img == numRes) denRes else numRes
            run2d("zip_gate", longArrayOf(img, dst), longArrayOf(outSize, outSize),
                push(0 to outW, 1 to outH, 2 to outPx.toInt(), 7 to config.kernelAlpha[1], 8 to config.kernelBeta[1],
                    11 to VulkanPipeline.zipGateK).addr(0, img).addr(1, dst), outW, outH)
            img = dst
        }
        runGrid("finish", bdaOr("mfsr_finish", mobile["mfsr_finish"]), longArrayOf(img), longArrayOf(outSize),
            push(0 to outW, 1 to outH, 2 to outPx.toInt(), 7 to wb[0], 8 to wb[1], 9 to maxOf(0f, pedestal)).addr(0, img), outPx)
        submit()
        timed("cpu.finishWait") { waitFor(1) }
        probe("finish", img)
        releaseAllBut(img)
        val result = out ?: output()
        timed("download") { ok("download", SrpBridge.downloadResident(handle, img, result, total)) }
        result.rewind()
        return result
    }

    override fun close() {
        for (s in 0..3) SrpBridge.nativeBatchWait(handle, s)
        for (r in mapped) SrpBridge.nativeUnmapResident(handle, r)
        for (a in aliases.keys) SrpBridge.nativeFreeImage(handle, a)
        aliases.clear()
        for (i in images) SrpBridge.nativeFreeImage(handle, i)
        for (r in owned) SrpBridge.freeResident(handle, r)
    }
}
