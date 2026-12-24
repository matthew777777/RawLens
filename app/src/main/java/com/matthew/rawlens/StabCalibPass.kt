// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.util.Log
import kotlin.math.sqrt

/**
 * Stage-3 measurement pass: decodes the first [MAX_FRAMES] frames of the
 * staged MP4 into small luma images and measures the global centre
 * translation between consecutive frames ([StabCalib.GlobalShift]) for
 * [StabCalib.calibrate]. It runs before the warp pass, so it costs one
 * extra partial decode (about 10 s of footage).
 *
 * Fail-soft: any problem returns what was measured so far (possibly none),
 * and the planner then runs uncalibrated.
 */
internal object StabCalibPass {
    private const val TAG = "StabCalib"
    const val MAX_FRAMES = 600
    private const val TARGET_W = 320
    /** Max standard error of an accepted pair shift, luma px (≈2 encode px at 4K/320). */
    private const val MAX_SE_LUMA_PX = 0.25

    /** Calibration pairs (first [MAX_FRAMES]) and, when [vision], picture strips over the whole take. */
    class Measurement(val pairs: List<StabCalib.PairShift>, val strips: StabVision.Strips?)

    fun measure(context: android.content.Context, source: android.net.Uri, take: StabSidecar.Take,
                vision: Boolean = false): Measurement {
        val out = ArrayList<StabCalib.PairShift>()
        var meter: StabVision.Meter? = null
        var visionStep = 1
        var extractor: MediaExtractor? = null
        var decoder: MediaCodec? = null
        try {
            extractor = MediaExtractor()
            extractor.setDataSource(context, source, null)
            var track = -1
            for (i in 0 until extractor.trackCount) {
                if (extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    track = i
                    break
                }
            }
            if (track < 0) return Measurement(out, null)
            val format = extractor.getTrackFormat(track)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: return Measurement(out, null)
            val w = format.getInteger(MediaFormat.KEY_WIDTH)
            val h = format.getInteger(MediaFormat.KEY_HEIGHT)
            val name = EncodedVideoProbe.preferredHwDecoder(mime, w, h)
            decoder = if (name != null) MediaCodec.createByCodecName(name) else MediaCodec.createDecoderByType(mime)
            decoder.configure(format, null, null, 0)
            decoder.start()
            extractor.selectTrack(track)

            val step = maxOf(1, w / TARGET_W)
            val lw = w / step
            val lh = h / step
            val scale = w.toDouble() / lw // encode px per luma px
            val fps = take.header.fps
            val frames = take.frameTimestampsNs.size
            if (vision) {
                visionStep = maxOf(1, w / StabVision.TARGET_W)
                val vw = w / visionStep
                val vh = h / visionStep
                if (vw >= StabVision.FW && vh >= 3 * StabVision.FH) {
                    meter = StabVision.Meter(vw, vh, w.toDouble() / vw) { take.frameTimestampsNs[it.coerceIn(0, frames - 1)] }
                } else Log.i(TAG, "vision off: luma ${vw}x$vh too small")
            }
            val decodeLimit = if (meter != null) Int.MAX_VALUE else MAX_FRAMES
            var rejected = 0
            var prev: FloatArray? = null
            var prevIdx = -1
            var decoded = 0
            var inEos = false
            val info = MediaCodec.BufferInfo()
            var stall = 0
            while (decoded < decodeLimit && stall < 2000) {
                var progress = false
                if (!inEos) {
                    val inIdx = decoder.dequeueInputBuffer(1_000)
                    if (inIdx >= 0) {
                        val buf = decoder.getInputBuffer(inIdx)!!
                        val n = extractor.readSampleData(buf, 0)
                        if (n < 0) {
                            decoder.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inEos = true
                        } else {
                            decoder.queueInputBuffer(inIdx, 0, n, extractor.sampleTime, extractor.sampleFlags)
                            extractor.advance()
                        }
                        progress = true
                    }
                }
                val outIdx = decoder.dequeueOutputBuffer(info, 1_000)
                if (outIdx >= 0) {
                    progress = true
                    val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    if (info.size > 0) {
                        val img = decoder.getOutputImage(outIdx)
                        val calib = decoded < MAX_FRAMES
                        val luma = if (calib) img?.let { lumaOf(it, lw, lh, step) } else null
                        val idx = EncodedVideoStabilizer.frameIndexForPts(info.presentationTimeUs, fps, frames)
                        meter?.let { m -> img?.let { im -> stripsOf(im, m, visionStep)?.let { m.offer(idx, it, sidesOf(im, m, visionStep)) } } }
                        img?.close()
                        decoded++
                        val p = prev
                        if (calib && luma != null && p != null && idx == prevIdx + 1) {
                            val s = StabCalib.GlobalShift.measure(p, luma, lw, lh)
                            // Keep pairs whose shift is known to < MAX_SE_LUMA_PX
                            // (≈2 encode px at 320 wide); weight 1/se² (normalised).
                            if (s != null && s.stdErr.isFinite() && s.stdErr < MAX_SE_LUMA_PX) {
                                val w = (MAX_SE_LUMA_PX * MAX_SE_LUMA_PX) / (s.stdErr * s.stdErr).coerceAtLeast(1e-6)
                                out.add(StabCalib.PairShift(prevIdx, s.dx * scale, s.dy * scale, w.coerceAtMost(100.0)))
                            } else {
                                rejected++
                            }
                        }
                        if (calib) {
                            prev = luma
                            prevIdx = idx
                        }
                    }
                    decoder.releaseOutputBuffer(outIdx, false)
                    if (eos) break
                }
                stall = if (progress) 0 else stall + 1
            }
            Log.i(TAG, "measured pairs=${out.size} rejected=$rejected decoded=$decoded luma=${lw}x$lh " +
                "seMedianPx=${out.map { MAX_SE_LUMA_PX / sqrt(it.weight) }.sorted().getOrNull(out.size / 2)}" +
                (meter?.let { " vision pairs=${it.pairs.size} rejected=${it.rejected} luma=${it.lumaW}x${it.lumaH}" } ?: ""))
        } catch (e: Exception) {
            Log.w(TAG, "calibration pass stopped (${e.message}); pairs=${out.size}")
        } finally {
            try { decoder?.stop() } catch (_: Exception) {}
            try { decoder?.release() } catch (_: Exception) {}
            try { extractor?.release() } catch (_: Exception) {}
        }
        return Measurement(out, meter?.result())
    }

    private fun code10(buf: java.nio.ByteBuffer, p: Int): Int =
        ((buf.get(p).toInt() and 0xFF) or ((buf.get(p + 1).toInt() and 0xFF) shl 8)) ushr 6

    /** The meter's three FW×FH strips at 1/[step] scale (2x2 box per luma px), codes 0..1. */
    private fun stripsOf(img: android.media.Image, m: StabVision.Meter, step: Int): Array<FloatArray>? {
        val plane = img.planes.firstOrNull() ?: return null
        val buf = plane.buffer
        val rs = plane.rowStride
        val ps = plane.pixelStride
        val tenBit = EncodedVideoStabilizer.isTenBitOutput(ps)
        val o0 = step / 4
        val o1 = (3 * step) / 4
        val norm = if (tenBit) 1f / (1023f * 4f) else 1f / (255f * 4f)
        val fw = StabVision.FW
        return Array(3) { s ->
            val out = FloatArray(fw * StabVision.FH)
            for (y in 0 until StabVision.FH) {
                val ly = (m.stripTop[s] + y) * step
                for (x in 0 until fw) {
                    val lx = (m.x0 + x) * step
                    val r0 = (ly + o0) * rs
                    val r1 = (ly + o1) * rs
                    val c0 = (lx + o0) * ps
                    val c1 = (lx + o1) * ps
                    out[y * fw + x] = if (tenBit) {
                        (code10(buf, r0 + c0) + code10(buf, r0 + c1) + code10(buf, r1 + c0) + code10(buf, r1 + c1)) * norm
                    } else {
                        ((buf.get(r0 + c0).toInt() and 0xFF) + (buf.get(r0 + c1).toInt() and 0xFF) +
                            (buf.get(r1 + c0).toInt() and 0xFF) + (buf.get(r1 + c1).toInt() and 0xFF)) * norm
                    }
                }
            }
            out
        }
    }

    /** The meter's left/right SW×FH side windows on the middle strip's rows, or null. */
    private fun sidesOf(img: android.media.Image, m: StabVision.Meter, step: Int): Array<FloatArray>? {
        if (!m.hasSides) return null
        return Array(2) { s -> windowOf(img, m.sideX0[s], m.stripTop[1], StabVision.SW, StabVision.FH, step) ?: return null }
    }

    /** One [ww]×[wh] window at luma ([x0],[y0]), 1/[step] scale with a 2x2 box, codes 0..1. */
    private fun windowOf(img: android.media.Image, x0: Int, y0: Int, ww: Int, wh: Int, step: Int): FloatArray? {
        val plane = img.planes.firstOrNull() ?: return null
        val buf = plane.buffer
        val rs = plane.rowStride
        val ps = plane.pixelStride
        val tenBit = EncodedVideoStabilizer.isTenBitOutput(ps)
        val o0 = step / 4
        val o1 = (3 * step) / 4
        val norm = if (tenBit) 1f / (1023f * 4f) else 1f / (255f * 4f)
        val out = FloatArray(ww * wh)
        for (y in 0 until wh) {
            val ly = (y0 + y) * step
            val r0 = (ly + o0) * rs
            val r1 = (ly + o1) * rs
            for (x in 0 until ww) {
                val lx = (x0 + x) * step
                val c0 = (lx + o0) * ps
                val c1 = (lx + o1) * ps
                out[y * ww + x] = if (tenBit) {
                    (code10(buf, r0 + c0) + code10(buf, r0 + c1) + code10(buf, r1 + c0) + code10(buf, r1 + c1)) * norm
                } else {
                    ((buf.get(r0 + c0).toInt() and 0xFF) + (buf.get(r0 + c1).toInt() and 0xFF) +
                        (buf.get(r1 + c0).toInt() and 0xFF) + (buf.get(r1 + c1).toInt() and 0xFF)) * norm
                }
            }
        }
        return out
    }

    /** Box-filtered (3x3 samples per cell) luma at 1/[step] scale, codes normalised to 0..1. */
    private fun lumaOf(img: android.media.Image, lw: Int, lh: Int, step: Int): FloatArray? {
        val plane = img.planes.firstOrNull() ?: return null
        val buf = plane.buffer
        val rs = plane.rowStride
        val ps = plane.pixelStride
        val tenBit = EncodedVideoStabilizer.isTenBitOutput(ps)
        val o = FloatArray(lw * lh)
        val offs = intArrayOf(step / 6, step / 2, (5 * step) / 6)
        val norm = if (tenBit) 1f / (1023f * 9f) else 1f / (255f * 9f)
        for (y in 0 until lh) for (x in 0 until lw) {
            var acc = 0
            for (oy in offs) for (ox in offs) {
                val p = (y * step + oy) * rs + (x * step + ox) * ps
                acc += if (tenBit) {
                    ((buf.get(p).toInt() and 0xFF) or ((buf.get(p + 1).toInt() and 0xFF) shl 8)) ushr 6
                } else {
                    buf.get(p).toInt() and 0xFF
                }
            }
            o[y * lw + x] = acc * norm
        }
        return o
    }
}
