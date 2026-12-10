// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlin.math.cos
import kotlin.math.sin

/**
 * .CRAW end to end through the app's JNI libraries, no camera needed:
 * recorder-shaped encode (N parallel workers, in-order commit with audio and
 * gyro), then decode every frame back through [CrawReader] bit-exact.
 *
 * Also the on-device performance gate: sustained encode throughput with the
 * recorder's worker model must reach 4080x3060 @ 30 fps (374 MPix/s) at
 * 12-bit. Results go to `files/craw-roundtrip.json` for the bench harness.
 * Options: `-e crawFrames 60`, `-e crawWorkers 4`, `-e crawMinMpix 374`.
 */
class CrawRoundTripDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val args = InstrumentationRegistry.getArguments()

    private fun syntheticFrame(width: Int, height: Int, bits: Int, seed: Int): ByteBuffer {
        val rng = java.util.Random(seed.toLong())
        val max = (1 shl bits) - 1
        val buf = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.LITTLE_ENDIAN)
        val sb = buf.asShortBuffer()
        for (y in 0 until height) for (x in 0 until width) {
            val scene = 0.25 + 0.2 * sin((x + seed * 40) * 0.004) * cos(y * 0.006) + (if ((x and 1) == (y and 1)) 0.05 else 0.0)
            val v = (scene * max + rng.nextGaussian() * 4.0).toInt().coerceIn(0, max)
            sb.put(y * width + x, v.toShort())
        }
        return buf
    }

    @Test fun encodeCommitDecodeIsBitExactAndFastEnough() {
        assumeTrue("craw writer library unavailable", CrawWriter.available)
        assumeTrue("craw reader library unavailable", CrawReader.available)
        val width = 4080
        val height = 3060
        val bits = 12
        val frames = args.getString("crawFrames")?.toInt() ?: 60
        val workers = args.getString("crawWorkers")?.toInt() ?: 4
        val minMpix = args.getString("crawMinMpix")?.toDouble() ?: 374.0
        val codec = args.getString("crawCodec")?.toInt() ?: CrawWriter.CODEC_FAST
        val sources = List(4) { syntheticFrame(width, height, bits, it) }
        val file = File(context.cacheDir, "craw-roundtrip.craw").apply { delete() }

        val handle = CrawWriter.open(file.absolutePath, "{\"sensor\":{\"width\":$width,\"height\":$height,\"bit_depth\":$bits,\"cfa\":\"RGGB\"}}")
        val pool = Executors.newFixedThreadPool(workers)
        val bound = CrawFormat.payloadBound(width, height)
        // Pooled payload buffers, as in RawVideoRecorder (no per-frame allocation).
        val buffers = java.util.concurrent.ArrayBlockingQueue<ByteBuffer>(workers * 2 + 1).apply {
            repeat(workers * 2 + 1) { add(ByteBuffer.allocateDirect(bound)) }
        }
        var payloadBytes = 0L
        val t0 = SystemClock.elapsedRealtimeNanos()
        try {
            // Keep `workers` frames in flight; commit strictly in order, like RawVideoRecorder.
            val inflight = ArrayDeque<Pair<Int, Future<ByteBuffer>>>()
            fun submit(i: Int) {
                inflight.addLast(i to pool.submit<ByteBuffer> {
                    val src = sources[i % sources.size].duplicate()
                    val dst = buffers.take().apply { clear() }
                    val n = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2,
                        0, height, dst, false, 0, bits, codec)
                    dst.flip()
                    check(dst.remaining() == n)
                    dst
                })
            }
            var next = 0
            while (next < minOf(workers * 2, frames)) submit(next++)
            val gyroTs = LongArray(8)
            val gyroXyz = FloatArray(24) { it * 0.01f }
            // 32-bit float stereo, as RawVideoRecorder records it.
            val audio = ByteBuffer.allocateDirect(1600 * 2 * 4).order(ByteOrder.LITTLE_ENDIAN)
            while (inflight.isNotEmpty()) {
                val (i, future) = inflight.removeFirst()
                val payload = future.get()
                payloadBytes += payload.remaining()
                val ts = (i + 1) * 33_333_333L
                CrawWriter.writeFrame(handle, payload, payload.remaining(), ts, "{\"iso\":100,\"frame\":$i}")
                for (k in 0 until 8) gyroTs[k] = ts + k * 4_000_000L
                CrawWriter.writeGyro(handle, gyroTs, gyroXyz, 8)
                audio.clear()
                CrawWriter.writeAudio(handle, audio, 1600, 2, ts, float = true)
                buffers.add(payload)
                if (next < frames) submit(next++)
            }
        } finally {
            pool.shutdown()
            CrawWriter.close(handle)
        }
        val seconds = (SystemClock.elapsedRealtimeNanos() - t0) / 1e9
        val mpixPerS = width.toDouble() * height * frames / 1e6 / seconds
        val bpp = payloadBytes * 8.0 / (width.toDouble() * height * frames)
        assertEquals(frames, CrawFormat.closedFrameCount(file))

        // Decode every frame back and compare with its source.
        val reader = CrawReader.open(file.absolutePath)
        var decodeNs = 0L
        try {
            val timestamps = CrawReader.frameTimestamps(reader)!!
            assertEquals(frames, timestamps.size)
            val dst = ByteBuffer.allocateDirect(width * height * 2)
            for ((i, ts) in timestamps.withIndex()) {
                dst.clear()
                val d0 = SystemClock.elapsedRealtimeNanos()
                val (w, h) = CrawReader.decodeFrame(reader, ts, dst)
                decodeNs += SystemClock.elapsedRealtimeNanos() - d0
                assertEquals(width to height, w to h)
                if (i < sources.size || i == frames - 1) {
                    val expect = ByteArray(width * height * 2).also { sources[i % sources.size].duplicate().get(it) }
                    val got = ByteArray(width * height * 2).also { dst.flip(); dst.get(it) }
                    assertArrayEquals("frame $i differs", expect, got)
                }
            }
            assertTrue(CrawReader.containerMetadata(reader)!!.contains("\"bit_depth\":$bits"))
        } finally {
            CrawReader.closeReader(reader)
        }
        val decodeMpix = width.toDouble() * height * frames / 1e6 / (decodeNs / 1e9)
        val json = "{\"device\":\"${android.os.Build.MODEL}\",\"soc\":\"${android.os.Build.HARDWARE}\"," +
            "\"width\":$width,\"height\":$height,\"bits\":$bits,\"frames\":$frames,\"workers\":$workers," +
            "\"encode_mpix_per_s\":${"%.1f".format(mpixPerS)},\"fps\":${"%.2f".format(frames / seconds)}," +
            "\"decode_mpix_per_s\":${"%.1f".format(decodeMpix)},\"bpp\":${"%.3f".format(bpp)}," +
            "\"file_mb\":${"%.1f".format(file.length() / 1e6)}}"
        File(context.filesDir, "craw-roundtrip.json").writeText(json + "\n")
        android.util.Log.i("CrawRoundTrip", json)
        file.delete()
        assertTrue("encode $mpixPerS MPix/s < required $minMpix", mpixPerS >= minMpix)
    }

    /**
     * Independent reference of the RGB binning (craw_writer_jni.cpp binRgb),
     * returned as the cell frame: (0,0) R, (0,1) G, (1,0) B, (1,1) 0.
     */
    private fun binReference(src: ShortArray, w: Int, h: Int, cfa: Int): IntArray {
        val ow = w / 2; val oh = h / 2
        val greenEven = cfa == 1 || cfa == 2
        val rPos = arrayOf(intArrayOf(0, 0), intArrayOf(1, 0), intArrayOf(0, 1), intArrayOf(1, 1))[cfa]
        val bPos = arrayOf(intArrayOf(1, 1), intArrayOf(0, 1), intArrayOf(1, 0), intArrayOf(0, 0))[cfa]
        fun m(i: Int, n: Int) = if (i < 0) -i else if (i >= n) 2 * (n - 1) - i else i
        fun at(x: Int, y: Int) = src[m(y, h) * w + m(x, w)].toInt() and 0xffff
        // Integer edge-weighted green (C++ weightedGreen8): t = (dv+4)^2 / sum in
        // Q15 from Arm's 9-bit URECPE reciprocal estimate.
        fun urecpe(x: Long): Long =
            if (x < 0x80000000L) 0xFFFFFFFFL else (((1L shl 19) / (((x ushr 23) and 0x1FF) * 2 + 1) + 1) / 2) shl 23
        fun qdmulh(a: Long, b: Long): Long = (a * b * 2) shr 32
        fun diff(x: Int, y: Int): Int {   // 8 x (C - edge-weighted green)
            val c = at(x, y); val l = at(x - 1, y); val r = at(x + 1, y); val u = at(x, y - 1); val d = at(x, y + 1)
            val dh = 2 * kotlin.math.abs(l - r) + kotlin.math.abs(2 * c - at(x - 2, y) - at(x + 2, y))
            val dv = 2 * kotlin.math.abs(u - d) + kotlin.math.abs(2 * c - at(x, y - 2) - at(x, y + 2))
            val aw = (dv + 4).toLong() * (dv + 4)
            val s = aw + (dh + 4).toLong() * (dh + 4)
            val n = Integer.numberOfLeadingZeros(s.toInt())
            val sn = (s shl n) and 0xFFFFFFFFL
            val rcp = urecpe(sn) shr 1
            val tq = minOf(qdmulh(((aw shl n) and 0xFFFFFFFFL) shr 1, rcp) shr 15, 32767L)
            val m = ((4L * ((l + r) - (u + d))) * tq * 2 + (1L shl 15)) shr 16
            return 8 * c - (4 * (u + d) + m.toInt())
        }
        val white = 1023; val clip = white
        val out = IntArray(w * h)
        for (j in 0 until oh) for (i in 0 until ow) {
            val sx = 2 * i; val sy = 2 * j
            val gin = if (greenEven) at(sx, sy) + at(sx + 1, sy + 1) else at(sx + 1, sy) + at(sx, sy + 1)
            val ring = if (greenEven) at(sx + 1, sy - 1) + at(sx - 1, sy + 1) + at(sx + 2, sy) + at(sx, sy + 2)
                else at(sx - 1, sy) + at(sx, sy - 1) + at(sx + 2, sy + 1) + at(sx + 1, sy + 2)
            val g16 = 6 * gin + ring
            var near = false  // block holds a clipped sample
            for (k in 0 until 4) if (at(2 * i + (k and 1), 2 * j + (k shr 1)) >= clip) near = true
            fun channel(p: IntArray): Int {
                val x = sx + p[0]; val y = sy + p[1]
                // Same-colour neighbours toward the block centre, mirrored on the site grid.
                val tx = 2 * m(i + (if (p[0] == 0) 1 else -1), ow) + p[0]
                val ty = 2 * m(j + (if (p[1] == 0) 1 else -1), oh) + p[1]
                val v = if (near) (9 * at(x, y) + 3 * at(tx, y) + 3 * at(x, ty) + at(tx, ty) + 8) shr 4
                    else (8 * g16 + 9 * diff(x, y) + 3 * diff(tx, y) + 3 * diff(x, ty) + diff(tx, ty) + 64) shr 7
                return v.coerceIn(0, white)
            }
            out[sy * w + sx] = channel(rPos)
            out[sy * w + sx + 1] = (g16 + 8) shr 4
            out[(sy + 1) * w + sx] = channel(bPos)
        }
        return out
    }

    /** Reference of the cheap CFA mode: the RGB-bin reference sampled at each site's colour. */
    private fun binRemosaicReference(src: ShortArray, w: Int, h: Int, cfa: Int): IntArray {
        val cells = binReference(src, w, h, cfa)
        val colour = arrayOf(intArrayOf(0, 1, 1, 2), intArrayOf(1, 0, 2, 1), intArrayOf(1, 2, 0, 1), intArrayOf(2, 1, 1, 0))[cfa]
        val cell = arrayOf(intArrayOf(0, 0), intArrayOf(1, 0), intArrayOf(0, 1))  // (x, y) of R, G, B
        val ow = w / 2
        return IntArray(ow * (h / 2)) { k ->
            val i = k % ow; val j = k / ow
            val c = cell[colour[(j and 1) * 2 + (i and 1)]]
            cells[(2 * j + c[1]) * w + 2 * i + c[0]]
        }
    }

    private fun encodeDecodeBinned(src: ByteBuffer, width: Int, height: Int, cfa: Int, rgb: Boolean = true, codec: Int = CrawWriter.CODEC_LIVE): IntArray {
        val file = File(context.cacheDir, "craw-binned.craw").apply { delete() }
        val handle = CrawWriter.open(file.absolutePath, "{}")
        val dst = ByteBuffer.allocateDirect(CrawFormat.payloadBound(width, height))
        val n = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2, 0, height, dst, true, cfa, 10, codec, rgb)
        dst.flip()
        CrawWriter.writeFrame(handle, dst, n, 1L, "{}")
        CrawWriter.close(handle)
        val reader = CrawReader.open(file.absolutePath)
        try {
            val ts = CrawReader.frameTimestamps(reader)!!.single()
            val out = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.LITTLE_ENDIAN)
            val (ow, oh) = if (rgb) width to height else width / 2 to height / 2  // RGB: cell frame
            assertEquals(ow to oh, CrawReader.decodeFrame(reader, ts, out))
            return IntArray(ow * oh) { out.getShort(it * 2).toInt() and 0xffff }
        } finally {
            CrawReader.closeReader(reader)
            file.delete()
        }
    }

    @Test fun everyRecordingCodecIsListedAndLossless() {
        assumeTrue("craw libraries unavailable", CrawWriter.available && CrawReader.available)
        assertEquals(listOf(3, 5, 6), CrawWriter.recordingCodecs)
        assertEquals("CRAW Auto", CrawWriter.codecDisplayName(CrawWriter.CODEC_AUTO))
        assertEquals(CrawWriter.CODEC_AUTO, CrawWriter.normalizeCodec(CrawWriter.CODEC_AUTO))
        assertEquals(CrawWriter.CODEC_LIVE, CrawWriter.normalizeCodec(1))
        assertEquals("CRAW Dense", CrawWriter.codecDisplayName(5))
        assertEquals(CrawWriter.CODEC_LIVE, CrawWriter.normalizeCodec(4))
        val width = 1024
        val height = 768
        val src = syntheticFrame(width, height, 10, 3)
        val shorts = ShortArray(width * height).also { src.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        // Deprecated codecs are not offered but still encode (1, 2).
        for (codec in CrawWriter.recordingCodecs + listOf(1, 2)) {
            val file = File(context.cacheDir, "craw-codec.craw").apply { delete() }
            val handle = CrawWriter.open(file.absolutePath, "{}")
            val dst = ByteBuffer.allocateDirect(CrawFormat.payloadBound(width, height))
            val n = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2, 0, height, dst, false, 0, 10, codec)
            assertEquals("payload codec ID", codec, dst.get(0).toInt())
            dst.flip()
            CrawWriter.writeFrame(handle, dst, n, 1L, "{}")
            CrawWriter.close(handle)
            val reader = CrawReader.open(file.absolutePath)
            try {
                val out = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.LITTLE_ENDIAN)
                CrawReader.decodeFrame(reader, CrawReader.frameTimestamps(reader)!!.single(), out)
                assertArrayEquals("codec $codec", shorts, ShortArray(width * height) { out.getShort(it * 2) })
            } finally {
                CrawReader.closeReader(reader)
                file.delete()
            }
            for (cfa in 0..3) {
                assertArrayEquals("codec $codec RGB cfa $cfa", binReference(shorts, width, height, cfa),
                    encodeDecodeBinned(src, width, height, cfa, codec = codec))
            }
        }
    }

    /** CRAW Live VL: measures the noise, then stays within half a rounding step of every sample. */
    @Test fun liveVlFollowsMeasuredNoise() {
        assumeTrue("craw libraries unavailable", CrawWriter.available && CrawReader.available)
        val width = 2048
        val height = 1536
        val src = syntheticFrame(width, height, 10, 3)  // noise sigma 4, as at a high ISO
        val shorts = ShortArray(width * height).also { src.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        val tracker = CrawNoiseTracker(64.0, 1023)
        val file = File(context.cacheDir, "craw-vl.craw").apply { delete() }
        val handle = CrawWriter.open(file.absolutePath, "{}")
        val dst = ByteBuffer.allocateDirect(CrawFormat.payloadBound(width, height))
        val sizes = (0 until 2).map { i ->
            dst.clear()
            val noise = tracker.next(i * 100_000_000L, 8000, null)
            val n = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2, 0, height, dst, false, 0, 10,
                CrawWriter.CODEC_LIVE_VL, noise = noise)
            dst.flip()
            CrawWriter.writeFrame(handle, dst, n, i + 1L, "{}")
            n
        }
        CrawWriter.close(handle)
        dst.clear()
        val exact = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2, 0, height, dst, false, 0, 10, CrawWriter.CODEC_LIVE)
        assertTrue("sizes $sizes vs lossless $exact", sizes.all { it < exact * 0.8 })
        val reader = CrawReader.open(file.absolutePath)
        try {
            val out = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (ts in CrawReader.frameTimestamps(reader)!!) {
                out.clear()
                CrawReader.decodeFrame(reader, ts, out)
                var worst = 0
                for (i in shorts.indices) worst = maxOf(worst, kotlin.math.abs(out.getShort(i * 2) - shorts[i]))
                assertTrue("error $worst", worst in 1..3)
            }
        } finally {
            CrawReader.closeReader(reader)
            file.delete()
        }
    }

    @Test fun cheapBinnedFrameIsRemosaicForEveryCfa() {
        assumeTrue("craw libraries unavailable", CrawWriter.available && CrawReader.available)
        val width = 64
        val height = 32
        val src = syntheticFrame(width, height, 10, 7)
        val shorts = ShortArray(width * height).also { src.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        for (cfa in 0..3) {
            assertArrayEquals("cfa $cfa", binRemosaicReference(shorts, width, height, cfa),
                encodeDecodeBinned(src, width, height, cfa, rgb = false))
        }
    }

    @Test fun binnedFrameIsRgbForEveryCfa() {
        assumeTrue("craw libraries unavailable", CrawWriter.available && CrawReader.available)
        val width = 64
        val height = 32
        val src = syntheticFrame(width, height, 10, 7)
        val shorts = ShortArray(width * height).also { src.duplicate().order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }
        for (cfa in 0..3) {
            assertArrayEquals("cfa $cfa", binReference(shorts, width, height, cfa), encodeDecodeBinned(src, width, height, cfa))
        }
        // Flat field passes exactly: R = G = B = 417, unused cell 0.
        val flat = ByteBuffer.allocateDirect(width * height * 2).order(ByteOrder.LITTLE_ENDIAN)
        repeat(width * height) { flat.putShort(it * 2, 417.toShort()) }
        val cells = encodeDecodeBinned(flat, width, height, 0)
        assertTrue(cells.withIndex().all { (k, v) -> v == if ((k / width) % 2 == 1 && k % 2 == 1) 0 else 417 })
    }

    @Test fun lensShadingChunkExpandsIntoFrameJson() {
        assumeTrue("craw libraries unavailable", CrawWriter.available && CrawReader.available)
        val width = 32
        val height = 16
        val src = syntheticFrame(width, height, 10, 3)
        val file = File(context.cacheDir, "craw-shading.craw").apply { delete() }
        val grid = CrawLensShading.Grid(3, 2, FloatArray(24) { 1f + it * 0.125f })
        val handle = CrawWriter.open(file.absolutePath, "{}")
        val dst = ByteBuffer.allocateDirect(CrawFormat.payloadBound(width, height))
        val n = CrawWriter.encodeFrame(src, src.capacity(), width, height, width * 2, 0, height, dst, false, 0, 10)
        dst.flip()
        CrawWriter.writeShading(handle, 1L, 1, grid)
        CrawWriter.writeFrame(handle, dst, n, 1L, "{\"iso\":50,\"lshd_ref\":1}")
        CrawWriter.close(handle)
        val reader = CrawReader.open(file.absolutePath)
        try {
            val ts = CrawReader.frameTimestamps(reader)!!.single()
            val json = org.json.JSONObject(CrawReader.frameMetadata(reader, ts)!!)
            assertEquals(3, json.getInt("lensShadingMapWidth"))
            assertEquals(2, json.getInt("lensShadingMapHeight"))
            val planes = json.getJSONArray("lensShadingMap")
            // Plane ch holds gains[i * 4 + ch], i.e. colour planes R, Gr, Gb, B.
            for (ch in 0 until 4) for (i in 0 until 6)
                assertEquals(grid.gains[i * 4 + ch].toDouble(), planes.getJSONArray(ch).getDouble(i), 1e-6)
            assertEquals(width, json.getInt("width"))
        } finally {
            CrawReader.closeReader(reader)
            file.delete()
        }
    }

    @Test fun autoMeasuresThisPhoneAndPicksALosslessCodec() {
        assumeTrue("craw libraries unavailable", CrawWriter.available)
        val speeds = CrawWriter.measureSpeeds(3)
        android.util.Log.i("CrawAuto", "measured ${speeds.joinToString()}")
        // Lossless codecs only: Auto never picks Live VL.
        assertEquals(listOf(CrawWriter.CODEC_LIVE, CrawWriter.CODEC_DENSE), speeds.toList().chunked(2).map { it[0].toInt() })
        assertTrue(speeds.all { it > 0.0 })
        // 12.5 MP on this phone, idle and with the camera running.
        for (s in listOf(doubleArrayOf(3.0, 1718.0, 5.0, 749.0), doubleArrayOf(3.0, 1118.0, 5.0, 507.0))) {
            assertEquals(CrawWriter.CODEC_DENSE, CrawWriter.chooseCodec(s, 4080, 3060, 30.0))
            assertEquals(CrawWriter.CODEC_LIVE, CrawWriter.chooseCodec(s, 4080, 3060, 60.0))
        }
        // Nothing encodes this in time: the fastest codec. A tiny frame: the smallest files.
        assertEquals(CrawWriter.CODEC_LIVE, CrawWriter.chooseCodec(speeds, 16000, 12000, 240.0))
        assertEquals(CrawWriter.CODEC_DENSE, CrawWriter.chooseCodec(speeds, 640, 480, 24.0))
    }
}
