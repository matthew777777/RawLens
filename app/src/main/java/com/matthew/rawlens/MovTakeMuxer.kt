// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.MediaCodec
import android.media.MediaFormat
import java.io.ByteArrayOutputStream
import java.io.FileDescriptor
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.roundToLong

/**
 * Minimal QuickTime (.mov) writer for CineForm takes: one `CFHD` video track
 * (every sample a sync sample) plus optional AAC (`mp4a` + `esds`) or 16-bit
 * PCM (`sowt`) audio. Samples stream into one 64-bit `mdat`; `moov` is written
 * at [stop]. Tracks starting late get an empty edit, so audio and video keep
 * their recorded offset. Single-threaded, like MediaMuxer.
 *
 * Video format keys: MIME [MIME_CFHD], width, height, and optionally
 * KEY_COLOR_STANDARD / KEY_COLOR_TRANSFER (written as an `nclc` colr box;
 * absent = unspecified primaries / transfer, BT.709 matrix, the S-Log3 case).
 */
internal class MovTakeMuxer private constructor(
    private val channel: FileChannel,
    private val closeable: AutoCloseable?,
) : TakeMuxer {

    constructor(path: String) : this(RandomAccessFile(path, "rw").also { it.setLength(0) }.let { it.channel to it })
    /** [fd] stays open (the caller owns it, e.g. a MediaStore destination). */
    constructor(fd: FileDescriptor) : this(FileOutputStream(fd).channel, null)
    private constructor(p: Pair<FileChannel, AutoCloseable>) : this(p.first, p.second)

    private class Track(val format: MediaFormat) {
        val mime: String = format.getString(MediaFormat.KEY_MIME) ?: ""
        val video = mime.startsWith("video/")
        val pcm = mime == MediaFormat.MIMETYPE_AUDIO_RAW
        val sampleRate = if (video) 0 else format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        val channels = if (video) 0 else format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        val timescale = if (video) VIDEO_TIMESCALE else sampleRate
        val chunkOffsets = LongList()
        val chunkSamples = IntList()  // samples per chunk (PCM: frames; else 1)
        val sizes = IntList()          // per sample (not PCM)
        val times = LongList()         // per sample start, track timescale (not PCM)
        var pcmFrames = 0L
        var firstPtsUs = Long.MIN_VALUE
    }

    private val tracks = ArrayList<Track>()
    private var rotation = 0
    private var location: Pair<Float, Float>? = null
    private var pos = 0L
    private var mdatAt = 0L
    private var started = false

    override fun setOrientationHint(degrees: Int) { rotation = ((degrees % 360) + 360) % 360 }
    override fun setLocation(latitude: Float, longitude: Float) { location = latitude to longitude }

    override fun addTrack(format: MediaFormat): Int {
        check(!started) { "addTrack after start" }
        val t = Track(format)
        require(t.mime == MIME_CFHD || t.mime == MediaFormat.MIMETYPE_AUDIO_AAC || t.pcm) {
            "MOV writer: unsupported track ${t.mime}"
        }
        tracks += t
        return tracks.size - 1
    }

    override fun start() {
        check(!started)
        started = true
        val head = Box()
        head.box("ftyp") { str("qt  "); u32(0x20050300); str("qt  ") }
        head.box("wide") {}
        write(ByteBuffer.wrap(head.bytes()))
        mdatAt = pos
        val m = Box(); m.u32(1); m.str("mdat"); m.u64(0)  // 64-bit size, patched in stop()
        write(ByteBuffer.wrap(m.bytes()))
    }

    override fun writeSampleData(track: Int, data: ByteBuffer, info: MediaCodec.BufferInfo) {
        check(started) { "writeSampleData before start" }
        val t = tracks[track]
        if (info.size <= 0) return
        val view = data.duplicate()
        view.limit(info.offset + info.size).position(info.offset)
        if (t.firstPtsUs == Long.MIN_VALUE) t.firstPtsUs = info.presentationTimeUs
        t.chunkOffsets.add(pos)
        if (t.pcm) {
            val frames = info.size / (2 * t.channels)
            t.chunkSamples.add(frames)
            t.pcmFrames += frames
        } else {
            t.chunkSamples.add(1)
            t.sizes.add(info.size)
            t.times.add(((info.presentationTimeUs - t.firstPtsUs) * t.timescale / 1e6).roundToLong())
        }
        write(view)
    }

    override fun stop() {
        if (!started) return
        val mdatSize = pos - mdatAt
        write(ByteBuffer.wrap(moov()))
        val sz = ByteBuffer.allocate(8).putLong(0, mdatSize)
        channel.write(sz, mdatAt + 8)
        channel.force(false)
        started = false
    }

    override fun release() {
        try { closeable?.close() } catch (_: Exception) {}
    }

    private fun write(b: ByteBuffer) {
        while (b.hasRemaining()) pos += channel.write(b, pos)
    }

    // ---- moov ----

    /** Per-sample durations (track timescale): deltas, the last repeats the one before (or one frame). */
    private fun durations(t: Track): LongArray {
        val n = t.times.size
        val d = LongArray(n)
        for (i in 0 until n - 1) d[i] = (t.times[i + 1] - t.times[i]).coerceAtLeast(1)
        if (n > 0) d[n - 1] = if (n > 1) d[n - 2] else if (t.video) VIDEO_TIMESCALE / 30L else 1024L
        if (!t.video) d.fill(1024L)  // AAC-LC: 1024 PCM frames per packet
        return d
    }

    private fun mediaDuration(t: Track): Long = if (t.pcm) t.pcmFrames else durations(t).sum()

    private fun moov(): ByteArray {
        val live = tracks.filter { it.chunkOffsets.size > 0 }
        val base = live.minOfOrNull { it.firstPtsUs } ?: 0L
        fun toMovie(v: Long, ts: Int) = v * MOVIE_TIMESCALE / ts
        val offsets = live.map { toMovie(it.firstPtsUs - base, 1_000_000) }
        val movieDur = live.indices.maxOfOrNull { offsets[it] + toMovie(mediaDuration(live[it]), live[it].timescale) } ?: 0L
        val x = Box()
        x.box("moov") {
            box("mvhd") {
                u32(0); u32(0); u32(0); u32(MOVIE_TIMESCALE); u32(movieDur.toInt())
                u32(0x10000); u16(0x100); repeat(10) { u8(0) }; matrix(0)
                repeat(6) { u32(0) }; u32(live.size + 1)
            }
            live.forEachIndexed { i, t -> trak(this, t, i + 1, offsets[i], toMovie(mediaDuration(t), t.timescale)) }
            location?.let { (lat, lon) ->
                box("udta") {
                    box("\u00a9xyz") {
                        val s = iso6709(lat, lon).toByteArray(Charsets.US_ASCII)
                        u16(s.size); u16(0x15c7); bytes(s)
                    }
                }
            }
        }
        return x.bytes()
    }

    private fun trak(x: Box, t: Track, id: Int, offsetMovie: Long, durMovie: Long) = x.box("trak") {
        val w = if (t.video) t.format.getInteger(MediaFormat.KEY_WIDTH) else 0
        val h = if (t.video) t.format.getInteger(MediaFormat.KEY_HEIGHT) else 0
        box("tkhd") {
            u32(0x3); u32(0); u32(0); u32(id); u32(0); u32((offsetMovie + durMovie).toInt())
            u32(0); u32(0); u16(0); u16(if (t.video) 0 else 1); u16(if (t.video) 0 else 0x100); u16(0)
            matrix(if (t.video) rotation else 0)
            u32(w shl 16); u32(h shl 16)  // coded size; the matrix turns it (as MediaMuxer)
        }
        box("edts") {
            box("elst") {
                u32(0)
                if (offsetMovie > 0) {
                    u32(2); u32(offsetMovie.toInt()); u32(-1); u32(0x10000)
                } else u32(1)
                u32(durMovie.toInt()); u32(0); u32(0x10000)
            }
        }
        box("mdia") {
            box("mdhd") { u32(0); u32(0); u32(0); u32(t.timescale); u32(mediaDuration(t).toInt()); u16(0x55c4); u16(0) }
            box("hdlr") {
                u32(0); str("mhlr"); str(if (t.video) "vide" else "soun"); u32(0); u32(0); u32(0)
                pascal(if (t.video) "VideoHandler" else "SoundHandler")
            }
            box("minf") {
                if (t.video) box("vmhd") { u32(1); u16(0x40); u16(0x8000); u16(0x8000); u16(0x8000) }
                else box("smhd") { u32(0); u16(0); u16(0) }
                box("hdlr") { u32(0); str("dhlr"); str("alis"); u32(0); u32(0); u32(0); pascal("DataHandler") }
                box("dinf") { box("dref") { u32(0); u32(1); box("alis") { u32(1) } } }
                box("stbl") {
                    box("stsd") { u32(0); u32(1); if (t.video) cfhdEntry(this, t, w, h) else audioEntry(this, t) }
                    box("stts") {
                        u32(0)
                        if (t.pcm) { u32(1); u32(t.pcmFrames.toInt()); u32(1) } else {
                            val d = durations(t)
                            val runs = ArrayList<LongArray>()
                            for (v in d) if (runs.isNotEmpty() && runs.last()[1] == v) runs.last()[0]++ else runs += longArrayOf(1, v)
                            u32(runs.size); for (r in runs) { u32(r[0].toInt()); u32(r[1].toInt()) }
                        }
                    }
                    box("stsc") {
                        u32(0)
                        val entries = ArrayList<IntArray>()
                        for (c in 0 until t.chunkSamples.size) {
                            val n = t.chunkSamples[c]
                            if (entries.isEmpty() || entries.last()[1] != n) entries += intArrayOf(c + 1, n)
                        }
                        u32(entries.size); for (e in entries) { u32(e[0]); u32(e[1]); u32(1) }
                    }
                    box("stsz") {
                        u32(0)
                        if (t.pcm) { u32(2 * t.channels); u32(t.pcmFrames.toInt()) }
                        else { u32(0); u32(t.sizes.size); for (i in 0 until t.sizes.size) u32(t.sizes[i]) }
                    }
                    box("co64") { u32(0); u32(t.chunkOffsets.size); for (i in 0 until t.chunkOffsets.size) u64(t.chunkOffsets[i]) }
                }
            }
        }
    }

    private fun cfhdEntry(x: Box, t: Track, w: Int, h: Int) = x.box("CFHD") {
        repeat(6) { u8(0) }; u16(1)            // reserved, data reference index
        u16(0); u16(0); u32(0)                  // version, revision, vendor
        u32(0); u32(0x200)                      // temporal, spatial quality
        u16(w); u16(h); u32(0x480000); u32(0x480000); u32(0); u16(1)
        val name = "CineForm".toByteArray(Charsets.US_ASCII)
        u8(name.size); bytes(name); repeat(31 - name.size) { u8(0) }
        u16(24); u16(0xffff)
        box("fiel") { u8(1); u8(0) }
        box("colr") {
            str("nclc")
            val std = if (t.format.containsKey(MediaFormat.KEY_COLOR_STANDARD)) t.format.getInteger(MediaFormat.KEY_COLOR_STANDARD) else 0
            val xfer = if (t.format.containsKey(MediaFormat.KEY_COLOR_TRANSFER)) t.format.getInteger(MediaFormat.KEY_COLOR_TRANSFER) else 0
            val bt2020 = std == MediaFormat.COLOR_STANDARD_BT2020
            u16(when (std) { MediaFormat.COLOR_STANDARD_BT709 -> 1; MediaFormat.COLOR_STANDARD_BT2020 -> 9; else -> 2 })
            u16(when (xfer) {
                MediaFormat.COLOR_TRANSFER_SDR_VIDEO -> 1
                MediaFormat.COLOR_TRANSFER_HLG -> 18
                MediaFormat.COLOR_TRANSFER_ST2084 -> 16
                else -> 2
            })
            u16(if (bt2020) 9 else 1)
        }
        box("pasp") { u32(1); u32(1) }
    }

    private fun audioEntry(x: Box, t: Track) = x.box(if (t.pcm) "sowt" else "mp4a") {
        repeat(6) { u8(0) }; u16(1)
        u16(0); u16(0); u32(0)                  // sound description version 0
        u16(t.channels); u16(16); u16(0); u16(0)
        u32(t.sampleRate shl 16)
        if (!t.pcm) {
            val csd = t.format.getByteBuffer("csd-0")?.let { b -> ByteArray(b.remaining()).also { b.duplicate().get(it) } }
                ?: byteArrayOf()
            box("esds") {
                u32(0)
                // ES_Descriptor > DecoderConfigDescriptor (AAC, audio) > DecoderSpecificInfo; SLConfig
                val dsi = descriptor(0x05, csd)
                val dcd = descriptor(0x04, byteArrayOf(0x40, 0x15, 0, 0, 0) + be32(0) + be32(0) + dsi)
                val sl = descriptor(0x06, byteArrayOf(0x02))
                bytes(descriptor(0x03, byteArrayOf(0, 1, 0) + dcd + sl))
            }
        }
    }

    private class Box {
        private val out = ByteArrayOutputStream()
        fun bytes(): ByteArray = out.toByteArray()
        fun u8(v: Int) = out.write(v and 0xff)
        fun u16(v: Int) { u8(v ushr 8); u8(v) }
        fun u32(v: Int) { u16(v ushr 16); u16(v) }
        fun u64(v: Long) { u32((v ushr 32).toInt()); u32(v.toInt()) }
        fun str(s: String) { for (c in s) u8(c.code) }
        fun bytes(b: ByteArray) = out.write(b)
        fun pascal(s: String) { u8(s.length); str(s) }
        fun box(type: String, body: Box.() -> Unit) {
            val inner = Box().apply(body).bytes()
            u32(inner.size + 8); str(type); bytes(inner)
        }
        /** Display matrix for a clockwise rotation (QuickTime 16.16 / 2.30). */
        fun matrix(deg: Int) {
            val (a, b, c, d) = when (deg) {
                90 -> listOf(0, 0x10000, -0x10000, 0)
                180 -> listOf(-0x10000, 0, 0, -0x10000)
                270 -> listOf(0, -0x10000, 0x10000, 0)
                else -> listOf(0x10000, 0, 0, 0x10000)
            }
            u32(a); u32(b); u32(0); u32(c); u32(d); u32(0); u32(0); u32(0); u32(0x40000000)
        }
    }

    private class LongList {
        private var a = LongArray(256)
        var size = 0; private set
        fun add(v: Long) { if (size == a.size) a = a.copyOf(size * 2); a[size++] = v }
        operator fun get(i: Int) = a[i]
    }

    private class IntList {
        private var a = IntArray(256)
        var size = 0; private set
        fun add(v: Int) { if (size == a.size) a = a.copyOf(size * 2); a[size++] = v }
        operator fun get(i: Int) = a[i]
    }

    companion object {
        const val MIME_CFHD = "video/cfhd"
        private const val VIDEO_TIMESCALE = 90000
        private const val MOVIE_TIMESCALE = 1000

        private fun be32(v: Int) = byteArrayOf((v ushr 24).toByte(), (v ushr 16).toByte(), (v ushr 8).toByte(), v.toByte())

        /** MPEG-4 descriptor: tag, 4-byte length (0x80 continuation), body. */
        private fun descriptor(tag: Int, body: ByteArray): ByteArray {
            val n = body.size
            return byteArrayOf(tag.toByte(), (0x80 or (n ushr 21 and 0x7f)).toByte(), (0x80 or (n ushr 14 and 0x7f)).toByte(),
                (0x80 or (n ushr 7 and 0x7f)).toByte(), (n and 0x7f).toByte()) + body
        }

        /** ISO 6709 point as QuickTime ©xyz: "+DD.DDDD+DDD.DDDD/". */
        internal fun iso6709(lat: Float, lon: Float): String =
            String.format(java.util.Locale.US, "%+08.4f%+09.4f/", lat, lon)
    }
}
