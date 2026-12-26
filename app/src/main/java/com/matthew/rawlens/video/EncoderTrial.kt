// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.graphics.ImageFormat
import android.media.ImageWriter
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.Surface

/**
 * Sends a few test pictures through an encoder before a real take depends on it. Some encoders
 * accept the 10-bit setup and stop on the first picture (Snapdragon 8 Gen 1, 888 and 778G on
 * Samsung phones: "image conversion failed"), which used to cost the first recording.
 */
internal object EncoderTrial {
    const val FRAMES = 4
    private const val TIMEOUT_MS = 2_000L

    /** The two ways the processor hands 10-bit pictures over. Throws unless video comes out. */
    fun copied10Bit(name: String, colors: EncodedVideoProbe.Target, mode: EncodedVideoProbe.EncoderInputMode) {
        val codec = MediaCodec.createByCodecName(name)
        var surface: Surface? = null
        var writer: ImageWriter? = null
        try {
            if (mode == EncodedVideoProbe.EncoderInputMode.DIRECT_P010) {
                EncodedVideoProbe.configureRecording(codec, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUVP010)
                codec.start()
                val until = SystemClock.elapsedRealtime() + TIMEOUT_MS
                var sent = 0
                var got = 0
                while (got < FRAMES) {
                    check(SystemClock.elapsedRealtime() < until) { "only $got of $FRAMES test pictures came out" }
                    if (sent <= FRAMES) codec.dequeueInputBuffer(5_000).takeIf { it >= 0 }?.let { i ->
                        if (sent < FRAMES) {
                            val size = checkNotNull(codec.getInputBuffer(i)).capacity()
                            codec.queueInputBuffer(i, 0, size, sent * 1_000_000L / colors.fps, 0)
                        } else codec.queueInputBuffer(i, 0, 0, sent * 1_000_000L / colors.fps, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        sent++
                    }
                    got += drainOne(codec, 5_000)
                }
            } else {
                if (Build.VERSION.SDK_INT < 33) error("Needs Android 13+")
                EncodedVideoProbe.configureRecording(codec, colors, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                surface = codec.createInputSurface()
                writer = ImageWriter.Builder(surface).setImageFormat(ImageFormat.YCBCR_P010)
                    .setMaxImages(EncodedVideoProbe.WRITER_MAX_IMAGES).setUsage(EncodedVideoProbe.WRITER_P010_USAGE).build()
                codec.start()
                val w = writer
                pictures(codec, colors.fps) { ptsNs ->
                    val image = w.dequeueInputImage()
                    image.timestamp = ptsNs
                    w.queueInputImage(image)
                }
            }
        } finally {
            runCatching { writer?.close() }
            runCatching { codec.release() }
            runCatching { surface?.release() }
        }
    }

    /** Queues [FRAMES] pictures on a started encoder's input surface and waits for as many encoded ones. */
    fun pictures(codec: MediaCodec, fps: Int, queue: (ptsNs: Long) -> Unit) {
        repeat(FRAMES) { queue(it * 1_000_000_000L / fps) }
        codec.signalEndOfInputStream()
        val until = SystemClock.elapsedRealtime() + TIMEOUT_MS
        var got = 0
        while (got < FRAMES) {
            check(SystemClock.elapsedRealtime() < until) { "only $got of $FRAMES test pictures came out" }
            got += drainOne(codec, 20_000)
        }
    }

    private val info = ThreadLocal.withInitial { MediaCodec.BufferInfo() }

    /** 1 when an encoded picture came out, else 0; throws once the encoder has stopped. */
    private fun drainOne(codec: MediaCodec, waitUs: Long): Int {
        val b = info.get()!!
        val i = codec.dequeueOutputBuffer(b, waitUs)
        if (i < 0) return 0
        val video = b.size > 0 && b.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0
        codec.releaseOutputBuffer(i, false)
        return if (video) 1 else 0
    }
}

/** What this phone's encoders did with test pictures. Forgotten after a system update. */
internal object EncoderMemory {
    private const val TRYING = "trying"
    private const val OK = "ok"
    private const val FAILED = "failed"
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("encoded_video_quirks", Context.MODE_PRIVATE)
    private fun get(ctx: Context, key: String) = prefs(ctx).getString("trial_$key", null)
        ?.takeIf { it.endsWith("|" + Build.FINGERPRINT) }?.substringBefore('|')
    // commit: the note must be on disk before a driver can take the app down.
    private fun put(ctx: Context, key: String, state: String?) {
        prefs(ctx).edit().apply {
            if (state == null) remove("trial_$key") else putString("trial_$key", "$state|${Build.FINGERPRINT}")
        }.commit()
    }

    fun failed(ctx: Context, key: String) = get(ctx, key) == FAILED
    fun worked(ctx: Context, key: String) = get(ctx, key) == OK
    fun markFailed(ctx: Context, key: String) = put(ctx, key, FAILED)

    /**
     * Whether [e], thrown while waiting for the first encoded picture, is the encoder's doing. Not when
     * the take is being taken down ([draining] off), nor before any of its [frames] was developed:
     * a camera that refused its session once cost the direct hand-over for good.
     */
    fun encoderAtFault(e: Exception, draining: Boolean, frames: Int) =
        draining && (frames > 0 || e is MediaCodec.CodecException)

    /** The user wants the direct way tried again. */
    fun forgetDirectFailures(ctx: Context) = prefs(ctx).edit().apply {
        prefs(ctx).all.filter { it.key.startsWith("trial_${ZeroCopyPlan.KEY}") && it.value.toString().startsWith("$FAILED|") }
            .keys.forEach { remove(it) }
    }.apply()

    /** The user wants 10-bit tried again. */
    fun forgetCopyTrials(ctx: Context) = prefs(ctx).edit().apply {
        prefs(ctx).all.keys.filter { it.startsWith("trial_copy_") }.forEach { remove(it) }
    }.apply()

    /**
     * True once [trial] went through; only the first call runs it. A failure counts when it happens
     * twice in a row, a crash of the app at once. An encoder that is only busy is asked again next time.
     */
    fun proven(ctx: Context, key: String, trial: () -> Unit): Boolean {
        val known = get(ctx, key)
        if (known != null) return known == OK
        put(ctx, key, TRYING)
        val t0 = SystemClock.elapsedRealtime()
        var problem: Exception? = null
        for (attempt in 1..2) {
            problem = try { trial(); null } catch (e: Exception) { e }
            if (problem == null || busy(problem)) break
        }
        put(ctx, key, when { problem == null -> OK; busy(problem) -> null; else -> FAILED })
        Log.i("EncodedVideo", "encoder trial $key: ${problem?.let { it.message ?: it.javaClass.simpleName } ?: "ok"} " +
            "in ${SystemClock.elapsedRealtime() - t0} ms")
        return problem == null
    }

    private fun busy(e: Exception) = e is MediaCodec.CodecException && (e.isTransient ||
        e.errorCode == MediaCodec.CodecException.ERROR_INSUFFICIENT_RESOURCE ||
        e.errorCode == MediaCodec.CodecException.ERROR_RECLAIMED)
}
