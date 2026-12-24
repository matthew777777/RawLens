package com.matthew.rawlens

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Build
import android.util.Log

/**
 * Platform APV encoder discovery + a codec instance created while framing
 * (rawr's 17U fork prepares its APV encoder in Video mode so the press does
 * not drop frames). Our take size is resolved only at start, so the pool
 * holds the slow parts: the codec list query and the component allocation;
 * configure + start stay on the press.
 */
object ApvEncoderPool {
    private const val TAG = "ApvEncoderPool"
    const val QTI_APV = "c2.qti.apv.encoder"

    @Volatile private var cachedInfos: List<MediaCodecInfo>? = null
    private var spare: MediaCodec? = null
    private var spareName: String? = null

    /** Hardware APV encoders only, c2.qti.apv first. The software c2.android.apv is never used (~4 fps at 4K). */
    fun encoders(): List<MediaCodecInfo> {
        if (Build.VERSION.SDK_INT < 36) return emptyList()
        cachedInfos?.let { return it }
        val mime = MediaFormat.MIMETYPE_VIDEO_APV
        val list = runCatching {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
                .filter { it.isEncoder && isHardware(it) && it.supportedTypes.any { t -> t.equals(mime, true) } }
                .sortedBy { rank(it) }
        }.getOrDefault(emptyList())
        cachedInfos = list
        return list
    }

    private fun rank(i: MediaCodecInfo) = when {
        i.name == QTI_APV -> 0
        else -> 1
    }

    fun isHardware(i: MediaCodecInfo) = i.isHardwareAccelerated && !i.isSoftwareOnly

    /** True when this phone has a hardware APV encoder (the option is offered only then). */
    fun hasHardwareEncoder(): Boolean = encoders().any { isHardware(it) }

    /** Background: create the first hardware APV encoder instance now. */
    fun prewarm() {
        val info = encoders().firstOrNull { isHardware(it) } ?: return
        Thread({
            synchronized(this) {
                if (spare != null) return@Thread
                val t0 = System.nanoTime()
                spare = runCatching { MediaCodec.createByCodecName(info.name) }
                    .onFailure { Log.w(TAG, "prewarm ${info.name} failed: ${it.message}") }
                    .getOrNull()
                if (spare != null) {
                    spareName = info.name
                    Log.i(TAG, "prewarmed ${info.name} in ${(System.nanoTime() - t0) / 1_000_000} ms")
                }
            }
        }, "apv-prewarm").apply { isDaemon = true; start() }
    }

    /** The prepared instance of [name] (unconfigured), or a fresh one. */
    fun take(name: String): MediaCodec = synchronized(this) {
        val s = spare
        if (s != null && spareName == name) {
            spare = null; spareName = null
            Log.i(TAG, "prepared encoder reused: $name")
            return s
        }
        MediaCodec.createByCodecName(name)
    }

    /** Leaving Video mode: free the held component. */
    fun release() = synchronized(this) {
        runCatching { spare?.release() }
        spare = null; spareName = null
    }
}
