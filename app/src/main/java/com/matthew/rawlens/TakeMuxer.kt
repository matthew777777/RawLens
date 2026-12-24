// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.media.MediaCodec
import android.media.MediaFormat
import androidx.media3.muxer.MediaMuxerCompat
import java.nio.ByteBuffer

/**
 * The Encoded Video recorder's container writer: Media3 MP4 for HEVC / H.264 /
 * APV, [MovTakeMuxer] (QuickTime) for CineForm, which MP4 muxers do not carry.
 * Same call order as MediaMuxer: location / orientation, addTrack, start,
 * writeSampleData, stop, release. Single-threaded.
 */
internal interface TakeMuxer {
    fun setOrientationHint(degrees: Int)
    fun setLocation(latitude: Float, longitude: Float)
    fun addTrack(format: MediaFormat): Int
    fun start()
    fun writeSampleData(track: Int, data: ByteBuffer, info: MediaCodec.BufferInfo)
    fun stop()
    fun release()
}

internal class Media3TakeMuxer(private val m: MediaMuxerCompat) : TakeMuxer {
    override fun setOrientationHint(degrees: Int) = m.setOrientationHint(degrees)
    override fun setLocation(latitude: Float, longitude: Float) = m.setLocation(latitude, longitude)
    override fun addTrack(format: MediaFormat): Int = m.addTrack(format)
    override fun start() = m.start()
    override fun writeSampleData(track: Int, data: ByteBuffer, info: MediaCodec.BufferInfo) =
        m.writeSampleData(track, data, info)
    override fun stop() = m.stop()
    override fun release() = m.release()
}
