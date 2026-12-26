// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.HardwareBuffer
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.graphics.ImageFormat
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.WeakHashMap
import kotlin.math.log2
import kotlin.math.pow

/**
 * A sensor mode only the recorders use, without root (Qualcomm). The viewfinder and photos of the lens stay in the normal
 * mode. The RAW output is [width] x [height], only its first [rows] rows hold a picture: the middle of the full sensor area.
 */
internal data class SensorVideoMode(
    val width: Int, val height: Int, val rows: Int, val fps: Int, val mode: Int,
    /** Modes the phone may start in by itself; asking for [mode] in any other session crashes the camera service. */
    val partners: Set<Int>,
    val black: Int, val white: Int,
    val companionWidth: Int = 1920, val companionHeight: Int = 1080,
    /** The full sensor area; the picture is its middle. */
    val sensorWidth: Int = width, val sensorHeight: Int = height,
    /** The session and every request ask for [mode] at once, with the RAW stream alone: how the Galaxy S24 Ultra was measured. */
    val direct: Boolean = false,
    /** The camera is asked for twice the size each way, alone; the picture sits packed in the first quarter of that buffer ([PackedFrames]). */
    val packed: Boolean = false,
) {
    init { require(!packed || rows == height && !direct) { "A packed picture has all its rows and is not direct" } }
    init { require(rows in 4..height && rows % 4 == 0 && (sensorHeight - rows) % 4 == 0 && (sensorWidth - width) % 4 == 0) { "Bad rows $rows of $height" } }

    /** Columns and rows of the full sensor area before the first pixel of the picture. */
    val sensorLeft: Int get() = (sensorWidth - width) / 2
    val sensorTop: Int get() = (sensorHeight - rows) / 2

    companion object {
        private val bindings = Collections.synchronizedMap(WeakHashMap<CameraCharacteristics, SensorVideoMode>())
        /** Every reader of levels that is handed this recorder's own characteristics gets those of the mode. */
        fun bind(c: CameraCharacteristics, mode: SensorVideoMode) { bindings[c] = mode }
        fun of(c: CameraCharacteristics): SensorVideoMode? = bindings[c]

        /** Modes the phone did not enter: until the app restarts, their lenses record in the normal mode. */
        val refused: MutableSet<SensorVideoMode> = Collections.synchronizedSet(HashSet())
    }
}

/**
 * Exposure for a fixed frame rate. The Signature's own control went to 30 ms at 60 fps, so the sensor dropped to 33 fps
 * (RawLens Probe, 2026-12-24). This one starts from the brightness that control chose and holds it by reading the RAW frames.
 */
internal class SteadyExposure(private val target: Double, private val shutter: LongRange, private val iso: IntRange) {
    data class Pair(val nanos: Long, val iso: Int)

    /** The next pair for a frame of brightness [mean] taken with [taken]; the same pair when it is close enough. */
    fun next(taken: Pair, mean: Double, evOffset: Double, flickerNanos: Long): Pair {
        val off = log2(target / mean.coerceAtLeast(target / 256)) + evOffset
        val product = taken.nanos.toDouble() * taken.iso
        if (kotlin.math.abs(off) < DEADBAND_EV) return taken
        return split(product * 2.0.pow((off * 0.5).coerceIn(-1.0, 1.0)), flickerNanos)
    }

    /** Longest shutter that fits the frame and the light's flicker, then ISO. Bright scenes shorten the shutter below that. */
    fun split(product: Double, flickerNanos: Long): Pair {
        val whole = if (flickerNanos in 1..shutter.last) shutter.last / flickerNanos * flickerNanos else shutter.last
        val nanos = minOf(whole.toDouble(), product / iso.first).toLong().coerceIn(shutter)
        return Pair(nanos, (product / nanos).toInt().coerceIn(iso))
    }

    companion object {
        const val DEADBAND_EV = 0.12

        /** Mean signal of a sparse grid of whole CFA cells over the first [rows] rows, above [black]. */
        fun mean(source: ByteBuffer, rowStride: Int, width: Int, rows: Int, black: Int): Double {
            val b = source.duplicate().order(ByteOrder.nativeOrder())
            val from = b.position()
            var sum = 0.0
            var n = 0
            for (gy in 0 until GRID_H) for (gx in 0 until GRID_W) {
                val y = ((gy * 2 + 1) * rows / (GRID_H * 2)) and 1.inv()
                val x = ((gx * 2 + 1) * width / (GRID_W * 2)) and 1.inv()
                for (i in 0 until 4) {
                    val at = from + (y + i / 2) * rowStride + (x + i % 2) * 2
                    if (at + 2 > b.limit()) continue
                    sum += ((b.getShort(at).toInt() and 0xffff) - black).coerceAtLeast(0)
                    n++
                }
            }
            return if (n == 0) 0.0 else sum / n
        }

        private const val GRID_W = 48
        private const val GRID_H = 27
    }
}

/**
 * One take in a [SensorVideoMode]. Order as RawLens Probe measured it: a session for [SensorVideoMode.fps] with a video stream
 * beside the RAW one, frames in the partner mode, then the mode number on live requests. Camera thread only, except [close].
 * [refresh] sends the repeating request again; [failed] ends the take.
 */
internal class SensorVideoRun(val mode: SensorVideoMode, private val c: CameraCharacteristics,
                              private val refresh: () -> Unit, private val failed: (Exception) -> Unit) : AutoCloseable {
    private val drain = HandlerThread("SensorVideoDrain").apply { start() }
    /** Own thread: a video buffer handed back late costs the camera a frame. */
    val companion: ImageReader? = if (mode.direct || mode.packed) null else ImageReader.newInstance(mode.companionWidth, mode.companionHeight, ImageFormat.PRIVATE, 5,
        HardwareBuffer.USAGE_VIDEO_ENCODE).apply {
        setOnImageAvailableListener({ r -> while (true) (runCatching { r.acquireNextImage() }.getOrNull() ?: break).close() }, Handler(drain.looper))
    }
    private var packed: PackedFrames? = null
    /** What the camera fills in place of [reader]'s surface: that one, or the big buffer whose picture is copied into it. */
    fun cameraSurface(reader: ImageReader): Surface = if (!mode.packed) reader.surface else
        (packed ?: PackedFrames(mode.width, mode.height, reader.surface).also { packed = it }).surface

    private val framePeriod = 1_000_000_000L / mode.fps
    private val keys = VendorKeyProfile(listOf(VendorKeyEntry(VendorSensorModePolicy.CURRENT_MODE, VendorKeyType.INT, VendorKeyScope.REQUEST, "${mode.mode}")))
    @Volatile private var asked = mode.direct
    @Volatile private var ended = false
    private var modeKey: CaptureResult.Key<*>? = null
    /** Sensor time of the first frame known to be in the mode; earlier ones have other levels. */
    private var verifiedFrom = Long.MAX_VALUE
    private var waitingSince = 0L
    private var verifiedAt = 0L
    private var steady = false
    private var slowResults = 0
    private var mean = 0.0
    private var frames = 0
    private var own: SteadyExposure? = null
    private var ownPair: SteadyExposure.Pair? = null
    private var ownEv = 0
    private var requestEv = 0
    private var cameraMeters = true
    private var flicker = 0L

    /** Last on the builder of every request and of the session parameters. */
    fun applyRequest(b: CaptureRequest.Builder) {
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(mode.fps, mode.fps))
        cameraMeters = b.get(CaptureRequest.CONTROL_AE_MODE) != CaptureRequest.CONTROL_AE_MODE_OFF
        requestEv = b.get(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION) ?: 0
        if (!cameraMeters) { own = null; ownPair = null }
        ownPair?.let {
            b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, it.nanos)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, it.iso)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, framePeriod)
        }
        if (asked) VendorKeyApply.applyRequestKeys(b, keys, c, null) { Log.d(TAG, it) }
    }

    fun onResult(result: CaptureResult) {
        if (ended) return
        val now = SystemClock.elapsedRealtime()
        if (waitingSince == 0L) waitingSince = now
        val key = modeKey ?: SensorModeProbe.keysOf(result, c).firstOrNull { it.name == RESULT_MODE }?.also { modeKey = it }
        val running = key?.let { number(result.get(it)) }
        if (!asked) {
            // The partner check needs a mode number; without one the request could take the camera service down.
            if (running == mode.mode || running in mode.partners) {
                asked = true
                waitingSince = now
                Log.i(TAG, "phone started in mode $running, asking for ${mode.mode}")
                refresh()
            } else if (now - waitingSince > ASK_MS) refuse("the phone runs sensor mode $running")
            return
        }
        val at = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
        if (running != mode.mode) {
            verifiedFrom = Long.MAX_VALUE
            if (now - waitingSince > SWITCH_MS) refuse("the phone stayed in sensor mode $running")
            return
        }
        waitingSince = now
        if (verifiedFrom == Long.MAX_VALUE) {
            verifiedFrom = at
            if (verifiedAt == 0L) verifiedAt = now
            Log.i(TAG, "sensor mode ${mode.mode} runs")
        }
        meter(result)
    }

    private fun meter(result: CaptureResult) {
        val nanos = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return
        val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return
        val taken = SteadyExposure.Pair(nanos, iso)
        flicker = when (result.get(CaptureResult.STATISTICS_SCENE_FLICKER)) {
            CameraMetadata.STATISTICS_SCENE_FLICKER_50HZ -> 10_000_000L
            CameraMetadata.STATISTICS_SCENE_FLICKER_60HZ -> 8_333_333L
            else -> flicker
        }
        if (nanos <= framePeriod) steady = true
        val control = own
        if (control == null) {
            slowResults = if (cameraMeters && nanos > framePeriod) slowResults + 1 else 0
            if (slowResults < SLOW_RESULTS || mean <= 0.0) return
            val times = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            val isos = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE) ?: return
            val longest = framePeriod - VideoManualPolicy.FRAME_BLANKING_MARGIN_NS
            own = SteadyExposure(mean, minOf(times?.lower ?: 100_000L, longest)..longest, isos.lower..isos.upper).also {
                ownPair = it.split(nanos.toDouble() * iso, flicker)
            }
            ownEv = requestEv
            Log.i(TAG, "the phone exposes $nanos ns, too long for ${mode.fps} fps; own exposure from $ownPair")
            refresh()
            return
        }
        // Every request needs a few frames to arrive; judging sooner overshoots.
        if (frames < OWN_INTERVAL || mean <= 0.0) return
        frames = 0
        val step = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)?.toDouble() ?: 0.0
        val next = control.next(taken, mean, (requestEv - ownEv) * step, flicker)
        if (next != taken && next != ownPair) { ownPair = next; refresh() }
    }

    /** May this frame be recorded? Until the exposure fits the frame rate only for a moment, then in any case. */
    fun accepts(image: Image): Boolean {
        if (image.timestamp < verifiedFrom || image.width != mode.width || image.height != mode.height) return false
        if (frames++ % METER_EVERY == 0) image.planes[0].let { p ->
            mean = SteadyExposure.mean(p.buffer, p.rowStride, mode.width, mode.rows, mode.black)
        }
        return steady || SystemClock.elapsedRealtime() - verifiedAt > SETTLE_MS
    }

    /** No result at all (camera error after the mode request): called by the recorder's own timer. */
    fun checkAlive() { if (!ended && verifiedAt == 0L) refuse("no frame came in that mode") }

    private fun refuse(why: String) {
        ended = true
        SensorVideoMode.refused += mode
        Log.w(TAG, "sensor mode ${mode.mode} not used: $why")
        failed(IllegalStateException("The video mode of this lens did not start. Record again: the next takes use the normal mode"))
    }

    override fun close() {
        ended = true
        runCatching { companion?.setOnImageAvailableListener(null, null) }
        runCatching { companion?.close() }
        packed?.close()
        drain.quitSafely()
    }

    companion object {
        private const val TAG = "SensorVideo"
        private const val RESULT_MODE = "com.qti.sensorbps.mode_index"
        private const val ASK_MS = 1500L
        private const val SWITCH_MS = 2500L
        private const val SETTLE_MS = 1200L
        const val ALIVE_MS = 5000L
        private const val SLOW_RESULTS = 6
        private const val METER_EVERY = 4
        private const val OWN_INTERVAL = 12

        internal fun number(value: Any?): Int? = when (value) {
            is Number -> value.toInt()
            is IntArray -> value.firstOrNull()
            is LongArray -> value.firstOrNull()?.toInt()
            is ByteArray -> value.firstOrNull()?.toInt()
            else -> null
        }
    }
}
