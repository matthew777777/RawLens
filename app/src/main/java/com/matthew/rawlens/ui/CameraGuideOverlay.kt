// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View

/** Minimal viewfinder guides which stay independent from camera metering gestures. */
class CameraGuideOverlay @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    var gridEnabled = true
        set(value) {
            field = value
            invalidate()
        }

    var guide = CompositionGuide.THIRDS
        set(value) {
            field = value
            invalidate()
        }
    private val guidePath = Path()
    private var guidePathFor: CompositionGuide? = null
    private var guidePathWidth = 0f
    private var guidePathHeight = 0f

    private val density = resources.displayMetrics.density
    private var contentTop = 0f
    private var contentEnd = 0f
    private var contentBottom = 0f
    private val gridPaint = OverlayStyle.stroke(OverlayStyle.GRID, OverlayStyle.HAIRLINE_DP, density, shadow = false)
    private val letterboxPaint = Paint().apply { color = OverlayStyle.MASK }
    private val letterboxEdgePaint =
        OverlayStyle.stroke(OverlayStyle.STROKE_SECONDARY, OverlayStyle.HAIRLINE_DP, density, shadow = false)

    /**
     * RAW Video framing guides. When [videoActive] with a non-open [videoCrop],
     * centered letterbox bars are drawn over the full-frame preview (the
     * recorder crops in-encoder, so the session never reconfigures).
     */
    var videoCrop: VideoCrop? = null
        set(value) {
            if (field == value) return
            field = value
            recordedFrameChanged()
        }
    /**
     * RAW Lite: the share of the sensor picture's width and height the take keeps, because the video chip limits both.
     * Drawn as frame lines in place of the [videoCrop] bars.
     */
    var recordedPart: Pair<Float, Float>? = null
        set(value) {
            if (field == value) return
            field = value
            recordedFrameChanged()
        }
    var videoActive: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            recordedFrameChanged()
        }
    /** The recorded picture changed or moved in the view; the scope follows it. */
    var onRecordedFrameChanged: (() -> Unit)? = null

    private fun recordedFrameChanged() {
        invalidate()
        onRecordedFrameChanged?.invoke()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        onRecordedFrameChanged?.invoke()
    }

    /** What the take keeps, or null outside video. */
    fun recorded(): RecordedFrame? = if (videoActive) RecordedFrame(videoCrop?.ratio?.toFloat(), recordedPart) else null

    /** A take is running: the recorded frame gets a red outline. */
    var recording: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    /**
     * Crop mode frame lines: the photo is the centred 1/[cropFrame] of the view. The rest stays visible but dimmed,
     * so what is just outside the frame helps composing (rangefinder style). 1 = off.
     */
    var cropFrame: Float = 1f
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    /** Focal length printed inside the frame's top-left corner, e.g. "35mm". */
    var cropLabel: String? = null
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    private val cropMaskPaint = Paint().apply { color = 0x8C000000.toInt() }
    private val cropEdgePaint = OverlayStyle.stroke(OverlayStyle.STROKE_SECONDARY, OverlayStyle.HAIRLINE_DP, density)
    private val cropCornerPaint = OverlayStyle.stroke(OverlayStyle.STROKE, OverlayStyle.STROKE_DP, density)
    private val cropLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = OverlayStyle.STROKE
        textSize = 11f * density
        typeface = android.graphics.Typeface.create(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD)
        letterSpacing = 0.06f
        setShadowLayer(OverlayStyle.SHADOW_RADIUS_DP * density, 0f, 0.5f * density, OverlayStyle.SHADOW)
    }
    private val tallyPaint = OverlayStyle.stroke(context.getColor(R.color.record), 2f, density, shadow = false)
    private var previewFrameWidth = 0
    private var previewFrameHeight = 0
    private var previewRotationDegrees = 90

    /** Recorder crops sensor rows; their displayed axis follows the sensor mount, not the phone. */
    fun setPreviewFrame(frameWidth: Int, frameHeight: Int, rotationDegrees: Int) {
        if (previewFrameWidth == frameWidth && previewFrameHeight == frameHeight &&
            previewRotationDegrees == rotationDegrees) return
        previewFrameWidth = frameWidth
        previewFrameHeight = frameHeight
        previewRotationDegrees = rotationDegrees
        if (videoActive) recordedFrameChanged() else invalidate()
    }

    fun setContentInsets(top: Int, end: Int, bottom: Int) {
        contentTop = top.toFloat()
        contentEnd = end.toFloat()
        contentBottom = bottom.toFloat()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val framed = !videoActive && cropFrame > 1.001f
        if (gridEnabled) drawGuide(canvas, recordedFrame() ?: photoFrame(if (framed) cropFrame else 1f))
        if (framed) drawCropFrame(canvas)
        if (videoActive) {
            drawVideoLetterbox(canvas)
            if (recording) drawTally(canvas)
        }
    }

    /** The lines divide [frame] (left, top, right, bottom): the picture that is kept, not the whole view. */
    private fun drawGuide(canvas: Canvas, frame: FloatArray) {
        val w = frame[2] - frame[0]
        val h = frame[3] - frame[1]
        if (w <= 0f || h <= 0f) return
        if (guidePathFor != guide || guidePathWidth != w || guidePathHeight != h) {
            guidePath.rewind()
            for (line in guide.polylines(w, h)) {
                guidePath.moveTo(line[0], line[1])
                for (i in 2 until line.size step 2) guidePath.lineTo(line[i], line[i + 1])
            }
            guidePathFor = guide
            guidePathWidth = w
            guidePathHeight = h
        }
        canvas.save()
        canvas.translate(frame[0], frame[1])
        canvas.drawPath(guidePath, gridPaint)
        canvas.restore()
    }

    /** The photo inside the view: all of it, or the crop mode's frame lines. */
    private fun photoFrame(frame: Float): FloatArray {
        val fullW = (width - contentEnd).coerceAtLeast(0f)
        val fullH = (height - contentBottom - contentTop).coerceAtLeast(0f)
        val l = (fullW - fullW / frame) / 2f
        val t = contentTop + (fullH - fullH / frame) / 2f
        return floatArrayOf(l, t, l + fullW / frame, t + fullH / frame)
    }

    private fun drawCropFrame(canvas: Canvas) {
        val fullW = (width - contentEnd).coerceAtLeast(0f)
        val fullH = (height - contentBottom - contentTop).coerceAtLeast(0f)
        if (fullW <= 0f || fullH <= 0f) return
        val w = fullW / cropFrame
        val h = fullH / cropFrame
        val l = (fullW - w) / 2f
        val t = contentTop + (fullH - h) / 2f
        val r = l + w
        val b = t + h
        canvas.drawRect(0f, contentTop, fullW, t, cropMaskPaint)
        canvas.drawRect(0f, b, fullW, contentTop + fullH, cropMaskPaint)
        canvas.drawRect(0f, t, l, b, cropMaskPaint)
        canvas.drawRect(r, t, fullW, b, cropMaskPaint)
        canvas.drawRect(l, t, r, b, cropEdgePaint)
        val c = minOf(w, h) * 0.06f
        for ((x, dx) in listOf(l to c, r to -c)) for ((y, dy) in listOf(t to c, b to -c)) {
            canvas.drawLine(x, y, x + dx, y, cropCornerPaint)
            canvas.drawLine(x, y, x, y + dy, cropCornerPaint)
        }
        cropLabel?.let { canvas.drawText(it, l + 8f * density, t + 8f * density - cropLabelPaint.ascent(), cropLabelPaint) }
    }

    private fun drawTally(canvas: Canvas) {
        val frame = visibleRecordedFrame() ?: return
        val half = tallyPaint.strokeWidth / 2f
        canvas.drawRect(frame[0] + half, frame[1] + half, frame[2] - half, frame[3] - half, tallyPaint)
    }

    /** The recorded picture in view pixels: left, top, right, bottom; edges can lie outside the view. Null outside video. */
    private fun recordedFrame(): FloatArray? {
        if (!videoActive) return null
        val w = (width - contentEnd).toInt()
        val h = (height - contentBottom - contentTop).toInt()
        if (w <= 0 || h <= 0) return null
        val shown = previewFrameWidth > 0 && previewFrameHeight > 0
        val picture = if (shown) VfAspectFit.fill(w, h, previewFrameWidth, previewFrameHeight, previewRotationDegrees)
            else intArrayOf(0, 0, w, h)
        val turned = previewRotationDegrees % 180 != 0
        val across = if (turned) picture[3] else picture[2]
        val down = if (turned) picture[2] else picture[3]
        val part = RecordedFrame(videoCrop?.ratio?.toFloat(), recordedPart).share(across, down)
        return VideoLetterbox.part(picture, part.first, part.second, previewRotationDegrees)
            .also { it[1] += contentTop; it[3] += contentTop }
    }

    /** The picture the grid divides, ahead of any crop mode lines: left, top, right, bottom. */
    fun gridFrame(): FloatArray = recordedFrame() ?: photoFrame(1f)

    /** [recordedFrame] cut to what the view shows. */
    private fun visibleRecordedFrame(): FloatArray? = recordedFrame()?.let {
        val right = (width - contentEnd).coerceAtLeast(0f)
        val bottom = (height - contentBottom).coerceAtLeast(contentTop)
        floatArrayOf(it[0].coerceIn(0f, right), it[1].coerceIn(contentTop, bottom),
            it[2].coerceIn(0f, right), it[3].coerceIn(contentTop, bottom))
    }

    /** Dims what the take cuts off, with a line on every edge of the recorded picture that is in view. */
    private fun drawVideoLetterbox(canvas: Canvas) {
        if (recordedPart == null && videoCrop?.ratio == null) return
        val (l, t, r, b) = visibleRecordedFrame() ?: return
        val right = width - contentEnd
        val bottom = height - contentBottom
        canvas.drawRect(0f, contentTop, right, t, letterboxPaint)
        canvas.drawRect(0f, b, right, bottom, letterboxPaint)
        canvas.drawRect(0f, t, l, b, letterboxPaint)
        canvas.drawRect(r, t, right, b, letterboxPaint)
        if (t > contentTop) canvas.drawLine(l, t, r, t, letterboxEdgePaint)
        if (b < bottom) canvas.drawLine(l, b, r, b, letterboxEdgePaint)
        if (l > 0f) canvas.drawLine(l, t, l, b, letterboxEdgePaint)
        if (r < right) canvas.drawLine(r, t, r, b, letterboxEdgePaint)
    }
}

/** What a take keeps of the sensor picture: a [ratio] cut from its rows, or a fixed [part] of its width and height. */
data class RecordedFrame(val ratio: Float?, val part: Pair<Float, Float>?) {
    /** The kept share of a [width] x [height] sensor picture, always centred. */
    fun share(width: Int, height: Int): Pair<Float, Float> =
        part ?: (1f to (if (ratio == null) 1f else (width / ratio / height).coerceAtMost(1f)))
}

/** Sensor-to-preview crop geometry shared by RAW video and Encoded Video framing guides. */
object VideoLetterbox {
    /**
     * @param topBottom true for sensor mounts of 0/180 degrees; false for
     * 90/270 mounts, which map the sensor's cropped rows to the preview's sides.
     * @param bar bar thickness in px.
     */
    data class Bars(val topBottom: Boolean, val bar: Float)

    /** The centred [ofWidth] x [ofHeight] share of a sensor picture shown in [frame] (x, y, width, height). */
    fun part(frame: IntArray, ofWidth: Float, ofHeight: Float, rotationDegrees: Int): FloatArray {
        val turned = rotationDegrees % 180 != 0
        val w = frame[2] * (if (turned) ofHeight else ofWidth)
        val h = frame[3] * (if (turned) ofWidth else ofHeight)
        val l = frame[0] + (frame[2] - w) / 2f
        val t = frame[1] + (frame[3] - h) / 2f
        return floatArrayOf(l, t, l + w, t + h)
    }

    /**
     * Centered letterbox over a [viewW]x[viewH] full-frame preview for a crop
     * with sensor width/height [ratio] at [rotationDegrees] preview rotation.
     * This is sensor orientation, independent of how the phone is held. Null when the view is empty or
     * the crop covers the frame (no bars).
     */
    fun compute(viewW: Float, viewH: Float, ratio: Float, rotationDegrees: Int): Bars? {
        if (viewW <= 0f || viewH <= 0f || ratio <= 0f) return null
        val swappedAxes = when ((rotationDegrees % 360 + 360) % 360) {
            90, 270 -> true
            else -> false
        }
        return if (!swappedAxes) {
            val bar = (viewH - viewW / ratio) / 2f
            if (bar <= 0f) null else Bars(topBottom = true, bar = bar)
        } else {
            val bar = (viewW - viewH / ratio) / 2f
            if (bar <= 0f) null else Bars(topBottom = false, bar = bar)
        }
    }
}
