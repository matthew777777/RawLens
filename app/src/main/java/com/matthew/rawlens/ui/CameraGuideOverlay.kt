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
            field = value
            invalidate()
        }
    /**
     * RAW Lite: the share of the sensor picture's width and height the take keeps, because the video chip limits both.
     * Drawn as frame lines in place of the [videoCrop] bars.
     */
    var recordedPart: Pair<Float, Float>? = null
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }
    var videoActive: Boolean = false
        set(value) {
            field = value
            invalidate()
        }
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
        invalidate()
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
        if (gridEnabled) drawGuide(canvas, if (framed) cropFrame else 1f)
        if (framed) drawCropFrame(canvas)
        if (videoActive) {
            drawVideoLetterbox(canvas)
            if (recording) drawTally(canvas)
        }
    }

    private fun drawGuide(canvas: Canvas, frame: Float = 1f) {
        val fullW = (width - contentEnd).coerceAtLeast(0f)
        val fullH = (height - contentBottom - contentTop).coerceAtLeast(0f)
        // With frame lines the grid divides the photo, not the whole view.
        val w = fullW / frame
        val h = fullH / frame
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
        canvas.translate((fullW - w) / 2f, contentTop + (fullH - h) / 2f)
        canvas.drawPath(guidePath, gridPaint)
        canvas.restore()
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
        val w = width - contentEnd
        val h = height - contentBottom
        recordedRect()?.let {
            val half = tallyPaint.strokeWidth / 2f
            canvas.drawRect(maxOf(it[0], 0f) + half, maxOf(it[1], contentTop) + half, minOf(it[2], w) - half, minOf(it[3], h) - half, tallyPaint)
            return
        }
        val bars = videoCrop?.ratio?.let {
            val frame = if (previewFrameWidth > 0 && previewFrameHeight > 0) VfAspectFit.fill(w.toInt().coerceAtLeast(1),
                (h - contentTop).toInt().coerceAtLeast(1), previewFrameWidth, previewFrameHeight, previewRotationDegrees)
            else intArrayOf(0, 0, w.toInt(), (h - contentTop).toInt())
            VideoLetterbox.compute(frame[2].toFloat(), frame[3].toFloat(), it.toFloat(), previewRotationDegrees)
                ?.let { b -> if (b.topBottom) 0f to frame[1] + b.bar else frame[0] + b.bar to 0f }
        } ?: (0f to 0f)
        val inset = tallyPaint.strokeWidth / 2f
        val x = bars.first.coerceAtLeast(0f) + inset
        val y = bars.second.coerceAtLeast(0f) + inset
        canvas.drawRect(x, contentTop + y, w - x, h - y, tallyPaint)
    }

    /** [recordedPart] in view pixels: left, top, right, bottom; edges can lie outside the view. */
    private fun recordedRect(): FloatArray? {
        val part = recordedPart ?: return null
        val w = (width - contentEnd).toInt()
        val h = (height - contentBottom - contentTop).toInt()
        if (w <= 0 || h <= 0) return null
        val frame = if (previewFrameWidth > 0 && previewFrameHeight > 0)
            VfAspectFit.fill(w, h, previewFrameWidth, previewFrameHeight, previewRotationDegrees) else intArrayOf(0, 0, w, h)
        return VideoLetterbox.part(frame, part.first, part.second, previewRotationDegrees).also { it[1] += contentTop; it[3] += contentTop }
    }

    private fun drawRecordedPart(canvas: Canvas, rect: FloatArray) {
        val right = width - contentEnd
        val bottom = height - contentBottom
        val l = rect[0].coerceIn(0f, right)
        val t = rect[1].coerceIn(contentTop, bottom)
        val r = rect[2].coerceIn(0f, right)
        val b = rect[3].coerceIn(contentTop, bottom)
        canvas.drawRect(0f, contentTop, right, t, letterboxPaint)
        canvas.drawRect(0f, b, right, bottom, letterboxPaint)
        canvas.drawRect(0f, t, l, b, letterboxPaint)
        canvas.drawRect(r, t, right, b, letterboxPaint)
        canvas.drawRect(l, t, r, b, letterboxEdgePaint)
    }

    /** Map the recorder's crop into the same aspect-fill frame used by the preview. */
    private fun drawVideoLetterbox(canvas: Canvas) {
        recordedRect()?.let { drawRecordedPart(canvas, it); return }
        val ratio = (videoCrop?.ratio ?: return).toFloat()
        val right = (width - contentEnd).coerceAtLeast(0f)
        val bottom = (height - contentBottom).coerceAtLeast(contentTop)
        if (right <= 0f || bottom <= contentTop) return
        val frame = if (previewFrameWidth > 0 && previewFrameHeight > 0) {
            VfAspectFit.fill(right.toInt().coerceAtLeast(1), (bottom - contentTop).toInt().coerceAtLeast(1),
                previewFrameWidth, previewFrameHeight, previewRotationDegrees)
        } else intArrayOf(0, 0, right.toInt(), (bottom - contentTop).toInt())
        val bars = VideoLetterbox.compute(frame[2].toFloat(), frame[3].toFloat(), ratio, previewRotationDegrees) ?: return
        if (bars.topBottom) {
            val first = contentTop + frame[1] + bars.bar
            val second = contentTop + frame[1] + frame[3] - bars.bar
            canvas.drawRect(0f, contentTop, right, first.coerceIn(contentTop, bottom), letterboxPaint)
            canvas.drawRect(0f, second.coerceIn(contentTop, bottom), right, bottom, letterboxPaint)
            if (first > contentTop && first < bottom) canvas.drawLine(0f, first, right, first, letterboxEdgePaint)
            if (second > contentTop && second < bottom) canvas.drawLine(0f, second, right, second, letterboxEdgePaint)
        } else {
            val first = frame[0] + bars.bar
            val second = frame[0] + frame[2] - bars.bar
            canvas.drawRect(0f, contentTop, first.coerceIn(0f, right), bottom, letterboxPaint)
            canvas.drawRect(second.coerceIn(0f, right), contentTop, right, bottom, letterboxPaint)
            if (first > 0f && first < right) canvas.drawLine(first, contentTop, first, bottom, letterboxEdgePaint)
            if (second > 0f && second < right) canvas.drawLine(second, contentTop, second, bottom, letterboxEdgePaint)
        }
    }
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
