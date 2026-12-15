// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PorterDuff
import android.graphics.PorterDuffColorFilter
import android.graphics.Rect
import android.graphics.RectF
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.AttributeSet
import android.view.PixelCopy
import android.view.SurfaceView
import android.view.View
import kotlin.math.roundToInt

/** Pure loupe placement math (unit-testable without Android types). */
internal object FocusPeakingLoupeGeometry {
    const val MAGNIFICATION = 4f

    data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
        val width: Float get() = right - left
        val height: Float get() = bottom - top
        fun centerX(): Float = (left + right) / 2f
    }

    data class Placing(val crop: Box, val destination: Box)

    /**
     * Tap target as a fraction of the tapped view (the metering overlay, in
     * the coordinates taps arrive in). Stored this way — not converted into
     * this overlay's pixels at tap time — so a tap that lands while the
     * peaking overlay is still GONE (first tap after launch, or after it
     * auto-hid) is not dropped or mapped through stale bounds: the fraction
     * is resolved against the live source rect on every refresh.
     */
    fun targetFraction(x: Float, y: Float, sourceWidth: Int, sourceHeight: Int): Pair<Float, Float>? {
        if (sourceWidth <= 0 || sourceHeight <= 0) return null
        return (x / sourceWidth).coerceIn(0f, 1f) to (y / sourceHeight).coerceIn(0f, 1f)
    }

    /** Crop centred on ([targetX], [targetY]) in [visible] coords (NaN = visible centre). */
    fun loupe(visible: Box, targetX: Float, targetY: Float, density: Float): Placing? {
        if (visible.width <= 0f || visible.height <= 0f || density <= 0f) return null
        val margin = 12f * density
        val size = minOf(144f * density, visible.width * 0.36f, visible.height * 0.36f)
        val cropSize = size / MAGNIFICATION
        if (cropSize < 2f) return null
        val x = if (targetX.isNaN()) visible.centerX() else targetX
        val y = if (targetY.isNaN()) (visible.top + visible.bottom) / 2f else targetY
        val left = (x - cropSize / 2).coerceIn(visible.left, visible.right - cropSize)
        val top = (y - cropSize / 2).coerceIn(visible.top, visible.bottom - cropSize)
        val crop = Box(left, top, left + cropSize, top + cropSize)
        val insetTop = visible.top + (visible.height - size) * 0.38f
        val nearInset = crop.bottom >= insetTop && crop.top <= insetTop + size
        // Park the loupe on the opposite edge from the sampled area so it
        // never covers the subject being focused.
        val right = if (nearInset && crop.centerX() > visible.centerX())
            visible.left + margin + size else visible.right - margin
        return Placing(crop, Box(right - size, insetTop, right, insetTop + size))
    }
}

/**
 * Focus highlights on the active preview with an optional grayscale loupe.
 * Touches go to the metering overlay. The tap/manual-focus policy owns visibility.
 */
class FocusPeakingOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {
    var peakingColor: FocusPeakingColor = FocusPeakingColor.GREEN
        set(value) {
            field = value
            maskPaint.colorFilter = PorterDuffColorFilter(value.argb, PorterDuff.Mode.SRC_IN)
            contentDescription = "Focus peaking ${value.label.lowercase()}"
            invalidate()
        }

    /**
     * Aspect-fill frame→view transform in view pixels: the cover rect in
     * this view's own coordinates (negative origin on the cropped axis).
     * Null = identity (the view spans the frame exactly).
     */
    var contentTransform: RectF? = null
        set(value) {
            if (field == value) return
            field = value
            clear()
        }

    internal var previewSource: (() -> SurfaceView?)? = null
    internal var magnifierEnabled = false
        set(value) {
            if (field == value) return
            field = value
            clearLoupe()
            if (value) scheduleKick(0)
        }

    /** True while the focus loupe is drawn over the preview. */
    internal val loupeShowing: Boolean get() = magnifierEnabled && loupeMask != null && isShown

    private val density = resources.displayMetrics.density
    private val handler = Handler(Looper.getMainLooper())
    private val overlayLocation = IntArray(2)
    private val sourceLocation = IntArray(2)
    private val inset = RectF()
    private val sampledArea = RectF()
    private val insetClip = Path()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG).apply {
        colorFilter = ColorMatrixColorFilter(ColorMatrix().apply { setSaturation(0f) })
    }
    // No bitmap filtering: a filtered upscale smears the 1 px mask into a faint glow.
    private val maskPaint = Paint().apply {
        colorFilter = PorterDuffColorFilter(peakingColor.argb, PorterDuff.Mode.SRC_IN)
    }
    private val uiPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var targetX = Float.NaN
    private var targetY = Float.NaN
    private var insetBitmap: Bitmap? = null
    private var spareBitmap: Bitmap? = null
    private var loupeMask: Bitmap? = null
    private var previewMask: Bitmap? = null
    private val previewBounds = RectF()
    private var currentSource: SurfaceView? = null
    private var copyPending = false
    private var copyGeneration = 0
    private var loupeGeneration = 0
    private val expirePreview = Runnable {
        previewMask = null
        invalidate()
    }
    private val expireLoupe = Runnable {
        loupeMask = null
        invalidate()
    }

    /**
     * [x]/[y] are in [source] coordinates (the metering overlay's, where taps
     * arrive). Only the fraction is kept (see [FocusPeakingLoupeGeometry]):
     * this overlay may be GONE at tap time, in which case its width/location
     * are unset or stale and the old tap-time conversion dropped the tap or
     * aimed the loupe at the frame centre.
     */
    internal fun setTarget(x: Float, y: Float, source: View) {
        val fraction = FocusPeakingLoupeGeometry.targetFraction(x, y, source.width, source.height)
            ?: return
        targetX = fraction.first
        targetY = fraction.second
        clearLoupe()
        scheduleKick(0)
    }

    internal fun resetTarget() {
        targetX = Float.NaN
        targetY = Float.NaN
        clear()
    }

    fun clear() {
        copyGeneration++
        removeCallbacks(expirePreview)
        removeCallbacks(kick)
        previewMask = null
        currentSource = null
        clearLoupe()
    }

    private fun clearLoupe() {
        loupeGeneration++
        removeCallbacks(expireLoupe)
        loupeMask = null
        invalidate()
    }

    /**
     * Completion-paced refresh: every finished copy schedules the next one
     * shortly after, instead of waiting for the next 80 ms poll slot (which
     * quantized the effective rate to poll-grid + copy latency and left the
     * previous mask — and its edges — on screen while the preview moved on).
     * The poll loop stays as a watchdog for stalls. [scheduleKick] de-dupes,
     * so the preview and loupe completions share one pending refresh.
     */
    private val kick = Runnable {
        if (isShown && !MergeGpuQuiet.active && !MergeGpuQuiet.light) update()
    }

    private fun scheduleKick(delayMs: Long) {
        removeCallbacks(kick)
        postDelayed(kick, delayMs)
    }

    private val pollPreview = object : Runnable {
        override fun run() {
            if (!isShown || windowVisibility != VISIBLE) return
            if (!MergeGpuQuiet.active && !MergeGpuQuiet.light) update()
            postDelayed(this, LiveScopes.FOCUS_PEAKING_INTERVAL_MS)
        }
    }

    override fun onVisibilityAggregated(isVisible: Boolean) {
        super.onVisibilityAggregated(isVisible)
        removeCallbacks(pollPreview)
        if (isVisible) post(pollPreview) else clear()
    }

    /** Source rect ∩ this overlay, in overlay coords; null when not copyable right now. */
    private fun visibleRect(source: SurfaceView): RectF? {
        if (width <= 0 || height <= 0 || source.width <= 0 || source.height <= 0) return null
        if (source.holder.surfaceFrame.isEmpty) return null
        getLocationInWindow(overlayLocation)
        source.getLocationInWindow(sourceLocation)
        val offsetX = sourceLocation[0] - overlayLocation[0]
        val offsetY = sourceLocation[1] - overlayLocation[1]
        val visible = RectF(offsetX.toFloat(), offsetY.toFloat(),
            (offsetX + source.width).toFloat(), (offsetY + source.height).toFloat())
        clipBounds?.let { if (!visible.intersect(RectF(it))) return null }
        if (!visible.intersect(0f, 0f, width.toFloat(), height.toFloat())) return null
        return visible
    }

    private fun rectsClose(a: RectF, b: RectF): Boolean =
        kotlin.math.abs(a.left - b.left) <= 1f && kotlin.math.abs(a.top - b.top) <= 1f &&
            kotlin.math.abs(a.right - b.right) <= 1f && kotlin.math.abs(a.bottom - b.bottom) <= 1f

    /** True when [captured] is still where the preview is drawn (not stale after a relayout). */
    private fun stillCurrent(source: SurfaceView, captured: RectF): Boolean {
        if (previewSource?.invoke() !== source) return false
        val now = visibleRect(source) ?: return false
        return rectsClose(now, captured)
    }

    private fun update() {
        if (!isShown || width <= 0 || height <= 0) return
        val source = previewSource?.invoke()
        if (source !== currentSource) {
            clear()
            currentSource = source
        }
        if (source == null) return
        // The loupe has its own copy in flight: never let a busy full-frame
        // copy starve it (that coupled both to the slower copy's cadence).
        if (copyPending && (!magnifierEnabled || loupePending)) return
        val surfaceFrame = source.holder.surfaceFrame
        if (source.width <= 0 || source.height <= 0 || surfaceFrame.isEmpty) return
        val visible = visibleRect(source) ?: return
        // visibleRect() refreshed the window locations the offsets derive from.
        val offsetX = sourceLocation[0] - overlayLocation[0]
        val offsetY = sourceLocation[1] - overlayLocation[1]

        val scaleX = surfaceFrame.width().toFloat() / source.width
        val scaleY = surfaceFrame.height().toFloat() / source.height
        fun surfaceRect(area: RectF) = Rect(
            ((area.left - offsetX) * scaleX).roundToInt().coerceIn(0, surfaceFrame.width()),
            ((area.top - offsetY) * scaleY).roundToInt().coerceIn(0, surfaceFrame.height()),
            ((area.right - offsetX) * scaleX).roundToInt().coerceIn(0, surfaceFrame.width()),
            ((area.bottom - offsetY) * scaleY).roundToInt().coerceIn(0, surfaceFrame.height())
        )

        if (!copyPending) {
            val sourceRect = surfaceRect(visible)
            if (!sourceRect.isEmpty) {
                val generation = copyGeneration
                copyPending = true
                val accepted = copyPreview(source, sourceRect, MAX_PREVIEW_EDGE) { image, mask ->
                    spareBitmap = image
                    copyPending = false
                    if (mask != null && generation == copyGeneration && isShown &&
                        stillCurrent(source, visible)) {
                        previewMask = mask
                        previewBounds.set(visible)
                        removeCallbacks(expirePreview)
                        postDelayed(expirePreview, MASK_TIMEOUT_MS)
                        invalidate()
                    }
                    scheduleKick(REFRESH_INTERVAL_MS)
                }
                if (!accepted) copyPending = false
            }
        }

        if (magnifierEnabled) requestLoupe(source, visible, offsetX.toFloat(), offsetY.toFloat(), ::surfaceRect)
    }

    private var loupePending = false
    private var spareLoupeBitmap: Bitmap? = null

    private fun requestLoupe(
        source: SurfaceView, visible: RectF, offsetX: Float, offsetY: Float,
        surfaceRect: (RectF) -> Rect
    ) {
        if (loupePending) return
        // Resolve the stored source fraction against the live source rect.
        val tx = if (targetX.isNaN()) Float.NaN else offsetX + targetX * source.width
        val ty = if (targetY.isNaN()) Float.NaN else offsetY + targetY * source.height
        val placing = FocusPeakingLoupeGeometry.loupe(
            FocusPeakingLoupeGeometry.Box(visible.left, visible.top, visible.right, visible.bottom),
            tx, ty, density
        ) ?: return
        val crop = RectF(placing.crop.left, placing.crop.top, placing.crop.right, placing.crop.bottom)
        val sourceRect = surfaceRect(crop)
        if (sourceRect.isEmpty) return
        val destination = RectF(
            placing.destination.left, placing.destination.top,
            placing.destination.right, placing.destination.bottom
        )
        val generation = loupeGeneration
        loupePending = true
        val accepted = copyPreview(source, sourceRect, MAX_LOUPE_EDGE, loupe = true) { image, mask ->
            loupePending = false
            if (mask != null && magnifierEnabled && generation == loupeGeneration &&
                isShown && stillCurrent(source, visible)) {
                spareLoupeBitmap = insetBitmap
                insetBitmap = image
                loupeMask = mask
                sampledArea.set(crop)
                inset.set(destination)
                removeCallbacks(expireLoupe)
                postDelayed(expireLoupe, MASK_TIMEOUT_MS)
                invalidate()
            } else {
                spareLoupeBitmap = image
            }
            scheduleKick(REFRESH_INTERVAL_MS)
        }
        if (!accepted) loupePending = false
    }

    private fun copyPreview(
        source: SurfaceView,
        rect: Rect,
        maxEdge: Int,
        loupe: Boolean = false,
        onResult: (Bitmap, Bitmap?) -> Unit
    ): Boolean {
        val scale = minOf(1f, maxEdge.toFloat() / maxOf(rect.width(), rect.height()))
        val width = (rect.width() * scale).roundToInt().coerceAtLeast(1)
        val height = (rect.height() * scale).roundToInt().coerceAtLeast(1)
        val spare = if (loupe) spareLoupeBitmap else spareBitmap
        val buffer = spare?.takeIf { it.width == width && it.height == height }
            ?: Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        return try {
            PixelCopy.request(source, rect, buffer, { result ->
                val mask = if (result == PixelCopy.SUCCESS) NativeFocusPeaking.displayMask(buffer) else null
                handler.post { onResult(buffer, mask) }
            }, peakingWorker)
            true
        } catch (_: IllegalArgumentException) {
            false
        }
    }

    init {
        contentDescription = "Focus peaking ${peakingColor.label.lowercase()}"
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (currentSource == null || previewSource?.invoke() !== currentSource) return
        previewMask?.let { canvas.drawBitmap(it, null, previewBounds, maskPaint) }
        drawInset(canvas)
    }

    private fun drawInset(canvas: Canvas) {
        val image = insetBitmap ?: return
        val mask = loupeMask ?: return
        uiPaint.color = Color.WHITE
        uiPaint.style = Paint.Style.STROKE
        uiPaint.strokeWidth = 1.5f * density
        canvas.drawRect(sampledArea, uiPaint)
        val radius = 8f * density
        insetClip.rewind()
        insetClip.addRoundRect(inset, radius, radius, Path.Direction.CW)
        val saved = canvas.save()
        canvas.clipPath(insetClip)
        canvas.drawBitmap(image, null, inset, bitmapPaint)
        canvas.drawBitmap(mask, null, inset, maskPaint)
        canvas.restoreToCount(saved)
        canvas.drawRoundRect(inset, radius, radius, uiPaint)
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        clear()
    }

    private companion object {
        const val MAX_PREVIEW_EDGE = 640
        const val MAX_LOUPE_EDGE = 144
        /** Delay after a copy completes before the next refresh (see [kick]). */
        const val REFRESH_INTERVAL_MS = 32L
        /**
         * How long a delivered mask may stay on screen. Kept near the
         * refresh cadence: a mask older than this trails the moving preview
         * as detached "old edges", so it expires instead of dragging.
         */
        const val MASK_TIMEOUT_MS = 200L

        val peakingWorker by lazy {
            val thread = HandlerThread("DisplayFocusPeaking").apply { start() }
            Handler(thread.looper)
        }
    }
}
