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
import android.os.SystemClock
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
 * Age gate for display peaking masks (pure, unit-testable).
 *
 * A mask is computed from a preview copy that is already on screen, so it
 * reaches the display one copy + mask + draw later. While the camera turns,
 * the picture has moved on by then and the outline trails the subject
 * ("dragging" edges). The gate drops a mask once the gyro says the picture
 * moved further than the outline is wide, instead of drawing it misplaced.
 */
internal object FocusPeakingMotionGate {
    /** Display latency of a delivered mask: it is drawn on the next vsync. */
    const val DRAW_LATENCY_NANOS = 16_700_000L

    /** Image-centre drift (px) after [ageNanos] at [rateRadPerSec] for a focal of [focalPx]. */
    fun driftPx(rateRadPerSec: Float, ageNanos: Long, focalPx: Float): Float =
        rateRadPerSec * (ageNanos.coerceAtLeast(0L) / 1e9f) * focalPx

    /**
     * True when the mask no longer lines up with the picture. Unknown motion
     * (no gyro) or unknown focal keeps the mask: never hide peaking blind.
     */
    fun stale(rateRadPerSec: Float?, ageNanos: Long, focalPx: Float, tolerancePx: Float): Boolean {
        if (rateRadPerSec == null || !rateRadPerSec.isFinite() || focalPx <= 0f || tolerancePx <= 0f) return false
        return driftPx(rateRadPerSec, ageNanos, focalPx) > tolerancePx
    }

    /**
     * Tolerance from the mask geometry: the dilated outline is ~3 mask px
     * (core + halo); allow two of them in view px, i.e. the outline still
     * touches the edge it marks.
     */
    fun tolerancePx(viewWidth: Float, maskWidth: Int): Float =
        if (maskWidth <= 0 || viewWidth <= 0f) 0f else 2f * OUTLINE_MASK_PX * viewWidth / maskWidth

    private const val OUTLINE_MASK_PX = 3f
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
            maskPaint.color = value.argb
            maskPaint.colorFilter = PorterDuffColorFilter(value.argb, PorterDuff.Mode.SRC_IN)
            contentDescription = "Focus peaking ${value.label.lowercase()}"
            invalidate()
            scheduleKick(0)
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
    /** True while someone copies the viewfinder's picture and must not get the lines: this view draws them then. */
    internal var pictureIsCopied: (() -> Boolean)? = null

    /** Mean gyro rate (rad/s) over [from, to] elapsedRealtime nanos, or null. */
    internal var motionSource: ((Long, Long) -> Float?)? = null

    /** Active lens focal length / sensor width (0 = unknown); see [FocusPeakingMotionGate]. */
    internal var focalPerSensorWidth: (() -> Float)? = null
    internal var magnifierEnabled = false
        set(value) {
            if (field == value) return
            field = value
            clearLoupe()
            if (value) scheduleKick(0)
        }

    /** True while the focus loupe is drawn over the preview. */
    internal val loupeShowing: Boolean get() = magnifierEnabled && (loupeMask != null || surfaceLoupe) && isShown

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
    // Masks are ALPHA_8: drawn in the paint colour, tinted again by SRC_IN.
    private val maskPaint = Paint().apply {
        color = peakingColor.argb
        colorFilter = PorterDuffColorFilter(peakingColor.argb, PorterDuff.Mode.SRC_IN)
    }
    private val uiPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var targetX = Float.NaN
    private var targetY = Float.NaN
    /** View the target fraction belongs to (the metering overlay); resolved live. */
    private var targetView: View? = null
    private val targetLocation = IntArray(2)
    private var insetBitmap: Bitmap? = null
    private var spareBitmap: Bitmap? = null
    private var loupeMask: Bitmap? = null
    private var previewMask: Bitmap? = null
    /** Off-screen mask buffers the next result is written into (double-buffering). */
    private var spareMask: Bitmap? = null
    private var spareLoupeMask: Bitmap? = null
    private val previewBounds = RectF()
    private var currentSource: SurfaceView? = null
    /** The viewfinder draws the loupe itself; this view adds only the frames around it. */
    private var surfaceLoupe = false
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
     * aimed the loupe at the frame centre. The fraction is resolved against
     * [source]'s live window rect, not the preview surface's: the two only
     * coincide while the surface spans the metering overlay exactly.
     *
     * Retargeting keeps the loupe on screen. Every loupe result draws its own
     * sampled rect, so a result still in flight for the previous point stays
     * truthful; blanking and discarding it instead made the loupe vanish on
     * each tap and never update during a continuous drag.
     */
    internal fun setTarget(x: Float, y: Float, source: View) {
        val fraction = FocusPeakingLoupeGeometry.targetFraction(x, y, source.width, source.height)
            ?: return
        val moved = fraction.first != targetX || fraction.second != targetY
        targetX = fraction.first
        targetY = fraction.second
        targetView = source
        if (moved && !loupePending) scheduleKick(0)
    }

    internal fun resetTarget() {
        targetX = Float.NaN
        targetY = Float.NaN
        targetView = null
        clear()
    }

    fun clear() {
        copyGeneration++
        removeCallbacks(expirePreview)
        removeCallbacks(kick)
        previewMask = null
        (currentSource as? PeakingSurface)?.peaking = null
        currentSource = null
        clearLoupe()
        scheduleKick(0)
    }

    private fun clearLoupe() {
        loupeGeneration++
        removeCallbacks(expireLoupe)
        loupeMask = null
        surfaceLoupe = false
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
            else if (surfaceLoupe) clearLoupe()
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
            offsetX + source.width * source.scaleX, offsetY + source.height * source.scaleY)   // a zoomed view is drawn larger than its size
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
        if (source is PeakingSurface) {
            if (source.drawsPeaking && pictureIsCopied?.invoke() != true) return askSurface(source, source)
            source.peaking = null
            surfaceLoupe = false
        }
        // The loupe has its own copy in flight: never let a busy full-frame
        // copy starve it (that coupled both to the slower copy's cadence).
        if (copyPending && (!magnifierEnabled || loupePending)) return
        val surfaceFrame = source.holder.surfaceFrame
        if (source.width <= 0 || source.height <= 0 || surfaceFrame.isEmpty) return
        val visible = visibleRect(source) ?: return
        // visibleRect() refreshed the window locations the offsets derive from.
        val offsetX = sourceLocation[0] - overlayLocation[0]
        val offsetY = sourceLocation[1] - overlayLocation[1]

        val scaleX = surfaceFrame.width() / (source.width * source.scaleX)
        val scaleY = surfaceFrame.height() / (source.height * source.scaleY)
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
                val requestedNanos = SystemClock.elapsedRealtimeNanos()
                copyPending = true
                val accepted = copyPreview(source, sourceRect, MAX_PREVIEW_EDGE) { image, mask ->
                    spareBitmap = image
                    copyPending = false
                    if (mask != null && generation == copyGeneration && isShown &&
                        stillCurrent(source, visible)) {
                        if (maskOutrun(requestedNanos, visible.width(), mask.width)) {
                            // The picture moved past the outline width since this copy:
                            // drop it, and the older mask still on screen with it.
                            spareMask = mask
                            previewMask = null
                            removeCallbacks(expirePreview)
                            invalidate()
                        } else {
                            previewMask?.let { spareMask = it }
                            previewMask = mask
                            previewBounds.set(visible)
                            removeCallbacks(expirePreview)
                            postDelayed(expirePreview, MASK_TIMEOUT_MS)
                            invalidate()
                        }
                    } else if (mask != null) {
                        spareMask = mask
                    }
                    scheduleKick(REFRESH_INTERVAL_MS)
                }
                if (!accepted) copyPending = false
            }
        }

        if (magnifierEnabled) requestLoupe(source, visible, offsetX.toFloat(), offsetY.toFloat(), ::surfaceRect)
    }

    /** The viewfinder draws lines and loupe into its own picture, so neither trails behind it. */
    private fun askSurface(source: SurfaceView, surface: PeakingSurface) {
        val frame = source.holder.surfaceFrame
        val visible = visibleRect(source) ?: return
        val left = (sourceLocation[0] - overlayLocation[0]).toFloat()
        val top = (sourceLocation[1] - overlayLocation[1]).toFloat()
        val scaleX = frame.width() / (source.width * source.scaleX)
        val scaleY = frame.height() / (source.height * source.scaleY)
        val placing = if (magnifierEnabled) placeLoupe(source, visible, left, top) else null
        val loupe = placing?.let { (crop, at) ->
            val x = ((crop.left - left) * scaleX).roundToInt()
            val y = ((crop.top - top) * scaleY).roundToInt()
            val dx = ((at.left - left) * scaleX).roundToInt()
            val dy = ((at.top - top) * scaleY).roundToInt()
            PeakingRequest.Loupe(x, y, (crop.width * scaleX).roundToInt().coerceAtMost(frame.width() - x),
                (crop.height * scaleY).roundToInt().coerceAtMost(frame.height() - y), dx, dy,
                (at.width * scaleX).roundToInt().coerceAtMost(frame.width() - dx),
                (at.height * scaleY).roundToInt().coerceAtMost(frame.height() - dy), LOUPE_RADIUS_DP * density * scaleX)
        }?.takeIf { it.fits(frame.width(), frame.height()) }
        surface.peaking = PeakingRequest(peakingColor.argb and 0xffffff, loupe)
        val before = RectF(inset)
        val sampledBefore = RectF(sampledArea)
        val shownBefore = surfaceLoupe
        surfaceLoupe = loupe != null
        if (placing != null && loupe != null) {
            sampledArea.set(placing.crop.left, placing.crop.top, placing.crop.right, placing.crop.bottom)
            inset.set(placing.destination.left, placing.destination.top, placing.destination.right, placing.destination.bottom)
        }
        if (previewMask != null || loupeMask != null || shownBefore != surfaceLoupe || before != inset || sampledBefore != sampledArea) {
            previewMask = null
            loupeMask = null
            invalidate()
        }
    }

    /** [FocusPeakingMotionGate] for a copy requested at [requestedNanos]. */
    private fun maskOutrun(requestedNanos: Long, viewWidth: Float, maskWidth: Int): Boolean {
        val motion = motionSource ?: return false
        val now = SystemClock.elapsedRealtimeNanos()
        val rate = motion(requestedNanos, now)
        val cover = contentTransform
        val frameLong = if (cover != null) maxOf(cover.width(), cover.height())
            else maxOf(width, height).toFloat()
        val focalPx = (focalPerSensorWidth?.invoke() ?: 0f) * frameLong
        val age = now - requestedNanos + FocusPeakingMotionGate.DRAW_LATENCY_NANOS
        return FocusPeakingMotionGate.stale(rate, age, focalPx,
            FocusPeakingMotionGate.tolerancePx(viewWidth, maskWidth))
    }

    private var loupePending = false
    private var spareLoupeBitmap: Bitmap? = null

    private fun requestLoupe(
        source: SurfaceView, visible: RectF, offsetX: Float, offsetY: Float,
        surfaceRect: (RectF) -> Rect
    ) {
        if (loupePending) return
        val placing = placeLoupe(source, visible, offsetX, offsetY) ?: return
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
                loupeMask?.let { spareLoupeMask = it }
                loupeMask = mask
                sampledArea.set(crop)
                inset.set(destination)
                removeCallbacks(expireLoupe)
                postDelayed(expireLoupe, MASK_TIMEOUT_MS)
                invalidate()
            } else {
                spareLoupeBitmap = image
                if (mask != null) spareLoupeMask = mask
            }
            scheduleKick(REFRESH_INTERVAL_MS)
        }
        if (!accepted) loupePending = false
    }

    /** Where the loupe looks and where it is drawn, in this view's pixels. */
    private fun placeLoupe(source: SurfaceView, visible: RectF, offsetX: Float, offsetY: Float): FocusPeakingLoupeGeometry.Placing? {
        // Resolve the stored fraction against the tapped view's live rect
        // (falls back to the preview surface when none was given).
        var originX = offsetX
        var originY = offsetY
        var spanX = source.width.toFloat()
        var spanY = source.height.toFloat()
        targetView?.takeIf { it.width > 0 && it.height > 0 }?.let { tapped ->
            tapped.getLocationInWindow(targetLocation)
            originX = (targetLocation[0] - overlayLocation[0]).toFloat()
            originY = (targetLocation[1] - overlayLocation[1]).toFloat()
            spanX = tapped.width.toFloat()
            spanY = tapped.height.toFloat()
        }
        val tx = if (targetX.isNaN()) Float.NaN else originX + targetX * spanX
        val ty = if (targetY.isNaN()) Float.NaN else originY + targetY * spanY
        return FocusPeakingLoupeGeometry.loupe(
            FocusPeakingLoupeGeometry.Box(visible.left, visible.top, visible.right, visible.bottom),
            tx, ty, density
        )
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
        // Take the off-screen mask buffer now (main thread): the worker owns
        // it until the result comes back, so nothing draws it meanwhile.
        val reuseMask = if (loupe) spareLoupeMask.also { spareLoupeMask = null }
            else spareMask.also { spareMask = null }
        return try {
            PixelCopy.request(source, rect, buffer, { result ->
                val mask = if (result == PixelCopy.SUCCESS) NativeFocusPeaking.displayMask(buffer, reuseMask) else null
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
        val image = insetBitmap
        val mask = loupeMask
        if (!surfaceLoupe && (image == null || mask == null)) return
        uiPaint.color = Color.WHITE
        uiPaint.style = Paint.Style.STROKE
        uiPaint.strokeWidth = 1.5f * density
        canvas.drawRect(sampledArea, uiPaint)
        val radius = LOUPE_RADIUS_DP * density
        if (surfaceLoupe || image == null || mask == null) {
            canvas.drawRoundRect(inset, radius, radius, uiPaint)
            return
        }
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
        const val LOUPE_RADIUS_DP = 8f
        /**
         * Delay after a copy completes before the next refresh (see [kick]):
         * one vsync, so the mask just delivered is drawn before its old
         * buffer is rewritten and the next copy is as fresh as possible.
         */
        const val REFRESH_INTERVAL_MS = 16L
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
