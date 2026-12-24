// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.ceil
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Per-frame QP for our Vulkan APV encoder (intra-only, so every frame stands
 * alone). The preset QP is the best quality allowed ([minQp]); frames are
 * kept under [budgetBytes] (the preset's bits per pixel, the same rate as the
 * hardware APV path) by raising QP when the content needs more bits.
 *
 * Model: bytes ~ C * 2^(-qp / 6) (the quantiser step doubles every 6 QP).
 * Every finished frame gives an estimate of log2 C; the next frame's QP is the
 * smallest that keeps the predicted size under [TARGET] of the budget. Over
 * budget (or a jump in complexity) raises QP at once; QP comes down at most 1
 * per frame, so it does not oscillate on noisy scenes. Content under the
 * budget at [minQp] never changes QP: the old fixed-QP behaviour.
 *
 * Pace: with [frameMs] set, a take that loses frames or whose encodes take too
 * long (heat, a busy GPU) gets [PACE_UP] more QP as a trial: fewer bits are less
 * GPU work. The next [WINDOW] frames decide. Real time again: kept, and given
 * back slowly once there is room. Clearly better but not enough: one more step.
 * Otherwise the encoder is not what holds the take up (the demosaic shares the
 * GPU), so quality returns to the preset at once and stays there until the take
 * has run clean for a while.
 *
 * Thread-safe: the recorder's two encoder slots report frames concurrently.
 */
class ApvRateControl(
    val minQp: Int,
    val budgetBytes: Long,
    val maxQp: Int = MAX_QP,
    /** Time per frame the encoder has: frame interval x encodes in flight (ms); 0 = no pace control. */
    private val frameMs: Float = 0f,
) {
    private var qp = minQp          // from the frame size alone
    private var pace = 0            // extra QP to keep real time
    private var trial = false       // the last step up is still being judged
    private var before = Window(0f, 0f)  // the window that caused it
    private var paceOff = false     // lower quality did not help
    private var cleanWindows = 0
    private var skip = WINDOW       // frames still ignored: start-up, or just after a change
    private var frames = 0; private var sumMs = 0f; private var lost = 0
    private var lostSeen = -1

    /** Share of frames lost, and mean encode time / [frameMs]. */
    private class Window(val loss: Float, val load: Float) {
        val slow get() = loss > LOSS_HIGH || load > LOAD_HIGH
        fun clearlyBetterThan(o: Window) =
            if (o.loss > LOSS_HIGH) loss < o.loss * BETTER else load < o.load * BETTER_LOAD
    }
    private var log2C = Double.NaN  // smoothed log2 of the complexity C

    /** QP for the next frame. */
    @Synchronized fun nextQp(): Int = (qp + pace).coerceAtMost(maxQp)

    /** Extra QP now added to keep real time (log). */
    @get:Synchronized val paceQp: Int get() = pace

    /** A frame encoded at [usedQp] came out at [bytes] (sample size). */
    @Synchronized fun onFrame(usedQp: Int, bytes: Int) {
        if (bytes <= 0) return
        val c = log2(bytes.toDouble()) + usedQp / 6.0
        // attack at once, decay slowly (a single easy frame is not a trend)
        log2C = if (log2C.isNaN() || c > log2C) c else log2C + (c - log2C) * DECAY
        val wanted = ceil(6.0 * (log2C - log2(budgetBytes * TARGET))).toInt().coerceIn(minQp, maxQp)
        qp = if (wanted >= qp) wanted else max(wanted, qp - 1)
    }

    /**
     * One encode took [encodeMs], submit to finished sample; [lostTotal] =
     * frames the take has lost so far, for any reason.
     */
    @Synchronized fun onEncodeTime(encodeMs: Float, lostTotal: Int) {
        if (frameMs <= 0f) return
        val newLost = if (lostSeen < 0) 0 else (lostTotal - lostSeen).coerceAtLeast(0)
        lostSeen = lostTotal
        if (skip > 0) { skip -= 1 + newLost; return }
        frames++; sumMs += encodeMs; lost += newLost
        if (frames + lost < WINDOW) return
        val w = Window(lost.toFloat() / (frames + lost), sumMs / frames / frameMs)
        frames = 0; sumMs = 0f; lost = 0
        judge(w)
    }

    private fun judge(w: Window) {
        cleanWindows = if (w.slow) 0 else cleanWindows + 1
        when {
            paceOff -> if (cleanWindows >= CLEAN_WINDOWS) paceOff = false
            !w.slow -> {
                trial = false
                if (pace > 0 && w.load < LOAD_LOW) setPace(pace - 1)
            }
            pace >= MAX_PACE || (trial && !w.clearlyBetterThan(before)) -> {
                trial = false
                paceOff = true
                setPace(0)
            }
            else -> {
                trial = true
                before = w
                setPace(min(MAX_PACE, pace + PACE_UP))
            }
        }
    }

    private fun setPace(p: Int) {
        pace = p
        skip = SETTLE
    }

    companion object {
        /** RFC 9924 10-bit: QP 0 .. 51 + 6 * (10 - 8). */
        const val MAX_QP = 63
        /** Aim below the cap: a frame may be more complex than the last. */
        const val TARGET = 0.85
        const val DECAY = 0.2

        /** Most extra QP for pace: one and a third quantiser doublings. */
        const val MAX_PACE = 8
        const val PACE_UP = 4
        /** Frames (encoded + lost) one decision is based on. */
        const val WINDOW = 60
        /** Frames ignored after a change: those in flight still had the old QP. */
        const val SETTLE = 10
        /** More than this share of frames lost = not real time. */
        const val LOSS_HIGH = 0.05f
        /** A step helped when it cut the loss (or else the load) to this share. */
        const val BETTER = 0.6f
        const val BETTER_LOAD = 0.9f
        /** Windows in real time before pace may try again after giving up. */
        const val CLEAN_WINDOWS = 5
        const val LOAD_HIGH = 0.9f
        const val LOAD_LOW = 0.6f

        /** Bytes per frame for [bpp] bits per pixel at [width] x [height]. */
        fun budget(bpp: Double, width: Int, height: Int): Long = (bpp * width * height / 8.0).toLong()

        private fun log2(x: Double) = ln(x) / ln(2.0)
    }
}
