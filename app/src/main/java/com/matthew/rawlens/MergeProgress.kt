// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.exp
import kotlin.math.min

/**
 * How far the running HDR+ / LK-R / MFSR merge is, for the ring around the shutter.
 *
 * The merges only report their start and end, so the part in between is an estimate from how
 * long earlier merges with the same settings took ([expectedMs], fed by [learn]). It slows down
 * near the end and never closes by itself: only the "saved" message closes the ring. LK-R counts its
 * finished tiles ([tiles]); while it does, those drive the ring instead of the clock.
 * Merges run one after the other, so one state is enough.
 */
internal class MergeProgress(
    private val expectedMs: (key: String) -> Long?,
    private val learn: (key: String, ms: Long) -> Unit,
    private val tiles: () -> Float? = { null },
) {
    private enum class State { IDLE, RUNNING, SAVED, FAILED }
    private var state = State.IDLE
    private var label = ""
    private var key = ""
    private var jpegFollows = false
    private var expected = 1L
    private var startedAt = 0L
    private var endedAt = 0L
    private var endFraction = 0f
    /** Ring position at the first tile report; negative = none yet. */
    private var tilesFrom = -1f
    private var tilesEndedAt = 0L
    private var shown = 0f

    /** Reads one status message. True for a merge start, which the ring shows and the pill need not. */
    fun onStatus(message: String, now: Long, jpeg: Boolean, settingsKey: String): Boolean {
        val up = message.trim().uppercase()
        val found = LABELS.firstOrNull { up.startsWith("${it.uppercase()} ") } ?: return false
        val rest = up.substring(found.length + 1)
        when {
            rest == "MERGING" || rest.startsWith("MERGING ") -> {
                label = found
                key = "$found|$settingsKey${rest.removePrefix("MERGING")}"   // full-size bursts take far longer
                jpegFollows = jpeg
                expected = (expectedMs(key) ?: DEFAULT_MS.getValue(found)).coerceAtLeast(300L)
                startedAt = now
                tilesFrom = -1f
                tilesEndedAt = 0L
                shown = 0f
                state = State.RUNNING
                return true
            }
            state != State.RUNNING || found != label -> Unit
            rest.startsWith("ERROR") -> end(State.FAILED, now)
            // With JPEG + DNG the DNG is saved first, while the JPEG is still being made.
            rest == "DNG SAVED" && jpegFollows -> Unit
            rest.startsWith("MERGED") || rest.startsWith("DNG SAVED") -> {
                val took = now - startedAt
                val before = expectedMs(key)
                learn(key, if (before == null) took else (before + took) / 2)
                end(State.SAVED, now)
            }
        }
        return false
    }

    /** No merge is left, whatever messages were lost (they are dropped when the camera restarts). */
    fun onNoneLeft(now: Long) {
        if (state == State.RUNNING) end(State.SAVED, now)
    }

    private fun end(how: State, now: Long) {
        endFraction = fraction(now)
        endedAt = now
        state = how
    }

    /** Filled part of the ring, 0..1. */
    fun fraction(now: Long): Float = when (state) {
        State.IDLE -> 0f
        State.RUNNING -> {
            val done = tiles()
            val next = when {
                done != null -> {
                    if (tilesFrom < 0f) tilesFrom = maxOf(shown, estimate(now)).coerceAtMost(TILES_FROM_MAX)
                    tilesEndedAt = now
                    tilesFrom + (KNEE - tilesFrom) * done
                }
                // Develop and save follow the last tile; their time is not counted, so it creeps on.
                tilesFrom >= 0f -> creep((now - tilesEndedAt).toFloat() / expected)
                else -> estimate(now)
            }
            shown = maxOf(shown, next)   // never backwards, also when the clock was ahead of the tiles
            shown
        }
        State.SAVED -> endFraction + (1f - endFraction) * min(1f, (now - endedAt) / CLOSE_MS)
        State.FAILED -> endFraction
    }

    private fun estimate(now: Long): Float {
        val x = (now - startedAt).coerceAtLeast(0L).toFloat() / expected
        return if (x <= KNEE) x else creep(x - KNEE)
    }

    private fun creep(past: Float) = KNEE + (LIMIT - KNEE) * (1f - exp(-past.coerceAtLeast(0f) / 0.4f))

    /** 1 while running; fades out after the end. */
    fun alpha(now: Long): Float = when (state) {
        State.IDLE -> 0f
        State.RUNNING -> if (now - startedAt > GIVE_UP_MS + 6 * expected && tiles() == null) 0f else 1f
        State.SAVED -> 1f - ((now - endedAt - CLOSE_MS - HOLD_MS) / FADE_MS).coerceIn(0f, 1f)
        State.FAILED -> 1f - ((now - endedAt) / FADE_MS).coerceIn(0f, 1f)
    }

    val ending: Boolean get() = state == State.SAVED || state == State.FAILED

    companion object {
        private val LABELS = listOf("HDR+", MfsrSettings.LKR_SHORT_NAME, MfsrSettings.SHORT_NAME)
        /** Only for the first merge with new settings; after that the phone's own time counts. */
        private val DEFAULT_MS = mapOf("HDR+" to 4_000L, MfsrSettings.LKR_SHORT_NAME to 14_000L, MfsrSettings.SHORT_NAME to 12_000L)
        private const val KNEE = 0.85f
        private const val LIMIT = 0.97f
        /** Alignment before the first tile takes less than this part, even when the clock ran ahead. */
        private const val TILES_FROM_MAX = 0.5f
        private const val CLOSE_MS = 250f
        private const val HOLD_MS = 200f
        private const val FADE_MS = 350f
        private const val GIVE_UP_MS = 60_000L
    }
}
