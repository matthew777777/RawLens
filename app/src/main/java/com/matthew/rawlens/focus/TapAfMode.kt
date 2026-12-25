// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.abs

/**
 * Which mode focuses a tap on this lens. Staying in continuous picture is smoother and tracks on from the spot, but some
 * cameras ignore the tapped region there and even answer "focused" (MT6878, 2026-12-22). So the first taps run both:
 * continuous first, then an AUTO scan, whose place counts. Pure; the count is kept per lens as one number.
 */
internal object TapAfMode {
    enum class Way { LEARN, CONTINUOUS, AUTO }

    /** Three taps where continuous went to AUTO's place decide for it, two wrong ones or eight without an answer against. */
    private const val FOLLOWS = 3
    private const val IGNORES = 2
    private const val TRIES = 8

    /** Kept as follows + 16 * ignores + 256 * tries. */
    fun way(count: Int): Way = when {
        count / 16 % 16 >= IGNORES -> Way.AUTO
        count % 16 >= FOLLOWS -> Way.CONTINUOUS
        count / 256 >= TRIES -> Way.AUTO
        else -> Way.LEARN
    }

    /** One tap more: where the lens stood [before], where continuous took it and where AUTO did, in dioptres. */
    fun learn(count: Int, before: Float?, continuous: Float?, auto: Float?): Int {
        if (way(count) != Way.LEARN) return count
        val next = count + 256
        if (before == null || continuous == null || auto == null) return next
        val same = maxOf(NOISE_D, 0.15f * maxOf(continuous, auto))
        return when {
            abs(continuous - auto) > same -> next + 16
            // Without a move both may just have stayed: no proof.
            abs(continuous - before) > same -> next + 1
            else -> next
        }
    }

    private const val NOISE_D = 0.25f
}
