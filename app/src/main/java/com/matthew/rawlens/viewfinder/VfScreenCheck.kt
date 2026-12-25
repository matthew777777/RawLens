package com.matthew.rawlens

import java.nio.ByteBuffer

/**
 * Is the finished picture, about to be shown, black although the camera sees light? The Vulkan checks look at Vulkan's
 * own output; a driver can still lose it on the way to the screen without an error.
 */
internal object VfScreenCheck {
    /** Black pictures in a row before a route is given up. */
    const val STRIKES = 3
    /** Codes of 255 that still count as black. */
    private const val BLACK = 4
    /** The average, not the brightest sample: a hot pixel is no light. */
    private const val LIGHT = 0.02f

    /** Device tests only: these routes ("vulkan-zero", ...) draw black. */
    @Volatile var breakRoutes: Set<String> = emptySet()

    /** Light enough that every working route shows something. */
    fun telling(signal: VfInputSignal): Boolean = OnePassCheck.judgeAnything ||
        signal.white > signal.black && signal.mean - signal.black > (signal.white - signal.black) * LIGHT

    /** [rgba] is tightly packed RGBA8; looks at every fourth pixel both ways. */
    fun black(rgba: ByteBuffer, width: Int, height: Int): Boolean {
        for (y in 0 until height step 4) for (x in 0 until width step 4) {
            val at = (y * width + x) * 4
            for (c in 0..2) if ((rgba.get(at + c).toInt() and 255) > BLACK) return false
        }
        return true
    }
}
