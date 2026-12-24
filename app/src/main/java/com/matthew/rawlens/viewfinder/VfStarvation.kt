package com.matthew.rawlens

/** When a viewfinder that shows nothing counts as failed. */
internal object VfStarvation {
    /**
     * True after [limitMs] with camera images arriving and none shown. The time before the first image belongs to
     * the camera: slow phones need about 2 s to open it, and the working viewfinder was given up on right then.
     */
    fun gaveUp(nowMs: Long, sinceMs: Long, firstOfferMs: Long, limitMs: Long): Boolean =
        firstOfferMs != 0L && nowMs - maxOf(sinceMs, firstOfferMs) > limitMs
}
