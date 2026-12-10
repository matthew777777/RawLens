// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Log

/**
 * Hidden OIS: some HALs (POCO X7 Pro / MediaTek and others) list only
 * LENS_OPTICAL_STABILIZATION_MODE_OFF on a lens that has OIS, so a plain
 * Camera2 app never asks for it.
 *
 * For a back camera that lists OFF but not ON, the first preview requests of a
 * session try OIS ON and read the result back:
 *  - the HAL reports ON for [CONFIRM_RESULTS] results, with no failed frames -> WORKS (kept, saved)
 *  - it reports OFF / nothing, frames fail, or the request is rejected -> REFUSED (saved, never retried)
 * A trial that never reaches a verdict [MAX_UNDECIDED_TRIALS] times (crash,
 * device error, camera closed mid-trial) counts as REFUSED.
 *
 * Verdicts are kept per device + camera id + build fingerprint, so an OTA retries.
 * Only a WORKS verdict counts as "OIS active" for blur limits; during the trial OIS
 * is requested but not trusted.
 *
 * Limit: a HAL that reports OFF while OIS runs, or echoes ON without moving the
 * lens, cannot be told apart from the result metadata alone.
 */
class HiddenOisProbe internal constructor(private val prefs: SharedPreferences) {
    constructor(context: Context) : this(context.getSharedPreferences(PREFS, Context.MODE_PRIVATE))

    enum class Verdict { NOT_HIDDEN, TRIAL, WORKS, REFUSED }

    private var cameraId: String? = null
    var verdict: Verdict = Verdict.NOT_HIDDEN
        private set
    private var onResults = 0
    private var offResults = 0
    private var failures = 0

    /** Call when a camera's characteristics become active. */
    fun bind(id: String?, chars: CameraCharacteristics?) = bind(id, isHiddenCandidate(chars))

    internal fun bind(id: String?, hiddenCandidate: Boolean) {
        cameraId = id
        onResults = 0
        offResults = 0
        failures = 0
        verdict = if (id == null || !hiddenCandidate) Verdict.NOT_HIDDEN else when (prefs.getString(key(id), null)) {
            WORKS -> Verdict.WORKS
            REFUSED -> Verdict.REFUSED
            else -> {
                val undecided = prefs.getInt(trialKey(id), 0)
                if (undecided >= MAX_UNDECIDED_TRIALS) {
                    save(id, REFUSED, "trial never finished $undecided times")
                    Verdict.REFUSED
                } else {
                    prefs.edit().putInt(trialKey(id), undecided + 1).apply()
                    Verdict.TRIAL
                }
            }
        }
        if (verdict != Verdict.NOT_HIDDEN) Log.i(TAG, "OIS_PROBE camera=$id verdict=$verdict")
    }

    /** OIS ON may be sent (trial or confirmed). */
    val requestable: Boolean get() = verdict == Verdict.TRIAL || verdict == Verdict.WORKS

    /** OIS ON is confirmed by the HAL. */
    val confirmed: Boolean get() = verdict == Verdict.WORKS

    /**
     * A preview result for a request that asked for OIS ON. Returns true when
     * the verdict changed (the caller should republish controls / the request).
     */
    fun onResult(requestedOn: Boolean, returnedMode: Int?): Boolean {
        if (verdict != Verdict.TRIAL || !requestedOn) return false
        if (returnedMode == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) onResults++ else offResults++
        return when {
            offResults >= MAX_OFF_RESULTS -> refuse("HAL reported ${Camera2Names.oisModeName(returnedMode)} for ON ($offResults results)")
            onResults >= CONFIRM_RESULTS -> {
                verdict = Verdict.WORKS
                cameraId?.let { save(it, WORKS, "HAL reported ON for $onResults results, off=$offResults failures=$failures") }
                true
            }
            else -> false
        }
    }

    /** A failed preview frame whose request asked for OIS ON. */
    fun onFailure(requestedOn: Boolean, reason: Int): Boolean {
        if (verdict != Verdict.TRIAL || !requestedOn) return false
        failures++
        // A failure before any ON result: the HAL may have no OIS driver and
        // fail (then stall) the whole pipeline (Redmi 15 5G camx: frame 0
        // result+buffer error, recovery reopened before 3 failures, so the
        // trial ran 3 sessions). Refuse at once, persisted.
        return if (failures >= MAX_FAILURES || onResults == 0)
            refuse("$failures failed frames (last reason $reason, on=$onResults)") else false
    }

    /** The HAL rejected the repeating request outright while the trial was on. */
    fun onRequestRejected(message: String?): Boolean =
        if (verdict == Verdict.TRIAL) refuse("request rejected: $message") else false

    private fun refuse(why: String): Boolean {
        verdict = Verdict.REFUSED
        cameraId?.let { save(it, REFUSED, why) }
        return true
    }

    private fun save(id: String, value: String, why: String) {
        prefs.edit().putString(key(id), value).remove(trialKey(id)).apply()
        Log.i(TAG, "OIS_PROBE camera=$id verdict=$value ($why)")
    }

    private fun key(id: String) = "v_${Build.DEVICE}_${id}_${(Build.FINGERPRINT ?: "").hashCode()}"
    private fun trialKey(id: String) = "t_${Build.DEVICE}_${id}_${(Build.FINGERPRINT ?: "").hashCode()}"

    companion object {
        private const val TAG = "RawLensCamera"
        private const val PREFS = "rawlens_hidden_ois"
        private const val WORKS = "works"
        private const val REFUSED = "refused"
        const val CONFIRM_RESULTS = 10
        const val MAX_OFF_RESULTS = 3
        const val MAX_FAILURES = 3
        const val MAX_UNDECIDED_TRIALS = 3

        /** Back camera whose HAL lists OIS OFF but not ON. */
        fun isHiddenCandidate(chars: CameraCharacteristics?): Boolean {
            if (chars == null) return false
            if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) return false
            val modes = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: return false
            return modes.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF) &&
                !modes.contains(CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON)
        }
    }
}
