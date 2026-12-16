// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences
import android.hardware.camera2.CameraDevice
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
     * A preview result, counted by what the HAL returned (PhotonCamera Auto
     * semantics: under Auto no key is sent, so the returned mode tells whether
     * the HAL template itself runs OIS). Returns true when the verdict changed
     * (the caller should republish controls / the request).
     */
    fun onResult(requestedOn: Boolean, returnedMode: Int?): Boolean {
        if (verdict != Verdict.TRIAL) return false
        if (returnedMode == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) onResults++ else offResults++
        return when {
            offResults >= MAX_OFF_RESULTS -> refuse("HAL reported ${Camera2Names.oisModeName(returnedMode)} ($offResults results)")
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

/**
 * Capture-intent/template choice for hidden-OIS lenses. Those HALs re-centre
 * the OIS lens when the intent changes (tester 2026-12-05, Poco tele id 5:
 * visible jump and softer non-ZSL stills), so every request on such a lens —
 * repeating RAW, AF trigger, still — must carry the same PREVIEW intent; any
 * switch (ZSL→PREVIEW at the capture rebuild, PREVIEW→STILL_CAPTURE at the
 * still) lands the re-centring inside the exposure. Field logs 2026-12-13
 * (Motorola cam 5) still jumped with the intent unified, pointing at the
 * STILL_CAPTURE template's capture shot-type/OIS profile as the remaining
 * shape change, so stills on those lenses build from TEMPLATE_PREVIEW too
 * (every capture key is then set explicitly by the caller). Pure, unit-tested.
 */
/**
 * PhotonCamera's per-sensor OIS Mode (CaptureController.applyOisMode): Auto
 * sends no key and lets the HAL decide (the default), On/Off send the key
 * explicitly regardless of advertisement, Auto-tripod sends OFF on a tripod
 * else ON. [sendMode] returns null for "leave unset".
 */
enum class OisMode(val prefValue: String, val label: String) {
    AUTO("auto", "Auto"),
    ON("on", "On"),
    AUTO_TRIPOD("auto_tripod", "Auto (tripod)"),
    OFF("off", "Off");

    fun sendMode(tripodDetected: Boolean): Int? = when (this) {
        AUTO -> null
        ON -> CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
        OFF -> CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF
        AUTO_TRIPOD -> if (tripodDetected) CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF
            else CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
    }

    companion object {
        fun fromPref(value: String?): OisMode =
            entries.firstOrNull { it.prefValue == value } ?: AUTO
    }
}

internal object OisIntentPolicy {

    /** True when this lens is known to re-centre OIS on an intent switch. */
    fun recentres(oisMode: OisMode, oisAdvertised: Boolean, hiddenConfirmed: Boolean): Boolean =
        oisMode != OisMode.OFF && !oisAdvertised && hiddenConfirmed

    /** Intent for forward stills. */
    fun stillIntent(oisMode: OisMode, oisAdvertised: Boolean, hiddenConfirmed: Boolean): Int =
        if (recentres(oisMode, oisAdvertised, hiddenConfirmed))
            CameraMetadata.CONTROL_CAPTURE_INTENT_PREVIEW
        else CameraMetadata.CONTROL_CAPTURE_INTENT_STILL_CAPTURE

    /**
     * May a still/bracket switch AF to OFF + a frozen distance? Not on
     * re-centring lenses: ZSL frames (repeating requests, AF untouched) were
     * the only stills without the jump (moto cam 5, 2026-12-14/15), while every
     * forward mode froze AF OFF and jumped, and the 12-13 template/intent
     * unification did not help. The AF-mode switch re-drives the shared
     * AF/OIS actuator, so those lenses keep the preview's AF mode with
     * trigger IDLE (AUTO holds its lock; CONT_PICTURE holds when settled).
     */
    fun freezeStillFocus(recentres: Boolean): Boolean = !recentres

    /** Template for forward stills: preview pipeline on re-centring lenses, still template otherwise. */
    fun stillTemplate(recentres: Boolean): Int =
        if (recentres) CameraDevice.TEMPLATE_PREVIEW
        else CameraDevice.TEMPLATE_STILL_CAPTURE

    /** Intent for repeating RAW requests (app-operated ZSL ring; RAW output unaffected). */
    fun repeatingIntent(
        useRawZsl: Boolean,
        includeRaw: Boolean,
        profilePreviewIntent: Boolean,
        recentres: Boolean
    ): Int =
        if (useRawZsl && includeRaw && !profilePreviewIntent && !recentres)
            CameraMetadata.CONTROL_CAPTURE_INTENT_ZERO_SHUTTER_LAG
        else CameraMetadata.CONTROL_CAPTURE_INTENT_PREVIEW
}
