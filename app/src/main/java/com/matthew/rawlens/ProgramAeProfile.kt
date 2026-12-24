// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import kotlin.math.pow

/** Single-axis lock for PROGRAM custom AE. Slider sets the balance; locks fix one axis. */
enum class ProgramLockMode {
    NONE,
    ISO_LOCK,
    SHUTTER_LOCK;

    companion object {
        fun fromName(name: String?): ProgramLockMode =
            values().firstOrNull { it.name == name } ?: NONE
    }
}

/** RAW metering statistic for PROGRAM custom AE. Center-weighted mirrors the AE regions. */
enum class ProgramMetering {
    CENTER_WEIGHTED,
    AVERAGE,
    SPOT,
    HIGHLIGHT_WEIGHTED;

    companion object {
        fun fromName(name: String?): ProgramMetering =
            values().firstOrNull { it.name == name }
                // v2 stored MEDIAN, which became AVERAGE.
                ?: (if (name == "MEDIAN") AVERAGE else CENTER_WEIGHTED)
    }
}

/** Scene-relative tuning, persisted per lens. Adaptive curves are initial, uncalibrated values. */
enum class ProgramBrightnessTuning(val label: String) {
    FIXED("Fixed"), NATURAL("Natural"), HIGHLIGHTS("Protect highlights");

    companion object {
        fun fromName(name: String?): ProgramBrightnessTuning =
            values().firstOrNull { it.name == name } ?: NATURAL
    }
}

/**
 * Per-lens PROGRAM AE profile.
 *
 * Custom AE engine: RAW brightness sets sensor exposure directly (ISO + shutter),
 * not digital gain. [balance] 0..1 maps to the internal 0.25x..4x multiplier
 * (0 = ISO priority / lower gain, 0.5 = balanced, 1 = shutter priority / faster shutter).
 * Zero bounds mean "sensor bound" (or auto-safe handheld for [shutterMaxNanos]).
 * [evBias] trims the mid-gray target up/down; default is neutral (0.0 EV).
 */
data class ProgramAeProfile(
    val balance: Float = 0f,
    val isoMin: Int = 0,
    val isoMax: Int = 0,
    val shutterMinNanos: Long = 0L,
    val shutterMaxNanos: Long = 0L,
    val useAutoSafeShutter: Boolean = true,
    val lockMode: ProgramLockMode = ProgramLockMode.NONE,
    val lockedIso: Int = 0,
    val lockedShutterNanos: Long = 0L,
    val evBias: Float = 0f,
    val metering: ProgramMetering = ProgramMetering.CENTER_WEIGHTED,
    val brightnessTuning: ProgramBrightnessTuning = ProgramBrightnessTuning.NATURAL,
    val darkTarget: Double = 0.06,
    val dimTarget: Double = 0.10,
    val normalTarget: Double = 0.16,
    val brightTarget: Double = 0.18,
    /** Digital gain allowed past the highest real ISO and shutter (EV, rawr default +2). */
    val digitalGainEv: Float = 0f,
    /** Shutter, ISO and highlight headroom from measured noise, motion and merge length ([ExposureQuality]). */
    val smartExposure: Boolean = true
) {
    internal fun forShutterPriority(shutterNanos: Long): ProgramAeProfile = copy(
        shutterMinNanos = shutterNanos,
        shutterMaxNanos = shutterNanos,
        lockMode = ProgramLockMode.SHUTTER_LOCK,
        lockedShutterNanos = shutterNanos,
        digitalGainEv = 0f
    )

    fun validated(): ProgramAeProfile {
        require(listOf(darkTarget, dimTarget, normalTarget, brightTarget).all { it.isFinite() && it in 0.01..0.50 }) { "Brightness targets must be between 1% and 50%" }
        require(balance.isFinite()) { "Balance must be finite" }
        require(evBias.isFinite()) { "EV bias must be finite" }
        if (isoMin > 0 && isoMax > 0) require(isoMin <= isoMax) { "ISO min must be <= max" }
        if (shutterMinNanos > 0L && shutterMaxNanos > 0L) {
            require(shutterMinNanos <= shutterMaxNanos) { "Shutter min must be <= max" }
        }
        return copy(
            balance = balance.coerceIn(0f, 1f),
            evBias = evBias.coerceIn(MIN_EV_BIAS, MAX_EV_BIAS),
            digitalGainEv = if (digitalGainEv.isFinite()) digitalGainEv.coerceIn(0f, MAX_DIGITAL_GAIN_EV) else 0f
        )
    }

    fun toJson(): String = buildString {
        append("{")
        append("\"balance\":").append(balance).append(",")
        append("\"isoMin\":").append(isoMin).append(",")
        append("\"isoMax\":").append(isoMax).append(",")
        append("\"shutterMinNanos\":").append(shutterMinNanos).append(",")
        append("\"shutterMaxNanos\":").append(shutterMaxNanos).append(",")
        append("\"useAutoSafeShutter\":").append(useAutoSafeShutter).append(",")
        append("\"lockMode\":\"").append(lockMode.name).append("\",")
        append("\"lockedIso\":").append(lockedIso).append(",")
        append("\"lockedShutterNanos\":").append(lockedShutterNanos).append(",")
        append("\"evBias\":").append(evBias).append(",")
        append("\"metering\":\"").append(metering.name).append("\"")
        append(",\"brightnessTuning\":\"").append(brightnessTuning.name).append("\"")
        append(",\"darkTarget\":").append(darkTarget)
        append(",\"dimTarget\":").append(dimTarget)
        append(",\"normalTarget\":").append(normalTarget)
        append(",\"brightTarget\":").append(brightTarget)
        append(",\"digitalGainEv\":").append(digitalGainEv)
        append(",\"smartExposure\":").append(smartExposure)
        append("}")
    }

    companion object {
        const val MIN_EV_BIAS = -1f
        const val MAX_EV_BIAS = 2f
        /** rawr "Maximum": whatever the scene still lacks becomes gain. */
        const val MAX_DIGITAL_GAIN_EV = 16f

        /** UI slider 0..1 to internal 0.25x..4x multiplier (log-symmetric around 0.5 = 1x). */
        fun balanceToMultiplier(balance: Float): Float {
            val b = balance.coerceIn(0f, 1f)
            // 0 -> 0.25x, 0.5 -> 1x, 1 -> 4x  (2 ^ ((b-0.5)*4))
            return 2.0.pow(((b - 0.5f) * 4f).toDouble()).toFloat()
                .coerceIn(0.25f, 4f)
        }

        fun multiplierToBalance(multiplier: Float): Float {
            val m = multiplier.coerceIn(0.25f, 4f)
            val log = kotlin.math.ln(m.toDouble()) / kotlin.math.ln(2.0)
            return ((log / 4.0) + 0.5).toFloat().coerceIn(0f, 1f)
        }

        fun fromJson(json: String?): ProgramAeProfile {
            if (json.isNullOrBlank()) return ProgramAeProfile()
            return runCatching {
                fun number(key: String): String? =
                    Regex("\"$key\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)")
                        .find(json)?.groupValues?.getOrNull(1)
                fun text(key: String): String? =
                    Regex("\"$key\"\\s*:\\s*\"([^\"]*)\"")
                        .find(json)?.groupValues?.getOrNull(1)
                fun flag(key: String, default: Boolean): Boolean =
                    Regex("\"$key\"\\s*:\\s*(true|false)")
                        .find(json)?.groupValues?.getOrNull(1)?.toBoolean() ?: default
                ProgramAeProfile(
                    balance = number("balance")?.toFloatOrNull() ?: 0f,
                    isoMin = number("isoMin")?.toDoubleOrNull()?.toInt() ?: 0,
                    isoMax = number("isoMax")?.toDoubleOrNull()?.toInt() ?: 0,
                    shutterMinNanos = number("shutterMinNanos")?.toDoubleOrNull()?.toLong() ?: 0L,
                    shutterMaxNanos = number("shutterMaxNanos")?.toDoubleOrNull()?.toLong() ?: 0L,
                    useAutoSafeShutter = flag("useAutoSafeShutter", true),
                    lockMode = ProgramLockMode.fromName(text("lockMode")),
                    lockedIso = number("lockedIso")?.toDoubleOrNull()?.toInt() ?: 0,
                    lockedShutterNanos = number("lockedShutterNanos")?.toDoubleOrNull()?.toLong() ?: 0L,
                    evBias = number("evBias")?.toFloatOrNull() ?: 0f,
                    metering = ProgramMetering.fromName(text("metering")),
                    brightnessTuning = ProgramBrightnessTuning.fromName(text("brightnessTuning")),
                    darkTarget = number("darkTarget")?.toDoubleOrNull() ?: 0.06,
                    dimTarget = number("dimTarget")?.toDoubleOrNull() ?: 0.10,
                    normalTarget = number("normalTarget")?.toDoubleOrNull() ?: 0.16,
                    brightTarget = number("brightTarget")?.toDoubleOrNull() ?: 0.18,
                    digitalGainEv = number("digitalGainEv")?.toFloatOrNull() ?: 0f,
                    smartExposure = flag("smartExposure", true)
                ).validated()
            }.getOrNull() ?: ProgramAeProfile()
        }

        /** What a lens without its own profile starts with: balanced, sensor limits, automatic safe shutter. */
        val NEW_LENS = ProgramAeProfile(balance = 0.5f)

        /** Seed a per-lens profile from legacy global DynamicExposureSettings. */
        fun fromLegacy(balanceMultiplier: Float, isoLimit: Int, shutterLimitNanos: Long,
                       useAutoSafeShutter: Boolean): ProgramAeProfile =
            ProgramAeProfile(
                balance = multiplierToBalance(balanceMultiplier),
                isoMin = 0,
                isoMax = isoLimit,
                shutterMinNanos = 0L,
                shutterMaxNanos = shutterLimitNanos,
                useAutoSafeShutter = useAutoSafeShutter,
                lockMode = ProgramLockMode.NONE,
                evBias = 0f
            ).validated()
    }
}

/** Per-lens PROGRAM AE profile storage. Mirrors DngMetadataOverrideStore keying. */
class ProgramAeProfileStore(context: Context) {
    private val preferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun get(cameraId: String?): ProgramAeProfile =
        ProgramAeProfile.fromJson(cameraId?.let { preferences.getString(key(it), null) })

    fun hasProfile(cameraId: String?): Boolean =
        cameraId != null && preferences.contains(key(cameraId))

    /** True before any lens has a profile: the only time the old app-wide limits may seed one. */
    fun isEmpty(): Boolean = preferences.all.keys.none { it.startsWith(KEY_PREFIX) }

    fun save(cameraId: String, profile: ProgramAeProfile) {
        profile.validated()
        preferences.edit().putString(key(cameraId), profile.toJson()).apply()
    }

    fun clear(cameraId: String) = preferences.edit().remove(key(cameraId)).apply()

    private fun key(cameraId: String) = "$KEY_PREFIX$cameraId"

    companion object {
        const val PREFS_NAME = "rawlens_program_ae_v2"
        private const val KEY_PREFIX = "profile_"
    }
}
