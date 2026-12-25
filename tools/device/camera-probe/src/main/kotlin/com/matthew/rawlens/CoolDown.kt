// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager

/**
 * Breaks with every camera closed: a Xiaomi 14 Ultra got very hot after 15 minutes of a 45 minute run. Only for a phone that is warm:
 * until 1.55 the break came every 5 minutes, also with the battery at 27.7 °C.
 */
internal object CoolDown {
    /** A warm phone works this long between two breaks. */
    const val WORK_MS = 5 * 60_000L
    const val BREAK_MS = 60_000L
    /** A hot phone rests longer than [BREAK_MS], but never longer than this. */
    const val LONGEST_MS = 3 * 60_000L
    /** Hot phones get a break this soon after the last one, so a warm room cannot turn a run into breaks only. */
    const val SOONEST_MS = 60_000L
    private const val WARM_BATTERY = 40f
    private const val HOT_BATTERY = 43f
    private const val COOL_BATTERY = 41f

    /** [status] = Android's own heat level, 3 = it slows the phone down. [battery] in °C, null when unknown. */
    data class Heat(val status: Int, val battery: Float?) {
        override fun toString() = (battery?.let { "battery %.1f °C, ".format(java.util.Locale.US, it) } ?: "") + "heat level $status of 6"
    }

    fun read(context: Context): Heat {
        val status = runCatching { context.getSystemService(PowerManager::class.java).currentThermalStatus }.getOrDefault(0)
        val tenths = runCatching { context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) }.getOrNull() ?: 0
        return Heat(status, if (tenths > 0) tenths / 10f else null)
    }

    /** Pure: time for a break after [worked] ms of tests? */
    fun due(worked: Long, heat: Heat): Boolean = worked >= WORK_MS && warm(heat) ||
        worked >= SOONEST_MS && (heat.status >= PowerManager.THERMAL_STATUS_SEVERE || (heat.battery ?: 0f) >= HOT_BATTERY)

    /** The battery warms up later than the camera, so Android's level 2 counts too. A phone that hides its temperature keeps the breaks. */
    private fun warm(heat: Heat) = heat.status >= PowerManager.THERMAL_STATUS_MODERATE || heat.battery == null || heat.battery >= WARM_BATTERY

    /** Pure: may the tests go on after [rested] ms? */
    fun over(rested: Long, heat: Heat): Boolean = rested >= LONGEST_MS ||
        rested >= BREAK_MS && heat.status < PowerManager.THERMAL_STATUS_SEVERE && (heat.battery ?: 0f) <= COOL_BATTERY
}
