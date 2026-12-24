// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.AutomaticZenRule
import android.app.NotificationManager
import android.content.ComponentName
import android.content.Context
import android.net.Uri
import android.service.notification.Condition
import android.service.notification.ZenPolicy
import android.util.Log

/**
 * Optional Do Not Disturb while a take is rolling, so banners neither cost recorded frames nor
 * sound in the recording. It is RawLens' own Do Not Disturb rule: the user's own mode and
 * schedules are never read or changed, and ending the rule leaves them as they were.
 * Calls and alarms still come through. Binder calls: use off the main thread.
 */
internal object RecordingQuiet {
    const val KEY = "video_dnd_while_recording"
    private const val KEY_RULE = "video_dnd_rule_id"
    /** Written before the rule is turned on: a killed take is cleaned up at the next start. */
    private const val KEY_ACTIVE = "video_dnd_active"
    private const val TAG = "RecordingQuiet"
    private const val RULE_NAME = "RawLens recording"

    private fun prefs(context: Context) = context.getSharedPreferences("rawlens_settings", Context.MODE_PRIVATE)
    private fun manager(context: Context) = context.getSystemService(NotificationManager::class.java)
    private fun conditionUri(context: Context): Uri =
        Uri.Builder().scheme("condition").authority(context.packageName).appendPath("recording").build()

    fun enabled(context: Context) = prefs(context).getBoolean(KEY, false)
    fun granted(context: Context) = runCatching { manager(context).isNotificationPolicyAccessGranted }.getOrDefault(false)

    @Synchronized fun begin(context: Context) {
        if (!enabled(context) || !granted(context)) return
        try {
            val id = ruleId(context) ?: return
            prefs(context).edit().putBoolean(KEY_ACTIVE, true).commit()
            setState(context, id, true)
            Log.i(TAG, "do not disturb on")
        } catch (e: Exception) { Log.w(TAG, "do not disturb unavailable: ${e.message}") }
    }

    /** Ends the rule if a take (or a killed one) left it on; cheap otherwise. */
    @Synchronized fun end(context: Context) {
        val p = prefs(context)
        if (!p.getBoolean(KEY_ACTIVE, false)) return
        try {
            p.getString(KEY_RULE, null)?.let { setState(context, it, false) }
            Log.i(TAG, "do not disturb off")
        } catch (e: Exception) {
            // Access revoked: the system removed the rule with it.
            Log.w(TAG, "do not disturb end failed: ${e.message}")
            if (granted(context)) return
        }
        p.edit().putBoolean(KEY_ACTIVE, false).apply()
    }

    private fun setState(context: Context, id: String, on: Boolean) =
        manager(context).setAutomaticZenRuleState(id, Condition(conditionUri(context),
            if (on) "Recording" else "Not recording", if (on) Condition.STATE_TRUE else Condition.STATE_FALSE))

    private fun ruleId(context: Context): String? {
        val nm = manager(context)
        prefs(context).getString(KEY_RULE, null)?.let { saved ->
            val rule = nm.getAutomaticZenRule(saved)
            // A rule the user switched off in system settings stays off.
            if (rule != null) return saved.takeIf { rule.isEnabled }
        }
        // Settings reset lost the id: adopt our rule instead of adding a second one.
        nm.automaticZenRules.entries.firstOrNull { it.value.name == RULE_NAME }?.let { (id, rule) ->
            prefs(context).edit().putString(KEY_RULE, id).commit()
            return id.takeIf { rule.isEnabled }
        }
        val policy = ZenPolicy.Builder()
            .disallowAllSounds()
            .allowAlarms(true).allowMedia(true)
            .allowCalls(ZenPolicy.PEOPLE_TYPE_ANYONE).allowRepeatCallers(true)
            .hideAllVisualEffects()
            .showInNotificationList(true).showStatusBarIcons(true).showBadges(true)
            .build()
        val id = nm.addAutomaticZenRule(AutomaticZenRule(RULE_NAME, null,
            ComponentName(context, MainActivity::class.java), conditionUri(context), policy,
            NotificationManager.INTERRUPTION_FILTER_PRIORITY, true)) ?: return null
        prefs(context).edit().putString(KEY_RULE, id).commit()
        return id
    }
}
