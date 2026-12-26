// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

internal data class DevelopQueueItem(val id: String, val uri: String, val name: String,
    val state: String = "Waiting", val detail: String = "", val output: String? = null,
    val rotation: ExportRotation = ExportRotation.FROM_DNG)

/**
 * The develop queue's own JPEG look. Settings → Photo edits the camera look;
 * the queue keeps a separate copy in its own preferences, seeded from the
 * camera once and changed only from the queue. Export reads it when each photo
 * starts, so waiting photos all use the look that was set when export began.
 */
internal object DevelopQueueLook {
    private const val PREFS = "develop_queue_look"
    private const val KEY_FORMAT = "queue_developed_format"
    private const val KEY_EXPOSURE = "queue_exposure_ev"
    private const val KEY_SEEDED = "queue_seeded"
    private const val KEY_EDITED = "look_edited"

    fun prefs(context: Context): SharedPreferences = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    /** Every key the JPEG look reads: tone, AgX, Sigmoid/ACES/Basic, OpenDRT, colour, highlights, Active D-Lighting. */
    private fun isLookKey(key: String) = key.startsWith("jxl_") || key.startsWith("jpeg_") || key.startsWith("tone_") ||
        key.startsWith("odrt_") || key.startsWith("scene_meter_") || key == ActiveDLighting.PREFERENCE_KEY ||
        key == MainActivity.KEY_NIGHT_MODE_NIGHT_LOOK || key == MainActivity.KEY_NIGHT_MODE_TONE_MAPPING

    /** Replace the queue's look with the camera's current look. Queue-only values such as exposure are kept. */
    fun copyFromCamera(context: Context, target: SharedPreferences = prefs(context)) {
        val camera = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
        val edit = target.edit()
        target.all.keys.filter(::isLookKey).forEach(edit::remove)
        camera.all.forEach { (key, value) ->
            if (!isLookKey(key)) return@forEach
            when (value) {
                is Boolean -> edit.putBoolean(key, value)
                is Int -> edit.putInt(key, value)
                is Long -> edit.putLong(key, value)
                is Float -> edit.putFloat(key, value)
                is String -> edit.putString(key, value)
                is Set<*> -> edit.putStringSet(key, value.filterIsInstance<String>().toSet())
            }
        }
        edit.putBoolean(KEY_SEEDED, true).putBoolean(KEY_EDITED, false)
        check(edit.commit()) { "Could not save develop queue look" }
    }

    /** First use starts from the camera look, so the queue matches the photos you already see. */
    fun ensureSeeded(context: Context, target: SharedPreferences = prefs(context)) {
        if (!target.getBoolean(KEY_SEEDED, false)) copyFromCamera(context, target)
    }

    /** Keeps [target] on the camera look until it gets settings of its own ([markEdited]). */
    fun followCamera(context: Context, target: SharedPreferences) {
        val edited = if (target.contains(KEY_EDITED)) target.getBoolean(KEY_EDITED, false) else {
            // Saved before this was tracked: a look that differs from the camera's may be the user's choice.
            val camera = context.getSharedPreferences(MainActivity.PREFS_NAME, Context.MODE_PRIVATE)
            (target.getBoolean(KEY_SEEDED, false) &&
                (MergeScreenSettings.jpeg(target).withoutMeter() != MergeScreenSettings.jpeg(camera).withoutMeter() ||
                    MergeScreenSettings.jxl(target) != MergeScreenSettings.jxl(camera)))
                .also { if (it) markEdited(target) }
        }
        if (!edited) copyFromCamera(context, target)
    }

    fun markEdited(target: SharedPreferences) = target.edit().putBoolean(KEY_EDITED, true).apply()

    /** Older copies left these keys behind, so they say nothing about an edit. */
    private fun JpegOutputSettings.withoutMeter() = copy(sceneMeterNetwork = true, sceneMeterNightLook = 1f,
        nightModeNightLook = 1f, nightModeToneMapping = false)

    /** The queue's JPEG output settings (no mono: that is a camera capture mode). */
    fun settings(context: Context): JpegOutputSettings = MergeScreenSettings.jpeg(prefs(context))

    fun format(context: Context): DevelopedFormat =
        DevelopedFormat.fromPreference(prefs(context).getString(KEY_FORMAT, null))

    fun setFormat(context: Context, format: DevelopedFormat) {
        prefs(context).edit().putString(KEY_FORMAT, format.name).apply()
    }

    fun exposureEv(context: Context): Double =
        prefs(context).getFloat(KEY_EXPOSURE, 0f).toDouble().takeIf(Double::isFinite)?.coerceIn(-4.0, 4.0) ?: 0.0

    fun setExposureEv(context: Context, ev: Double) {
        prefs(context).edit().putFloat(KEY_EXPOSURE, ev.coerceIn(-4.0, 4.0).toFloat()).apply()
    }
}

/** Persisted source grants and job results. Processing never depends on an Activity instance. */
internal object DevelopQueue {
    private var items: MutableList<DevelopQueueItem>? = null
    private fun prefs(context: Context) = context.getSharedPreferences("develop_queue",Context.MODE_PRIVATE)
    @Synchronized fun snapshot(context: Context): List<DevelopQueueItem> {
        if (items == null) {
            val array = runCatching { JSONArray(prefs(context).getString("items","[]")) }.getOrElse { JSONArray() }
            items = (0 until array.length()).mapNotNull { i -> runCatching {
                val j=array.getJSONObject(i)
                val interrupted=j.optString("state") == "Developing"
                DevelopQueueItem(j.getString("id"),j.getString("uri"),j.getString("name"),
                    if(interrupted) "Failed" else j.optString("state","Waiting"),
                    if(interrupted) "Interrupted. Check exports before retrying." else j.optString("detail"),
                    j.optString("output").takeIf { it.isNotEmpty() },
                    ExportRotation.entries.firstOrNull { it.name == j.optString("rotation") } ?: ExportRotation.FROM_DNG)
            }.getOrNull() }.toMutableList()
        }
        return items!!.toList()
    }
    private fun save(context: Context) {
        val array=JSONArray()
        items!!.forEach { item -> array.put(JSONObject().put("id",item.id).put("uri",item.uri).put("name",item.name)
            .put("state",item.state).put("detail",item.detail).put("output",item.output ?: "").put("rotation", item.rotation.name)) }
        check(prefs(context).edit().putString("items",array.toString()).commit()) { "Could not save development queue" }
    }
    @Synchronized fun add(context: Context, sources: List<Pair<String,String>>): Int {
        snapshot(context); var added=0
        sources.forEach { (uri,name) ->
            if(items!!.none { it.uri==uri && it.state in listOf("Waiting","Developing") } && items!!.size < 200) {
                items!!.add(DevelopQueueItem(UUID.randomUUID().toString(),uri,name)); added++
            }
        }
        save(context); return added
    }
    @Synchronized fun update(context: Context, item: DevelopQueueItem) {
        snapshot(context); val index=items!!.indexOfFirst { it.id==item.id }
        if(index>=0) items!![index]=item
        save(context)
    }
    @Synchronized fun claimNext(context: Context): DevelopQueueItem? {
        snapshot(context)
        val index=items!!.indexOfFirst { it.state=="Waiting" }
        if(index<0) return null
        val item=items!![index].copy(state="Developing",detail="Waiting for photo processor…")
        items!![index]=item;save(context);return item
    }
    @Synchronized fun setRotation(context: Context, id: String, rotation: ExportRotation) {
        snapshot(context)
        val index = items!!.indexOfFirst { it.id == id && it.state != "Developing" }
        if (index < 0) return
        val item = items!![index]
        if (rotation == item.rotation) return
        items!![index] = item.copy(rotation = rotation, state = "Waiting", detail = "", output = null)
        save(context)
    }

    @Synchronized fun remove(context: Context,id: String) {
        snapshot(context);items!!.removeAll { it.id==id && it.state!="Developing" };save(context)
    }
    @Synchronized fun move(context: Context,id: String, delta: Int) {
        snapshot(context); val index=items!!.indexOfFirst { it.id==id }
        val target=index+delta
        if(index>=0 && target in items!!.indices && items!![index].state=="Waiting" && items!![target].state=="Waiting") {
            java.util.Collections.swap(items!!,index,target);save(context)
        }
    }
    @Synchronized fun clearCompleted(context: Context) {
        snapshot(context);items!!.removeAll { it.state=="Exported" };save(context)
    }
}
