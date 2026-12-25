// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.io.File
import org.json.JSONObject

/**
 * Every answer of a run, on disk as soon as it is known, so a stopped or crashed run can go on instead of starting over.
 * One JSON object per line: first what the run belongs to, then results and finished steps. The same probe on the same
 * phone software plans the same routes again, so a result only needs the name of its route ([key]).
 */
internal class RunJournal private constructor(private val file: File, val job: String, private val results: Map<String, Pair<SensorModeProbe.Outcome, SensorModeProbe.Outcome>>,
                                              private val steps: Set<String>) {
    /** Results and steps taken over from the earlier run. */
    val size: Int get() = results.size + steps.size

    /** What the camera answered then, before the mode lists were consulted; null = not asked yet. */
    fun raw(a: SensorModeProbe.Attempt): SensorModeProbe.Outcome? = results[key(a)]?.first?.copy(attempt = a)
    fun checked(a: SensorModeProbe.Attempt): SensorModeProbe.Outcome? = results[key(a)]?.second?.copy(attempt = a)
    fun has(step: String) = step in steps

    fun add(raw: SensorModeProbe.Outcome, checked: SensorModeProbe.Outcome) =
        append(JSONObject().put("route", key(raw.attempt)).put("raw", toJson(raw)).put("checked", toJson(checked)))
    fun add(step: String) = append(JSONObject().put("step", step))

    @Synchronized private fun append(line: JSONObject) = java.io.FileOutputStream(file, true).use { it.write("$line\n".toByteArray()); it.fd.sync() }

    companion object {
        /** What must be the same for old answers to count. */
        data class Phone(val probe: String, val build: String)

        fun key(a: SensorModeProbe.Attempt) = "${a.cameraId} ${a.size} ${a.unlistedSize} ${a.label}"

        /** A new journal; what the file held before is gone. */
        fun start(file: File, phone: Phone, job: String): RunJournal {
            file.parentFile?.mkdirs(); file.delete()
            return RunJournal(file, job, emptyMap(), emptySet()).apply { append(JSONObject().put("probe", phone.probe).put("build", phone.build).put("job", job)) }
        }

        /** The earlier run, or null when there is none, it found nothing yet, or the probe or the phone's software changed. */
        fun open(file: File, phone: Phone): RunJournal? {
            if (!file.isFile) return null
            // The last line can be cut off by a crash.
            val lines = file.readLines().mapNotNull { l -> runCatching { JSONObject(l) }.getOrNull() }
            val head = lines.firstOrNull() ?: return null
            if (head.optString("probe") != phone.probe || head.optString("build") != phone.build) return null
            val results = HashMap<String, Pair<SensorModeProbe.Outcome, SensorModeProbe.Outcome>>(); val steps = HashSet<String>()
            for (l in lines.drop(1)) runCatching {
                if (l.has("step")) steps += l.getString("step")
                else results[l.getString("route")] = outcome(l.getJSONObject("raw")) to outcome(l.getJSONObject("checked"))
            }
            // A line that was cut off must not swallow the next one.
            if (!file.readText().endsWith("\n")) file.appendText("\n")
            return RunJournal(file, lines.last { it.has("job") }.getString("job"), results, steps).takeIf { it.size > 0 }
        }

        private fun toJson(o: SensorModeProbe.Outcome) = JSONObject().put("verdict", o.verdict.name).put("note", o.note).put("frames", o.frames)
            .put("fps", o.fps.toDouble()).put("modes", JSONObject(o.modeValues as Map<*, *>)).put("crop", o.crop).put("block", o.block).put("details", o.details)
            .put("crashedAfter", o.crashedAfter).put("company", o.company)
            .put("levels", o.levels?.let { JSONObject().put("min", it.min).put("max", it.max).put("above", it.aboveWhite.toDouble()).put("step", it.step) })
            .put("told", o.told?.let { JSONObject().put("black", it.black.toDouble()).put("white", it.white) })

        /** Its route is a stand-in until [raw] or [checked] puts the planned one there. */
        private fun outcome(j: JSONObject) = SensorModeProbe.Outcome(NONE, SensorModeProbe.Verdict.valueOf(j.getString("verdict")), j.getString("note"),
            j.getInt("frames"), j.getDouble("fps").toFloat(), j.getJSONObject("modes").let { m -> m.keys().asSequence().associateWith(m::getString) },
            j.getInt("crop"), j.getInt("block"), j.getString("details"), j.getBoolean("crashedAfter"), j.getBoolean("company"),
            j.optJSONObject("levels")?.let { SensorModeProbe.Levels(it.getInt("min"), it.getInt("max"), it.getDouble("above").toFloat(), it.getInt("step")) },
            j.optJSONObject("told")?.let { SensorModeProbe.Told(it.getDouble("black").toFloat(), it.getInt("white")) })

        private val NONE = RootSensorScan.Route("").let { SensorModeProbe.Attempt(
            RootSensorScan.Candidate("", RootSensorScan.NO_MODE, "", "", listOf(it), emptyList()), it, "", MtkImgsensorElf.Size(0, 0), false) }
    }
}
