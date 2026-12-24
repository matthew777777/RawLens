// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.AlertDialog
import android.content.Intent
import android.graphics.Typeface
import android.widget.ScrollView
import android.widget.TextView

// Screens of the Debug tab's Root lab. RootSensorScan and SensorModeProbe stay free of
// MainActivity: the standalone app in tools/device/camera-probe compiles them too.

/** Debug > Root lab > "Scan camera sensors": runs [RootSensorScan] and shows the report. */
internal fun MainActivity.runRootSensorScan() {
    if (!FullSystemLog.suAvailable()) { setStatus("NO ROOT (su NOT FOUND)"); return }
    setStatus("SCANNING SENSORS (ROOT)")
    Thread({
        val result = runCatching { RootSensorScan.run(applicationContext) }
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            result.onFailure { setStatus("ROOT SCAN FAILED"); android.util.Log.w("RootSensorScan", "scan failed", it) }
            result.onSuccess { scan ->
                val (text, uri, zip) = scan
                setStatus(if (uri != null) "SCAN SAVED TO DOWNLOAD/RAWLENS/ROOT-SCAN" else "SCAN DONE")
                val view = TextView(this).apply {
                    this.text = text; typeface = Typeface.MONOSPACE; textSize = 9f; setTextIsSelectable(true)
                    val pad = (8 * resources.displayMetrics.density).toInt(); setPadding(pad, pad, pad, pad)
                }
                AlertDialog.Builder(this).setTitle("Root sensor scan")
                    .setView(ScrollView(this).apply { addView(android.widget.HorizontalScrollView(context).apply { addView(view) }) })
                    .setPositiveButton("Close", null)
                    .apply {
                        if (SensorModeProbe.plan(scan.candidates, scan.publicIds).isNotEmpty())
                            setNegativeButton("Probe lenses") { _, _ -> probeSensorModes(scan.candidates, scan.publicIds) }
                        val share = zip ?: uri
                        if (share != null) setNeutralButton("Share") { _, _ ->
                            startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                                type = if (zip != null) "application/zip" else "text/plain"; putExtra(Intent.EXTRA_STREAM, share)
                                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }, "Share sensor scan"))
                        }
                    }.show()
            }
        }
    }, "root-sensor-scan").start()
}

/**
 * Root lab: probes the scan's no-root routes with the app's camera closed, then offers the
 * routes that worked as new lenses. Unconfirmed routes are listed unticked.
 */
internal fun MainActivity.probeSensorModes(candidates: List<RootSensorScan.Candidate>, publicIds: Set<String>) {
    val attempts = SensorModeProbe.plan(candidates, publicIds)
    if (attempts.isEmpty()) { setStatus("NO ROUTE TO PROBE"); return }
    RawLensDialogBuilder(this)
        .setTitle("Probe ${attempts.size} routes?")
        .setMessage("RawLens opens the camera with each route the scan found (about 2 s each) and checks " +
            "the size, frame rate and the mode the HAL reports. Only normal camera requests are sent; " +
            "nothing on the phone is changed. The viewfinder is off meanwhile.")
        .setPositiveButton("Probe") { _, _ -> runSensorModeProbe(attempts) }
        .setNegativeButton("Cancel", null)
        .show()
}

private fun MainActivity.runSensorModeProbe(attempts: List<SensorModeProbe.Attempt>) {
    val status = android.widget.TextView(this).apply {
        val pad = (16 * resources.displayMetrics.density).toInt(); setPadding(pad, pad, pad, pad)
        text = "Closing the camera…"
    }
    val progress = RawLensDialogBuilder(this).setTitle("Probing sensor modes").setView(status)
        .setCancelable(false).show()
    pendingPauseStops++
    controller.stopAsync {
        Thread({
            val outcomes = runCatching {
                SensorModeProbe.run(applicationContext, attempts) { line -> runOnUiThread { status.text = line } }
            }
            runOnUiThread {
                pendingPauseStops--
                runCatching { progress.dismiss() }
                if (isFinishing || isDestroyed) return@runOnUiThread
                outcomes.onFailure { setStatus("PROBE FAILED"); Log.w("SensorModeProbe", "probe failed", it) }
                outcomes.onSuccess(::offerFoundLenses)
                startCameraWhenReady()
            }
        }, "sensor-mode-probe").start()
    }
}

private fun MainActivity.offerFoundLenses(outcomes: List<SensorModeProbe.Outcome>) {
    val switcher = controller.switcherCameraIds().toSet()
    val offered = outcomes.filter { it.verdict != SensorModeProbe.Verdict.FAILED && SensorModeProbe.usable(it) }
        .sortedBy { it.verdict.ordinal }
    val failed = outcomes.size - offered.size
    if (offered.isEmpty()) {
        RawLensDialogBuilder(this).setTitle("No working route")
            .setMessage("All ${outcomes.size} routes failed: this HAL ignores them without root.\n\n" +
                outcomes.joinToString("\n") { "• ${it.attempt.label}: ${it.note}" })
            .setPositiveButton("Close", null).show()
        return
    }
    // Tick one working route per camera + mode; a lens on a camera the switcher hides is never ticked.
    val seen = HashSet<String>()
    val checked = BooleanArray(offered.size) { i ->
        val o = offered[i]
        o.verdict == SensorModeProbe.Verdict.WORKS && o.attempt.cameraId in switcher &&
            seen.add(o.attempt.slot)
    }
    val labels = offered.map { o ->
        val a = o.attempt
        val hidden = if (a.cameraId in switcher) "" else " · camera ${a.cameraId} not in switcher"
        "${if (o.verdict == SensorModeProbe.Verdict.WORKS) "✓" else "?"} ${SensorModeProbe.tagOf(o)} on camera ${a.cameraId}" +
            " · ${a.candidate.modeText} (${a.size})\n  ${a.route.text}\n  ${o.note}$hidden"
    }.toTypedArray()
    RawLensDialogBuilder(this)
        .setTitle("Add found lenses" + if (failed > 0) " ($failed routes failed)" else "")
        .setMultiChoiceItems(labels, checked) { _, which, on -> checked[which] = on }
        .setPositiveButton("Add") { _, _ ->
            val added = offered.filterIndexed { i, _ -> checked[i] }.map { SensorModeProbe.addLens(applicationContext, it) }
            refreshLensSwitcher()
            setStatus(if (added.isEmpty()) "NO LENS ADDED" else "ADDED ${added.size} LENS${if (added.size > 1) "ES" else ""}")
        }
        .setNegativeButton("Cancel", null)
        .show()
}
