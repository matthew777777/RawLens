// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import android.widget.AbsListView
import android.widget.BaseAdapter
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.TextView
import com.google.android.material.button.MaterialButton
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.snackbar.Snackbar
import com.matthew.rawlens.ProbeSession.Tone
import com.matthew.rawlens.probe.R

/** A console that fills like a Linux boot, run/stop, one share button per ZIP, and which cameras to test. */
// AppCompat: with a plain Activity the tick boxes of the Material lists are not drawn.
class ProbeActivity : AppCompatActivity() {
    private lateinit var run: MaterialButton
    private lateinit var shareLogs: MaterialButton
    private lateinit var shareProfile: MaterialButton
    private var forced: MaterialButton? = null
    private var video: MaterialButton? = null
    private var rawLens: MaterialButton? = null
    private lateinit var choose: MaterialButton
    private lateinit var names: MaterialButton
    private lateinit var lenses: MaterialButton
    private lateinit var progress: LinearProgressIndicator
    private var startForced = false
    private var startResume = false
    private var startVideo = false
    private var startRawLens = false

    private val adapter = object : BaseAdapter() {
        override fun getCount() = ProbeSession.lines.size
        override fun getItem(position: Int) = ProbeSession.lines[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun getView(position: Int, recycled: View?, parent: ViewGroup): View {
            val view = recycled as? TextView ?: TextView(this@ProbeActivity).apply {
                typeface = Typeface.MONOSPACE; textSize = 10f; setTextColor(TEXT)
            }
            val line = getItem(position)
            view.text = SpannableStringBuilder().apply {
                add("${line.time} ", DIM)
                ProbeSession.mark(line.tone).let { if (it.isNotEmpty()) add(it, color(line.tone)) }
                add(line.text, if (line.tone == Tone.HEAD) HEAD else TEXT)
            }
            return view
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        run = button("Run", primary = true) { if (ProbeSession.running) ProbeSession.stop() else askRun() }
        shareLogs = button("Share logs") { share(ProbeSession.logsZip) }
        if (ForcedMode.offered() || ModeShot.deep() != null) forced = button("14-bit test") { confirmForced() }
        else if (VivoShot.offered()) forced = button("50 MP test") { confirmVivo() }
        else if (FullRaw.offered()) forced = button("50 MP test") { confirmFullRaw() }
        if (ForcedMode.offered()) video = button("Video test") { confirmVideo() }
        if (RawLensCheck.offered()) rawLens = button("RawLens check") { confirmRawLens() }
        choose = button("Cameras") { chooseCameras() }
        names = button("App names") { chooseNames() }
        lenses = button("Lenses") { chooseLenses() }
        shareProfile = button("Share lens profile") { share(ProbeSession.profileZip) }
        val list = ListView(this).apply {
            adapter = this@ProbeActivity.adapter
            divider = null
            setSelector(android.R.color.transparent)
            // Follows new lines only while the end is in view, so scrolling back to read stays put.
            transcriptMode = AbsListView.TRANSCRIPT_MODE_NORMAL
            emptyView = null
        }
        val match = ViewGroup.LayoutParams.MATCH_PARENT
        val wrap = ViewGroup.LayoutParams.WRAP_CONTENT
        fun row(vararg of: MaterialButton?) = LinearLayout(this).apply {
            of.filterNotNull().forEachIndexed { n, button ->
                addView(button, LinearLayout.LayoutParams(0, match, 1f).apply { if (n > 0) marginStart = dp(8) })
            }
        }
        val title = TextView(this).apply {
            text = "RawLens Probe"
            textSize = 22f
            typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            setTextColor(getColor(R.color.text_primary))
            isAccessibilityHeading = true
            setPadding(dp(8), dp(12), dp(8), dp(12))
        }
        list.background = GradientDrawable().apply {
            cornerRadius = dp(12).toFloat()
            setColor(getColor(R.color.surface_container))
        }
        list.clipToOutline = true
        list.clipToPadding = false
        list.setPadding(dp(12), dp(8), dp(12), dp(8))
        progress = LinearProgressIndicator(this).apply { isIndeterminate = true; visibility = View.GONE }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(getColor(R.color.surface))
            addView(title)
            addView(list, LinearLayout.LayoutParams(match, 0, 1f))
            addView(progress, LinearLayout.LayoutParams(match, wrap).apply { topMargin = dp(8) })
            addView(row(choose, names, lenses), LinearLayout.LayoutParams(match, wrap).apply { topMargin = dp(8) })
            if (forced != null || video != null || rawLens != null) addView(row(forced, video, rawLens))
            addView(row(shareLogs, shareProfile))
            addView(run, LinearLayout.LayoutParams(match, dp(64)))
            val pad = dp(12)
            setOnApplyWindowInsetsListener { v, insets ->
                if (android.os.Build.VERSION.SDK_INT >= 30) {
                    val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                    v.setPadding(pad + i.left, i.top, pad + i.right, pad + i.bottom)
                } else @Suppress("DEPRECATION") v.setPadding(pad + insets.systemWindowInsetLeft, insets.systemWindowInsetTop,
                    pad + insets.systemWindowInsetRight, pad + insets.systemWindowInsetBottom)
                insets
            }
        })
        ProbeSession.onChange = ::refresh
        refresh()
    }

    override fun onStop() {
        super.onStop()
        ProbeSession.onLeftScreen()
    }

    override fun onDestroy() {
        ProbeSession.onChange = null
        super.onDestroy()
    }

    private var listing = false

    /** Quick list of all camera numbers; an unticked one is not touched by a run. */
    private fun chooseCameras() {
        listing = true; refresh()
        Thread({
            val found = runCatching { ProbeSession.cameraChoices(applicationContext) }
            runOnUiThread {
                listing = false
                if (isDestroyed) return@runOnUiThread
                refresh()
                val all = found.getOrNull().orEmpty()
                if (all.isEmpty()) { message("No camera found"); return@runOnUiThread }
                val on = BooleanArray(all.size) { all[it].on }
                MaterialAlertDialogBuilder(this)
                    .setTitle("Cameras to test")
                    .setMultiChoiceItems(all.map { "${it.id}: ${it.text}" }.toTypedArray(), on) { _, n, checked -> on[n] = checked }
                    .setPositiveButton("Save") { _, _ ->
                        val (yes, no) = all.indices.partition { on[it] }
                        if (yes.isEmpty()) message("Not saved: at least one camera is needed")
                        else ProbeSession.choose(applicationContext, yes.map { all[it].id }.toSet(), no.map { all[it].id }.toSet())
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        }, "camera-list").start()
    }

    /** The app names a run opens the cameras under; none ticked = that part of the run is left out. */
    private fun chooseNames() {
        listing = true; refresh()
        Thread({
            val found = runCatching { ProbeSession.nameChoices(applicationContext) }
            runOnUiThread {
                listing = false
                if (isDestroyed) return@runOnUiThread
                refresh()
                val all = found.getOrNull().orEmpty()
                if (all.isEmpty()) { message("No app name found"); return@runOnUiThread }
                val on = BooleanArray(all.size) { all[it].on }
                MaterialAlertDialogBuilder(this)
                    .setTitle("App names to test")
                    .setMultiChoiceItems(all.map { "${it.id}\n${it.text}" }.toTypedArray(), on) { _, n, checked -> on[n] = checked }
                    .setPositiveButton("Save") { _, _ ->
                        val (yes, no) = all.indices.partition { on[it] }
                        ProbeSession.chooseNames(applicationContext, yes.map { all[it].id }.toSet(), no.map { all[it].id }.toSet())
                        if (yes.isEmpty()) message("Saved: a run will not use other app names")
                    }
                    .setNegativeButton("Cancel", null)
                    .show()
            }
        }, "name-list").start()
    }

    private val unticked = HashSet<ProbeSession.Found>()

    /** The lenses of the last run: take a photo with each ticked one, then untick the bad ones and save a smaller profile. */
    private fun chooseLenses() {
        val all = ProbeSession.lenses
        val on = BooleanArray(all.size) { all[it].good && all[it] !in unticked && all[it] !in ProbeSession.notFull }
        fun picks() = all.filterIndexed { n, _ -> on[n] }.also { unticked.clear(); unticked += all.filterIndexed { n, _ -> !on[n] } }
        fun none() = message("Tick at least one lens")
        MaterialAlertDialogBuilder(this)
            .setTitle("Lenses found")
            .setMultiChoiceItems(all.map { f ->
                "${f.label}, camera ${f.outcome.attempt.cameraId}, ${f.outcome.attempt.size}" + if (f in ProbeSession.notFull) "\nPROBLEM: its photo was not full size" else if (f.good) "" else if (f.outcome.attempt.route.marks) "\nphoto only, RawLens cannot use it yet" else "\nnot full size, photo only"
            }.toTypedArray(), on) { _, n, checked -> on[n] = checked }
            .setPositiveButton("Take photos") { _, _ -> picks().let { if (it.isEmpty()) none() else ProbeSession.savePhotos(this, it) } }
            .setNeutralButton("Save profile") { _, _ -> picks().let { p -> if (p.none { it.good }) none() else ProbeSession.saveProfile(this, p) } }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmVivo() {
        MaterialAlertDialogBuilder(this)
            .setTitle("50 MP test")
            .setMessage("Point the rear cameras at something bright with detail, a few metres away, and keep the phone still, best on a table. It tries full-size " +
                "photos on the main and tele cameras with vivo's own camera permission. No root needed. The camera software may crash and come back " +
                "several times: that is expected. It takes about seven minutes, longer if the camera software crashes. Keep the app on screen. Before you start, close vivo's own camera app and all other camera apps (swipe them away): in the background they make full-size photos fail.")
            .setPositiveButton("Start") { _, _ -> startRun(forced = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmFullRaw() {
        MaterialAlertDialogBuilder(this)
            .setTitle("50 MP test")
            .setMessage("This can restart your phone. A similar request did that once on a Galaxy M35. Save your work in other apps first.\n\n" +
                "It takes up to ${FullRaw.PHOTOS} full-size RAW photos with the main camera and stops at the first one that fails. Point the phone at something " +
                "bright, detailed and far away, and keep it still. If the phone restarts, open this app again: it saves the log, " +
                "and this test will not run again on this phone.")
            .setPositiveButton("Start") { _, _ -> startRun(forced = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmRawLens() {
        MaterialAlertDialogBuilder(this)
            .setTitle("RawLens check")
            .setMessage((if (FullRaw.offered()) "This can restart your phone: save your work in other apps first.\n\n" else "") +
                "RawLens has ready-made lens settings for this phone. This takes a photo and a short burst with each of those lenses " +
                "and tells which ones work. Point the phone at something bright with detail and keep it still, best on a table. The camera " +
                "software may crash and come back: that is expected. The full photos stay in Download/RawLens, small pieces of them go into " +
                "the log file. Keep the app on screen, and close other camera apps first.")
            .setPositiveButton("Start") { _, _ -> startRun(rawLens = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmVideo() {
        MaterialAlertDialogBuilder(this)
            .setTitle("14-bit video test")
            .setMessage("Point the main camera at something bright with detail and keep the phone still, best on a table. It runs the 14-bit " +
                "modes as video for a few seconds each and counts the frames. The first one is also really recorded for 20 seconds: that needs up to " +
                "17 GB of free storage for a moment, and the file is deleted again. No root needed, nothing on the phone is changed. The camera " +
                "software may crash and come back: that is expected. It takes up to about four minutes and the log file is large. Keep the " +
                "app on screen, and close other camera apps first.")
            .setPositiveButton("Start") { _, _ -> startRun(video = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun confirmForced() {
        MaterialAlertDialogBuilder(this)
            .setTitle("14-bit test")
            .setMessage(if (ModeShot.deep() != null) "Point the phone at something with bright and dark parts and keep it still, best on a table. It takes pictures in the " +
                "14-bit modes of the main camera. No root needed, nothing on the phone is changed. It takes about half a minute, and the log file is large." else "Point the phone at something with bright and dark parts and keep it still, best on a table. The first part needs no root. With root it " +
                "then switches the main camera to its other modes with a debug setting, restarts the camera software each time and puts " +
                "the setting back. It takes about a minute and saves pictures, so the log file is large.\n\nClose other camera apps first. If the camera does " +
                "not work afterwards, restart the phone: that clears the setting. No system file is changed.")
            .setPositiveButton("Start") { _, _ -> startRun(forced = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    /** After a stopped or crashed run the person decides: go on, or everything again. */
    private fun askRun() {
        val kept = ProbeSession.resumable(this)
        if (kept == 0) return startRun()
        MaterialAlertDialogBuilder(this)
            .setTitle("Continue the last run?")
            .setMessage("The last run did not finish. $kept answers are saved. Continue tests only the rest and puts everything into one ZIP.")
            .setPositiveButton("Continue") { _, _ -> startRun(resume = true) }
            .setNegativeButton("Start over") { _, _ -> startRun() }
            .setNeutralButton("Cancel", null)
            .show()
    }

    private fun startRun(forced: Boolean = false, resume: Boolean = false, video: Boolean = false, rawLens: Boolean = false) {
        startForced = forced; startResume = resume; startVideo = video; startRawLens = rawLens
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) ProbeSession.start(this, forced, resume, video, rawLens)
        else requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) ProbeSession.start(this, startForced, startResume, startVideo, startRawLens)
        else message("The probe needs the camera permission")
    }

    private fun refresh() {
        adapter.notifyDataSetChanged()
        val running = ProbeSession.running
        run.text = if (running) "Stop" else "Run"
        (if (running && !ProbeSession.resting) View.VISIBLE else View.GONE).let { if (progress.visibility != it) progress.visibility = it }
        forced?.isEnabled = !running
        video?.isEnabled = !running
        rawLens?.isEnabled = !running
        choose.isEnabled = !running && !listing
        names.isEnabled = !running && !listing
        lenses.isEnabled = !running && ProbeSession.lenses.isNotEmpty()
        shareLogs.isEnabled = !running && ProbeSession.logsZip != null
        shareProfile.isEnabled = !running && ProbeSession.profileZip != null
        if (running) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // The screen heats too: as dark as it goes during a break.
        val light = if (running && ProbeSession.resting) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        if (window.attributes.screenBrightness != light) window.attributes = window.attributes.apply { screenBrightness = light }
    }

    private fun share(uri: Uri?) {
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri ?: return)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, null))
    }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    private fun button(label: String, primary: Boolean = false, click: () -> Unit) = MaterialButton(this, null,
        if (primary) com.google.android.material.R.attr.materialButtonStyle else com.google.android.material.R.attr.materialButtonTonalStyle).apply {
        text = label
        // Three buttons in a row have to fit a narrow phone; longer labels take a second line.
        setPadding(dp(8), paddingTop, dp(8), paddingBottom)
        minHeight = dp(56)
        maxLines = 2
        setOnClickListener { click() }
    }

    private fun message(text: String) =
        Snackbar.make(findViewById(android.R.id.content), text, Snackbar.LENGTH_LONG).setAnchorView(run).show()

    private fun SpannableStringBuilder.add(text: String, color: Int) =
        append(text, ForegroundColorSpan(color), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)

    private fun color(tone: Tone) = when (tone) {
        Tone.OK -> OK; Tone.WARN -> WARN; Tone.FAIL -> FAIL; else -> TEXT
    }

    private companion object {
        val TEXT = Color.rgb(208, 208, 208)
        val DIM = Color.rgb(110, 140, 110)
        val HEAD = Color.WHITE
        val OK = Color.rgb(51, 209, 122)
        val WARN = Color.rgb(229, 192, 60)
        val FAIL = Color.rgb(237, 83, 83)
    }
}
