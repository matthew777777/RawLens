// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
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
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.TextView
import com.matthew.rawlens.ProbeSession.Tone

/** A console that fills like a Linux boot, and three buttons: run/stop and one share per ZIP. */
class ProbeActivity : Activity() {
    private lateinit var run: Button
    private lateinit var shareLogs: Button
    private lateinit var shareProfile: Button
    private var forced: Button? = null
    private var startForced = false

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
                add(ProbeSession.mark(line.tone), color(line.tone))
                add(line.text, if (line.tone == Tone.HEAD) HEAD else TEXT)
            }
            return view
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val pad = (8 * resources.displayMetrics.density).toInt()
        run = button("Run") { if (ProbeSession.running) ProbeSession.stop() else startRun() }
        shareLogs = button("Share logs") { share(ProbeSession.logsZip) }
        if (ForcedMode.offered()) forced = button("14-bit test (root)") { confirmForced() }
        shareProfile = button("Share lens profile") { share(ProbeSession.profileZip) }
        val list = ListView(this).apply {
            adapter = this@ProbeActivity.adapter
            divider = null
            setSelector(android.R.color.transparent)
            // Follows new lines only while the end is in view, so scrolling back to read stays put.
            transcriptMode = AbsListView.TRANSCRIPT_MODE_NORMAL
            emptyView = null
        }
        val buttons = LinearLayout(this).apply {
            listOfNotNull(run, forced, shareLogs, shareProfile).forEach { addView(it, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)) }
        }
        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
            addView(list, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))
            addView(buttons)
            setOnApplyWindowInsetsListener { v, insets ->
                if (android.os.Build.VERSION.SDK_INT >= 30) {
                    val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                    v.setPadding(pad + i.left, pad + i.top, pad + i.right, pad + i.bottom)
                } else @Suppress("DEPRECATION") v.setPadding(pad + insets.systemWindowInsetLeft, pad + insets.systemWindowInsetTop,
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

    private fun confirmForced() {
        android.app.AlertDialog.Builder(this)
            .setTitle("14-bit test")
            .setMessage("Needs root. It switches the main camera to its 14-bit modes with a debug setting, restarts the camera " +
                "software, looks at the picture and puts the setting back.\n\nClose other camera apps first. If the camera does " +
                "not work afterwards, restart the phone: that clears the setting. No system file is changed.")
            .setPositiveButton("Start") { _, _ -> startRun(forced = true) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startRun(forced: Boolean = false) {
        startForced = forced
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) ProbeSession.start(this, forced)
        else requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) ProbeSession.start(this, startForced)
        else android.widget.Toast.makeText(this, "The probe needs the camera permission", android.widget.Toast.LENGTH_LONG).show()
    }

    private fun refresh() {
        adapter.notifyDataSetChanged()
        val running = ProbeSession.running
        run.text = if (running) "Stop" else "Run"
        forced?.isEnabled = !running
        shareLogs.isEnabled = !running && ProbeSession.logsZip != null
        shareProfile.isEnabled = !running && ProbeSession.profileZip != null
        if (running) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    private fun share(uri: Uri?) {
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri ?: return)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }, null))
    }

    private fun button(label: String, click: () -> Unit) = Button(this).apply {
        text = label; isAllCaps = false; setOnClickListener { click() }
    }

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
