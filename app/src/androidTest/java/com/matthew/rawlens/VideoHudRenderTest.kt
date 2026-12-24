// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import android.widget.LinearLayout
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Draws the landscape HUD to PNG files without opening the camera or any screen. */
@RunWith(AndroidJUnit4::class)
class VideoHudRenderTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private fun px(dp: Int) = (dp * context.resources.displayMetrics.density).toInt()

    private fun save(view: View, width: Int, height: Int, name: String) {
        view.measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY))
        view.layout(0, 0, width, height)
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(bitmap).apply { drawColor(0xFF5C6B73.toInt()); view.draw(this) }
        File(context.getExternalFilesDir("hud"), "$name.png").outputStream().use {
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    private fun hud() = VideoHudView(context).apply {
        setCell(HudSlot.MODE, "MP4"); setCell(HudSlot.SIZE, "4K"); setCell(HudSlot.FPS, "24")
        setCell(HudSlot.CODEC, "HEVC 10"); setCell(HudSlot.LOOK, "SLOG3"); setCell(HudSlot.CROP, "16:9")
        meter.setSound(true)
        media.set("1h42", "MEDIA"); battery.set("84%", "BATTERY")
        health.visibility = View.GONE
        setInsets(VideoHudModel.insets(270, 0), VideoHudModel.scopeReserve(270, px(133)))
        optionsFor = { listOf("H.264", "HEVC 8", "HEVC 10", "APV", "APV HW").map { o -> HudOption(o, o == "HEVC 10") {} } }
    }

    @Test fun render() = instrumentation.runOnMainSync {
        val width = px(525)
        val height = px(394)
        save(hud(), width, height, "idle")
        save(hud().apply {
            setRecording(true) { floatArrayOf(-9f, -20f) }
            meter.update(floatArrayOf(-9f, -20f))
            syncClock(83_500, 24)
            timecode.text = VideoHudModel.timecode(83_500, 24)
            health.visibility = View.VISIBLE
            health.set("0", "DROPPED")
        }, width, height, "recording")
        save(hud().apply { setCell(HudSlot.CROP, "OPEN"); setOverPicture(true) }, width, height, "open_gate")
        save(hud().apply {
            toggleStrip(HudSlot.CODEC)
            // Jump past the opening fade.
            for (i in 0 until (getChildAt(0) as LinearLayout).childCount)
                (getChildAt(0) as LinearLayout).getChildAt(i).apply { animate().cancel(); alpha = 1f; translationY = 0f }
        }, width, height, "codec")
        save(hud().apply { setInsets(VideoHudModel.insets(270, px(64)), VideoHudModel.scopeReserve(270, px(133))) },
            px(480), px(360), "small_ruler")
        save(hud().apply { setUpright(true) }, px(393), px(525), "upright")
        save(hud().apply {
            setUpright(true)
            setRecording(true) { null }
            timecode.text = VideoHudModel.timecode(83_500, 24)
            health.set("3", "DROPPED", context.getColor(R.color.metering))
            refreshAlert()
        }, px(360), px(480), "upright_alert")
        val rail = LinearLayout(context).apply { setBackgroundColor(context.getColor(R.color.surface)) }
        for (tool in HudTool.entries) rail.addView(HudToolView(context, tool).apply {
            set(tool.ordinal % 2 == 0, tool != HudTool.STAB)
        }, LinearLayout.LayoutParams(0, px(56), 1f))
        save(rail, px(322), px(56), "rail")
        assertTrue(File(context.getExternalFilesDir("hud"), "rail.png").length() > 0)
    }
}
