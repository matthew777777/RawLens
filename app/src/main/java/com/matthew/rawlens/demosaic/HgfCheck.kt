// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context
import android.opengl.GLES30
import android.os.Build
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.log10
import kotlin.math.sin

/**
 * May this phone's GPU run the HGF demosaic? A driver can fail on the network without an error (wrong picture) or take
 * the app down, so after the first photo of an app or system update (AMaZE develops that one) a small known scene is
 * developed with both weight sets. The try is written down before it starts: a crash counts too. Anything but a pass means AMaZE.
 */
internal object HgfCheck {
    private const val TAG = "HgfCheck"
    private const val PREFS = "hgf_check"
    private const val KEY_STATE = "state"
    /** A single failure can be the system closing the app or a full GPU; the second one counts. */
    private const val MAX_TRIES = 2
    /** The scene comes back at 32-33 dB (lapis); swapped colours, shifted tiles, black or NaN stay far below this. */
    private const val MIN_PSNR_DB = 25.0
    /** The first half alone took 15 s on a Moto G54, 4 s on a Galaxy A36: past this the phone keeps AMaZE, and no photo waits for more. */
    private const val MAX_HALF_MS = 10_000L
    private const val WIDTH = 640
    private const val HEIGHT = 512

    /** null: this process has not decided yet. */
    private var passed: Boolean? = null
    private var photoFailures = 0

    /** Saved result "key|tries|1 when passed"; another app version or system starts over. */
    class State(val key: String, val tries: Int, val ok: Boolean) {
        fun encode() = "$key|$tries|${if (ok) 1 else 0}"
        val exhausted get() = !ok && tries >= MAX_TRIES

        companion object {
            fun decode(saved: String?, key: String): State {
                val parts = saved?.split('|')
                if (parts?.size != 3 || parts[0] != key) return State(key, 0, false)
                return State(key, parts[1].toIntOrNull() ?: 0, parts[2] == "1")
            }
        }
    }

    /** Whether [usable] would run the check now; it takes 19 s on a Galaxy A36, too long for a photo to wait. */
    @Synchronized
    fun undecided(context: Context): Boolean {
        if (photoFailures >= MAX_TRIES || passed != null) return false
        val state = saved(context)
        return !state.ok && !state.exhausted
    }

    private fun saved(context: Context): State {
        val installed = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        return State.decode(context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_STATE, null),
            "$installed ${Build.FINGERPRINT}")
    }

    /** On the develop thread. */
    @Synchronized
    fun usable(context: Context, amaze: Gles31AmazeProcessor): Boolean {
        if (photoFailures >= MAX_TRIES) return false
        passed?.let { return it }
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val state = saved(context)
        val ok = when {
            state.ok -> true
            state.exhausted -> false
            else -> {
                val trying = State(state.key, state.tries + 1, false)
                prefs.edit().putString(KEY_STATE, trying.encode()).commit()
                val result = run(amaze)
                if (result == null) prefs.edit().putString(KEY_STATE, State(state.key, MAX_TRIES, false).encode()).commit()
                (result == true).also { if (it) prefs.edit().putString(KEY_STATE, State(state.key, trying.tries, true).encode()).commit() }
            }
        }
        if (!ok) Log.w(TAG, "HGF is not usable on this GPU: AMaZE develops the photos")
        passed = ok
        return ok
    }

    /** A real photo failed with HGF and was developed with AMaZE. */
    @Synchronized
    fun photoFailed() { photoFailures++ }

    /** null: too slow for this phone, no second try. */
    private fun run(amaze: Gles31AmazeProcessor): Boolean? {
        val cleanup = amaze.chromaCleanup
        val start = System.nanoTime()
        return try {
            // The false-colour median changes fine colour on purpose.
            amaze.chromaCleanup = ChromaCleanup(falseColorSuppression = false, defringeStrength = 0f)
            // No noise picks the clean set, strong noise the other one.
            val clean = psnr(amaze, null)
            val halfMs = (System.nanoTime() - start) / 1_000_000
            if (halfMs > MAX_HALF_MS) { Log.w(TAG, "HGF is too slow to prepare here: $halfMs ms for the first half"); return null }
            val noisy = psnr(amaze, RawNoiseEstimate(1e-3, 1e-5, 0, DoubleArray(0)))
            Log.i(TAG, "clean %.1f dB, noisy %.1f dB, %d ms".format(clean, noisy, (System.nanoTime() - start) / 1_000_000))
            clean >= MIN_PSNR_DB && noisy >= MIN_PSNR_DB
        } catch (e: Exception) {
            Log.w(TAG, "HGF check failed", e)
            false
        } finally { amaze.chromaCleanup = cleanup }
    }

    private fun scene(x: Int, y: Int, c: Int): Float =
        0.35f + 0.2f * sin(x * 0.013f + c) + 0.15f * sin(y * 0.021f - c) + 0.1f * sin(x * 0.9f + y * 0.5f)

    /** NaN (never a pass) when the output is not finite. */
    private fun psnr(amaze: Gles31AmazeProcessor, noise: RawNoiseEstimate?): Double {
        val fc = AmazePipelineContract.cfaUniform(BayerPattern.RGGB)
        val mosaic = FloatArray(WIDTH * HEIGHT) { i ->
            val x = i % WIDTH; val y = i / WIDTH
            scene(x, y, fc[(y and 1) * 2 + (x and 1)])
        }
        val cfa = UnpackedRawCfa(WIDTH, HEIGHT, BayerPattern.RGGB, mosaic, RawCrop(0, 0, WIDTH, HEIGHT))
        return amaze.process(cfa, cameraLinear = true, hgf = true, hgfNoise = noise) { out ->
            val fbo = IntArray(1)
            GLES30.glGenFramebuffers(1, fbo, 0)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[0])
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, out.textureId, 0)
            // Zeros when the read fails: a low score, not a pass.
            val rgba = ByteBuffer.allocateDirect(WIDTH * HEIGHT * 16).order(ByteOrder.nativeOrder()).asFloatBuffer()
            GLES30.glReadPixels(0, 0, WIDTH, HEIGHT, GLES30.GL_RGBA, GLES30.GL_FLOAT, rgba)
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
            GLES30.glDeleteFramebuffers(1, fbo, 0)
            var sum = 0.0
            for (y in 0 until HEIGHT) for (x in 0 until WIDTH) for (c in 0..2)
                sum += (rgba[(y * WIDTH + x) * 4 + c] - scene(x, y, c)).let { it * it }.toDouble()
            -10 * log10(sum / (3.0 * WIDTH * HEIGHT))
        }
    }
}
