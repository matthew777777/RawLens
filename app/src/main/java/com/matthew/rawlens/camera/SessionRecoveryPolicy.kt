// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.HardwareBuffer

/**
 * Session recovery decisions: stillborn-stream ladder steps, compat-session
 * escalation, the GPU-sampled reader trial, and open-rejection lens fallback.
 *
 * Moved verbatim from RawCameraController's companion (A10,
 * docs/refactor/controller-remaining-plan.md).
 */
internal object SessionRecoveryPolicy {
    /**
     * Where the frame rate is a session key, a photo with another range than the viewfinder makes Android configure
     * the whole camera twice, and the OnePlus 10T's camera hung on it (2026-12-24). True: the photo can keep the
     * viewfinder's range, as its exposure fits. [exposureNanos]: asked for, or with [autoExposure] the last metered one,
     * which must leave room, since at the limit the scene wants a longer one. [noHalAe]: the camera runs no auto
     * exposure, so the viewfinder itself already goes past this range by its frame duration, and so can the photo.
     * [flexible]: the range already lets auto exposure slow the viewfinder down, so the photo gets what it shows.
     */
    fun stillKeepsPreviewFps(sessionKey: Boolean, autoExposure: Boolean, exposureNanos: Long, previewLowestFps: Int,
                             noHalAe: Boolean = false, flexible: Boolean = false): Boolean {
        if (!sessionKey || previewLowestFps <= 0) return false
        if (autoExposure && flexible) return true
        if (exposureNanos <= 0L) return false
        if (noHalAe && !autoExposure) return true
        val frame = 1_000_000_000L / previewLowestFps
        return exposureNanos <= if (autoExposure) frame * 9 / 10 else frame
    }

    /** A RAW size the lens does not list, and only failures came back. */
    fun guessedRawFailed(listsRaw: Boolean, images: Int, results: Int, failures: Int): Boolean =
        !listsRaw && images == 0 && results == 0 && failures > 0

    /**
     * Phones known to hang the camera when a session with RAW alone closes, so their owners never meet it; any other
     * phone is noticed by the app itself after the first time. OnePlus 10T: closing the lens opened after the
     * ultra-wide, RAW16 or RAW10. With a preview stream every lens closes in 0.1 s (measured 2026-12-25).
     */
    fun rawAloneHangsOnClose(model: String?): Boolean = model?.uppercase() in setOf("CPH2413", "CPH2415", "CPH2417", "PGP110")

    /** A close that takes longer than all these looks is a hang: working cameras need 0.1 to 2 s. */
    internal const val CLOSE_LOOK_MS = 500L
    internal const val CLOSE_LOOKS = 9

    /** Request-level recoveries before a stillborn stream rebuilds the session. */
    internal const val RAW_PREVIEW_COMPAT_ESCALATION_FAILURES = 1

    /** Failed captures before any image that convict a reader with GPU usage, without waiting for the health check. */
    internal const val GPU_READER_CAPTURE_FAILURES = 60

    /** Buffers with which every tested camera streams. */
    private const val SMALL_READER = 16

    /**
     * The camera died within its first second with a deep ZSL / merge reader: how many buffers to try next, or null
     * when the depth is not to blame. Xperia 1 V: 30 kill it every time, 16 never (2026-12-24).
     */
    internal fun smallerReader(maxImages: Int, deliveredImages: Int): Int? = when {
        deliveredImages >= 30 || maxImages <= SMALL_READER -> null
        maxImages > 22 -> 22
        else -> SMALL_READER
    }

    /**
     * Galaxy S24 (Exynos) fails about a thousand captures a second with such a reader, and the 3 s health check
     * left the screen black for 13 s. Phones that stream report no failed capture here. True once per session.
     */
    internal fun shouldRejectFailingGpuReader(failures: Int, images: Int, results: Int, gpuReader: Boolean): Boolean =
        gpuReader && failures == GPU_READER_CAPTURE_FAILURES && images == 0 && results == 0

    /** Gralloc producer bit (GRALLOC_USAGE_HW_CAMERA_WRITE) the HAL adds at allocation. */
    internal const val GRALLOC_USAGE_HW_CAMERA_WRITE = 0x20000L

    /**
     * Stillborn-stream escalation: request-level RAW preview recovery already
     * had its chance ([RAW_PREVIEW_COMPAT_ESCALATION_FAILURES] attempts) and
     * zero repeating buffers arrived, so only a session rebuild can help.
     * Fires at most once: compat mode sticks once engaged.
     */
    internal fun shouldEscalateRawPreviewToCompatSession(
        failures: Int,
        deliveredImages: Int,
        compatMode: Boolean
    ): Boolean = !compatMode && deliveredImages == 0 &&
        failures >= RAW_PREVIEW_COMPAT_ESCALATION_FAILURES

    /**
     * GPU-reader trial disarm: the RAW reader trial with GPU-sampled
     * usage delivered zero buffers after request-level recovery had its
     * chance, so the allocation itself starves this HAL (MT6878: the
     * session configures, zero images arrive). Disarm once and rebuild
     * with the default CPU-only reader; the first delivered image of
     * the disarmed session persists the verdict, so later cold starts
     * skip the stillborn attempt entirely. Fires before the compat
     * escalation: the usage axis resolves before the plan axis.
     */
    internal fun shouldDisarmVfGpuReaderTrial(
        failures: Int,
        deliveredImages: Int,
        trialArmed: Boolean
    ): Boolean = trialArmed && deliveredImages == 0 &&
        failures >= RAW_PREVIEW_COMPAT_ESCALATION_FAILURES

    /**
     * Preview-remedy refusal: the persisted ISP verdict forced a preview combo,
     * which then delivered zero RAW buffers (results still flow). The combo the
     * verdict bought is the broken axis, so drop the verdict and retry raw-only
     * (terminal, mirrors the plan-time fall-through flip) instead of letting
     * per-rebuild resets loop the same FULL session forever — field log: fresh
     * Motorola Signature cam 2 stuck on ZSL warming, buffered 0/12 (2026-12-13).
     * Fires after the GPU-trial disarm had its rebuild: if the CPU reader also
     * starves under the preview combo, the verdict itself is refused.
     */
    internal fun shouldRefusePreviewRemedy(
        failures: Int,
        deliveredImages: Int,
        previewVerdictNeeded: Boolean
    ): Boolean = previewVerdictNeeded && deliveredImages == 0 &&
        failures >= RAW_PREVIEW_COMPAT_ESCALATION_FAILURES

    /**
     * Allocator probe usage for the GPU-reader trial: exactly the trial
     * reader usage plus the camera-write producer bit, so a refusal
     * means the trial allocation itself is unbackable (a looser
     * superset would risk false refusals that wrongly disarm a working
     * trial). No GPU_DATA_BUFFER: unproven need, extra refusal surface.
     */
    internal fun gpuReaderProbeUsage(): Long =
        HardwareBuffer.USAGE_CPU_READ_OFTEN or HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or
            GRALLOC_USAGE_HW_CAMERA_WRITE

    /**
     * RAW rows the GPU may read as a plain buffer. Adreno's GLES takes camera buffers as storage buffers only
     * with this bit; it read RAW16 and RAW10 exactly on Adreno 750, 830, 840 and PowerVR D (Test Lab, 2026-12-23).
     * MT6878's gralloc refuses it, and Mali reads the CPU-only buffers anyway.
     */
    internal const val DATA_READER_USAGE = HardwareBuffer.USAGE_CPU_READ_OFTEN or HardwareBuffer.USAGE_GPU_DATA_BUFFER

    /** Allocator probe of [DATA_READER_USAGE] with the camera as the writer. */
    internal fun dataReaderProbeUsage(): Long = withCameraWrite(DATA_READER_USAGE)

    internal fun withCameraWrite(usage: Long): Long = usage or GRALLOC_USAGE_HW_CAMERA_WRITE

    /**
     * Stillborn-in-compat escalation: the compat rebuild already proved
     * request toggles cannot revive this session, so a RAW stream that
     * still delivers zero buffers advances the session fallback ladder
     * (direct-physical route, then degraded combos) instead of parking
     * on a black viewfinder. Fires only after the same cheap
     * request-level retry the compat escalation allows, and never while
     * buffers flow (a rendering problem) or past the last combo.
     */
    internal fun shouldAdvanceStillbornSessionLadder(
        failures: Int,
        deliveredImages: Int,
        compatMode: Boolean,
        altRouteAvailable: Boolean,
        comboIndex: Int,
        comboCount: Int
    ): Boolean = compatMode && deliveredImages == 0 &&
        failures >= RAW_PREVIEW_COMPAT_ESCALATION_FAILURES &&
        (altRouteAvailable || comboIndex + 1 < comboCount)

    /**
     * Next-lens fallback after [android.hardware.camera2.CameraManager.openCamera]
     * rejects an open ID as an unknown device. Rejection is deterministic
     * per open ID, so every candidate whose route opens through a rejected
     * ID is skipped together (composite siblings sharing one logical
     * camera die with it); unresolvable candidates are skipped as well.
     * Null means no fallback remains and the open must surface a terminal
     * state instead of retrying.
     */
    internal fun nextLensAfterOpenRejected(
        candidates: List<String>,
        rejectedOpenIds: Set<String>,
        openIdOf: (String) -> String?
    ): String? = candidates.firstOrNull { id ->
        val openId = openIdOf(id)
        openId != null && openId !in rejectedOpenIds
    }

    /**
     * A rejection is only denylist-worthy when the ID never opened: an ID
     * that opened before and now reports unknown-device means the camera
     * service hiccuped (in the field log every lens failed within 2 ms),
     * so the caller retries instead of excluding a healthy lens.
     *
     * The same holds for any ID shortly after a device error or disconnect
     * ([msSinceDeviceFault] below [HAL_RESTART_GRACE_MS]): the camera
     * provider is restarting and reports every ID unknown, including ones
     * this run never opened (field log 2026-10-29: a HAL fault on 6/3, then
     * 9 rejected 0.4 s later and persisted DEAD for every 9/x route).
     */
    internal fun shouldDenylistOnOpenRejected(
        openId: String,
        openedOnceOpenIds: Set<String>,
        msSinceDeviceFault: Long? = null
    ): Boolean {
        if (msSinceDeviceFault != null && msSinceDeviceFault in 0 until HAL_RESTART_GRACE_MS) return false
        return openId !in openedOnceOpenIds
    }

    /** Request-level recoveries before a stream that had been delivering rebuilds its session. */
    internal const val STALLED_SESSION_FAILURES = 2
    /** Session rebuilds for a stalled stream before giving up; a stable stream earns them back. */
    internal const val STALLED_SESSION_REBUILDS = 2
    /** RAW images after a recovery that prove it worked; one late in-flight frame does not. */
    internal const val RECOVERED_IMAGES = 3
    /** RAW images in one session that prove the stream stable. */
    internal const val STABLE_STREAM_IMAGES = 60

    /**
     * A stream that delivered buffers and then stopped: the stillborn rules above never fire for it, and
     * new requests alone cannot revive a stuck HAL, so after [STALLED_SESSION_FAILURES] the session is rebuilt.
     */
    internal fun shouldRebuildStalledSession(failures: Int, deliveredImages: Int, rebuilds: Int): Boolean =
        deliveredImages > 0 && failures >= STALLED_SESSION_FAILURES && rebuilds < STALLED_SESSION_REBUILDS

    /**
     * RAW-only streams that stop after the first image, whatever the request: OnePlus Nord CE 2 Lite (2026-12-24,
     * nine set-ups compared) streams only with a preview target next to the RAW. The same session again cannot
     * help, so after one request-level retry the preview is tried, once per lens.
     */
    internal fun shouldTryPreviewForStalledRaw(
        failures: Int, deliveredImages: Int, hasPreview: Boolean, previewAvailable: Boolean, tried: Boolean
    ): Boolean = !hasPreview && previewAvailable && !tried && failures >= 1 && deliveredImages in 1..RECOVERED_IMAGES

    /** Window after a device error/disconnect in which open rejections are transient. */
    internal const val HAL_RESTART_GRACE_MS = 15_000L

    /** The camera answered with another shutter time than asked, one that fits into a 30 fps frame. */
    fun ignoredExposure(wantNs: Long?, gotNs: Long): Boolean =
        wantNs != null && wantNs in 1L..33_333_333L && gotNs.toDouble() / wantNs !in 0.85..1.18
}
