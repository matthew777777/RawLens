// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager

/** Keeps queued photo saves and merges active when their Activity goes into the background. */
class JpegProcessingService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private val handler = Handler(Looper.getMainLooper())
    /** Percent in the notification; null = no bar (nothing that counts its tiles is running). */
    private var shownPercent: Int? = null
    /** The Cancel button is there: a merge waits or runs. */
    private var shownMerges = false
    private val progressTick = object : Runnable {
        override fun run() {
            val percent = LkrMerge.tileProgress()?.let { (it * 100).toInt() }
            val merges = MergeCancel.count > 0
            if (percent != shownPercent || merges != shownMerges) {
                shownPercent = percent
                shownMerges = merges
                runCatching { getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification()) }
            }
            handler.postDelayed(this, PROGRESS_MS)
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        // The foreground-service timeout (~10 s from startForegroundService) kills the process
        // when it fires, so this acknowledgement is the first and only main-thread work here.
        // A rejected promotion (background start, service-type enforcement) stops the service
        // instead of crashing: development still finishes at background priority.
        if (!acknowledgeForeground()) return
        handler.postDelayed(progressTick, PROGRESS_MS)
        wakeLock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "$packageName:jpeg-processing")
            // Bounded so a missed stop (background-start rejection races) can
            // never hold the device awake indefinitely; development of one
            // burst finishes far inside this.
            .apply { acquire(WAKELOCK_TIMEOUT_MS) }
        sampleDiagnosticsAsync("jpeg-service-created")
        DeviceImpactProbe.serviceStarted("jpeg")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Every foreground start must be acknowledged, including a new start delivered
        // to an existing instance. A fast failed job can queue STOP before onCreate runs.
        acknowledgeForeground()
        if (intent?.action == ACTION_STOP) stopSelf(startId)
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        stopSelf()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        handler.removeCallbacks(progressTick)
        DeviceImpactProbe.serviceStopped("jpeg")
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
        sampleDiagnosticsAsync("jpeg-service-destroyed")
        super.onDestroy()
    }

    /**
     * True once this start counts as foreground. Never throws: a rejected promotion stops the
     * service (cancelling the pending timeout) so a backgrounded save degrades instead of dying.
     */
    private fun acknowledgeForeground(): Boolean {
        return try {
            val note = notification()
            if (Build.VERSION.SDK_INT >= 35) {
                startForeground(NOTIFICATION_ID, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(
                    NOTIFICATION_ID,
                    note,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
                )
            } else {
                startForeground(NOTIFICATION_ID, note)
            }
            true
        } catch (failure: RuntimeException) {
            Log.w(TAG, "Foreground promotion rejected; developing without it", failure)
            stopSelf()
            false
        }
    }

    private fun sampleDiagnosticsAsync(label: String) {
        Thread({ MemoryLeakDiagnostics.sample(label) }, "jpeg-service-diag").apply {
            isDaemon = true
            start()
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            Localization.text("Merging and saving"),
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = Localization.text("Shown while RawLens merges, develops and saves photos")
            setShowBadge(false)
        }
        getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    /** Opens the camera, which asks before anything is thrown away. */
    private fun cancelAction(): Notification.Action {
        val ask = Intent(this, MainActivity::class.java).apply {
            action = MainActivity.ACTION_CANCEL_MERGES
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        return Notification.Action.Builder(null, Localization.text("Cancel merges"), PendingIntent.getActivity(
            this, 1, ask, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)).build()
    }

    private fun notification(): Notification {
        val activityIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentIntent = PendingIntent.getActivity(
            this,
            0,
            activityIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_tune)
            .setContentTitle(Localization.text("Merging and saving photos"))
            .setContentText(Localization.text("HDR+, MFSR v2, LK-R v2 and photo saves continue in the background"))
            .setContentIntent(contentIntent)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(Notification.CATEGORY_PROGRESS)
            .apply { shownPercent?.let { setProgress(100, it, false) } }
            .apply { if (shownMerges) addAction(cancelAction()) }
            .build()
    }

    companion object {
        private const val TAG = "JpegProcessingService"
        private const val CHANNEL_ID = "jpeg_processing"
        private const val NOTIFICATION_ID = 1001
        private const val PROGRESS_MS = 1_000L
        private const val ACTION_STOP = "com.matthew.rawlens.STOP_JPEG_PROCESSING"
        /** Bounded by the Android media-processing foreground-service budget. */
        private const val WAKELOCK_TIMEOUT_MS = 6L * 60L * 60L * 1000L

        fun start(context: Context) {
            context.startForegroundService(Intent(context, JpegProcessingService::class.java))
        }

        fun stop(context: Context) {
            // Deliver shutdown after startup on the service main thread. stopService()
            // here can cancel a pending foreground start before it is acknowledged.
            try {
                context.startService(Intent(context, JpegProcessingService::class.java).apply {
                    action = ACTION_STOP
                })
            } catch (failure: RuntimeException) {
                // Ordered delivery is rejected once backgrounded (background-service start
                // limits), which is exactly when this service matters. Release directly
                // instead of leaking a foreground service; when the matching start was
                // also rejected this is a no-op against a service that never ran.
                Log.i(TAG, "Ordered stop rejected; stopping JPEG service directly", failure)
                runCatching {
                    context.stopService(Intent(context, JpegProcessingService::class.java))
                }
            }
        }
    }
}
