// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.app.*
import android.content.*
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.*
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.text.SimpleDateFormat
import java.util.Locale

/** One job per shared development-executor turn, keeping camera allocation peaks serialized. */
class DevelopQueueService : Service() {
    private val executor=PhotoDevelopmentExecutor(1)
    @Volatile private var ending=false
    private var wake: PowerManager.WakeLock?=null
    override fun onBind(intent: Intent?) = null
    override fun onCreate() {
        super.onCreate()
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL,Localization.text("Develop queue"),NotificationManager.IMPORTANCE_LOW))
        promote("Preparing export…")
        wake=getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"$packageName:develop-queue")
            .apply { acquire(6*60*60*1000L) }
    }
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if(intent?.action==PAUSE) { stopRequested=true; if(!running) stopSelf() }
        else if(!running) { running=true;stopRequested=false;next() }
        return START_NOT_STICKY
    }
    private fun promote(message: String) {
        val open=PendingIntent.getActivity(this,2,Intent(this,DevelopQueueActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val pause=PendingIntent.getService(this,3,Intent(this,DevelopQueueService::class.java).setAction(PAUSE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val note=Notification.Builder(this,CHANNEL).setSmallIcon(R.drawable.ic_tune)
            .setContentTitle(Localization.text("Develop queue")).setContentText(Localization.text(message)).setContentIntent(open)
            .setOngoing(true).setOnlyAlertOnce(true).addAction(Notification.Action.Builder(null,Localization.text("Stop after current"),pause).build()).build()
        if(Build.VERSION.SDK_INT>=35) startForeground(ID,note,ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
        else if(Build.VERSION.SDK_INT>=34) startForeground(ID,note,ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(ID,note)
    }
    private fun next() {
        val item=if(stopRequested || ending) null else DevelopQueue.claimNext(this)
        if(item==null) { running=false;stopSelf();return }
        executor.execute {
            val cache=File(cacheDir,"develop-queue-${item.id}.dng")
            // ADPF: background batch export, so ask the OS to favor efficiency
            // (API 35) and keep the phone cool for the next capture.
            val powerHint=AdpfHint.create(this,DEVELOP_HINT_NS).apply { preferPowerEfficiency(true) }
            try {
                DevelopQueueLook.ensureSeeded(this)
                val format = DevelopQueueLook.format(this)
                check(format != DevelopedFormat.JXL || NativeJxlEncoder.isAvailable()) {
                    "JXL encoding is unavailable in this build. Select JPEG to retry."
                }
                DevelopQueue.update(this,item.copy(state="Developing",detail="Reading DNG…"))
                promote(item.name)
                contentResolver.openInputStream(Uri.parse(item.uri))?.use { input ->
                    cache.outputStream().use { output ->
                        val block=ByteArray(65536);var total=0L
                        while(true) {
                            val count=input.read(block);if(count<0) break
                            total+=count;require(total<=512L*1024*1024) { "DNG exceeds 512 MB import limit" }
                            output.write(block,0,count)
                        }
                    }
                } ?: error("Cannot open source. Import it again to renew access.")
                val exif=ExifInterface(cache)
                val image=DngImportReader.read(cache)
                val sourceMetadata = image.frameMetadata(exif)
                val metadata = sourceMetadata.copy(exifOrientation = item.rotation.applyTo(sourceMetadata.exifOrientation))
                val look = DevelopQueueLook.settings(this).copy(photoLut = PhotoLutSelection(applicationContext).current())
                val queueExposure = DevelopQueueLook.exposureEv(this)
                val baseline=image.tags[50730]?.first() ?: 0.0
                val settings=RawDevelopmentSettings(exposureEv=queueExposure+if(image.pattern!=null) baseline else 0.0,
                    baselineExposureEv=if(image.pattern==null) baseline else 0.0,
                    adaptiveExposureStrength=if(look.adaptiveExposureAuto) 1f else 0f,
                    adaptiveExposureTuning=AdaptiveExposureTuning.fromOutputSettings(look))
                DevelopQueue.update(this,item.copy(state="Developing",detail="Developing ${image.width} × ${image.height}…"))
                val time = parseCaptureTime(exif, item.name)
                val sourceCamera = exif.getAttribute(ExifInterface.TAG_MAKE) to exif.getAttribute(ExifInterface.TAG_MODEL)
                var outputUri: Uri? = null
                val developer = RawDevelopmentCoordinator(this)
                try {
                    val cfa = image.pattern?.let { pattern ->
                        val values = FloatArray(image.width * image.height)
                        image.rgb.asFloatBuffer().get(values)
                        UnpackedRawCfa(image.width, image.height, pattern, values,
                            RawCrop(0, 0, image.width, image.height))
                    }
                    when (format) {
                        DevelopedFormat.JXL -> {
                            val jxl = MergeScreenSettings.jxl(DevelopQueueLook.prefs(this))
                            val developed = if (cfa == null) {
                                developer.developMfsrJxl(image.rgb, image.width, image.height, metadata, settings, look, jxl)
                            } else {
                                developer.developCfaJxl(cfa, metadata, settings, look, jxl)
                            }
                            JxlSaver(this).save(developed, metadata, null, captureTimeMillis = time,
                                typeSuffix = "DEVELOPED", subfolder = "Developed", sourceCamera = sourceCamera,
                                onPublished = { outputUri = it })
                        }
                        DevelopedFormat.JPEG -> {
                            val developed = if (cfa == null) {
                                developer.developMfsrJpeg(image.rgb, image.width, image.height, metadata, settings, look)
                            } else {
                                developer.developCfaJpeg(cfa, metadata, settings, look)
                            }
                            try {
                                JpegSaver(this).save(developed, metadata, null, captureTimeMillis = time,
                                    typeSuffix = "DEVELOPED", subfolder = "Developed",
                                    description = "RawLens development queue\nSource: ${item.name}\nTone mapper: ${look.toneMapper.label}\n" +
                                        "Automatic exposure: ${look.adaptiveExposureAuto}\nExposure compensation: $queueExposure EV\n",
                                    sourceCamera = sourceCamera, onPublished = { outputUri = it })
                            } finally {
                                developed.bitmap.recycle()
                                developed.gainmap?.recycle()
                            }
                        }
                    }
                } finally {
                    developer.close()
                }
                DevelopQueue.update(this, item.copy(state = "Exported", detail = "${format.label} saved",
                    output = requireNotNull(outputUri).toString()))
            } catch(failure: Exception) {
                Log.w("DevelopQueue","Export failed for ${item.name}",failure)
                DevelopQueue.update(this,item.copy(state="Failed",detail=failure.message ?: "Export failed"))
            } finally { cache.delete();powerHint.close() }
            next()
        }
    }
    override fun onTimeout(startId: Int,fgsType: Int) { stopRequested=true;stopSelf() }
    override fun onDestroy() {
        ending=true;stopRequested=true;running=false
        wake?.let { if(it.isHeld) it.release() };wake=null
        executor.shutdown()
        super.onDestroy()
    }
    private fun parseCaptureTime(exif: ExifInterface,name: String): Long {
        val date=exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
        if(date!=null) runCatching { SimpleDateFormat("yyyy:MM:dd HH:mm:ss",Locale.US).parse(date)?.time }.getOrNull()?.let { return it }
        val stamp=Regex("(\\d{8}_\\d{6})").find(name)?.value
        if(stamp!=null) runCatching { SimpleDateFormat("yyyyMMdd_HHmmss",Locale.US).parse(stamp)?.time }.getOrNull()?.let { return it }
        return System.currentTimeMillis()
    }
    companion object {
        private const val DEVELOP_HINT_NS=10_000_000_000L
        private const val CHANNEL="develop_queue"
        private const val ID=1003
        private const val PAUSE="com.matthew.rawlens.PAUSE_DEVELOP_QUEUE"
        @Volatile var running=false;private set
        @Volatile var stopRequested=false;private set
        fun start(context: Context) { context.startForegroundService(Intent(context,DevelopQueueService::class.java)) }
        fun pause() { stopRequested=true }
    }
}
