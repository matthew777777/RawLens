// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.Point
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.media.Image
import android.os.Build
import android.util.Rational
import android.util.Size

/** A defensive immutable wrapper for metadata arrays supplied by the camera HAL. */
class ImmutableFloatValues(values: FloatArray) {
    private val data = values.copyOf()
    val size: Int get() = data.size
    operator fun get(index: Int): Float = data[index]
    fun toFloatArray(): FloatArray = data.copyOf()
    fun toList(): List<Float> = data.toList()
}

class ImmutableDoubleValues(values: DoubleArray) {
    private val data = values.copyOf()
    val size: Int get() = data.size
    operator fun get(index: Int): Double = data[index]
    fun toDoubleArray(): DoubleArray = data.copyOf()
}

data class IntPointSnapshot(val x: Int, val y: Int)

data class LensShadingSnapshot(
    val rows: Int,
    val columns: Int,
    /** R, G-even, G-odd, B gain factors in Camera2 map order. */
    val gains: ImmutableFloatValues
)

enum class BlackLevelSource { DYNAMIC, STATIC, MISSING, SAMPLED, USER_OVERRIDE }
enum class WhiteLevelSource { DYNAMIC, STATIC, MISSING, SAMPLED, USER_OVERRIDE }

/**
 * Frozen metadata from the exact TotalCaptureResult paired to one RAW_SENSOR Image timestamp.
 * No HAL-owned mutable array, Rect, Point, matrix, or map escapes this boundary.
 */
data class RawFrameMetadata(
    val cameraId: String,
    val timestampNanos: Long,
    val frameNumber: Long,
    val imageWidth: Int,
    val imageHeight: Int,
    val imageCrop: IntRectSnapshot,
    val rawPlaneCount: Int,
    val rawPlaneRowStride: Int?,
    val rawPlanePixelStride: Int?,
    val exifOrientation: Int,
    val sensorOrientationDegrees: Int,
    val sensitivityIso: Int?,
    val exposureTimeNanos: Long?,
    val frameDurationNanos: Long?,
    val rollingShutterSkewNanos: Long?,
    val cfaPattern: BayerPattern?,
    val rawDevelopmentUnsupportedReason: String?,
    val blackLevels: ImmutableFloatValues?,
    val blackLevelSource: BlackLevelSource,
    val whiteLevel: Float?,
    val whiteLevelSource: WhiteLevelSource,
    val pixelArraySize: Pair<Int, Int>?,
    val activeArray: IntRectSnapshot?,
    val preCorrectionActiveArray: IntRectSnapshot?,
    val rawCropRegion: IntRectSnapshot?,
    val bufferGeometry: RawBufferGeometry,
    val lensShadingAlreadyApplied: Boolean,
    val lensShadingMap: LensShadingSnapshot?,
    val hotPixels: List<IntPointSnapshot>,
    val wbGains: ImmutableFloatValues?,
    val neutralColorPoint: ImmutableDoubleValues?,
    val colorCorrectionTransform: ImmutableDoubleValues?,
    val colorMatrix1: ImmutableDoubleValues?,
    val colorMatrix2: ImmutableDoubleValues?,
    val cameraCalibration1: ImmutableDoubleValues?,
    val cameraCalibration2: ImmutableDoubleValues?,
    val forwardMatrix1: ImmutableDoubleValues?,
    val forwardMatrix2: ImmutableDoubleValues?,
    val referenceIlluminant1: Int?,
    val referenceIlluminant2: Int?,
    val noiseProfile: ImmutableDoubleValues?,
    val sensorPixelMode: Int?,
    val rawBinningFactorUsed: Boolean?,
    val activePhysicalCameraId: String?,
    val afState: Int? = null,
    val aeState: Int? = null,
    val lensState: Int? = null,
    val quadBayer: Boolean = false,
    /** f-number at capture (LENS_APERTURE); feeds EXIF FNumber/ApertureValue. Null when unreported. */
    val aperture: Float? = null,
    /** Focal length in mm (LENS_FOCAL_LENGTH); feeds EXIF FocalLength. Null when unreported. */
    val focalLengthMm: Float? = null,
    /** Focus distance in meters (1/LENS_FOCUS_DISTANCE); feeds EXIF SubjectDistance. Null at infinity/unknown. */
    val focusDistanceM: Float? = null,
    /** True when the flash fired for this frame (FLASH_STATE); feeds EXIF Flash. Null when unknown. */
    val flashFired: Boolean? = null,
    /**
     * Camera2 stream format of the frame (`RAW_SENSOR` unless a packed
     * session was chosen). Defaults to `RAW_SENSOR` so every existing
     * construction keeps meaning "unpacked 16-bit".
     */
    val rawImageFormat: Int = android.graphics.ImageFormat.RAW_SENSOR,
    /** Capture controls, retained for delayed/offline writers; states are not modes. */
    val aeMode: Int? = null,
    val awbMode: Int? = null,
    val exposureCompensationEv: Double? = null,
    val digitalZoomRatio: Float? = null,
    /** Derived device/lens description using the optical 35 mm equivalent and aperture. */
    val lensModel: String? = null,
    /** Device manufacturer used as the inferred lens make; no optical supplier claim. */
    val lensMake: String? = null,
    /** EXIF min/max focal length and maximum apertures, only for a declared fixed lens. */
    val lensSpecification: ImmutableDoubleValues? = null,
    val compositeSourceCount: Int? = null,
    val compositeUsedCount: Int? = null,
    /**
     * True when [neutralColorPoint]/[wbGains] are a gray-world estimate from
     * the frame because the HAL ran no AWB ([RawWhiteBalanceFallback]). The
     * platform DngCreator would write the HAL's NaN neutral, so DNG saves
     * route to TinyDNG, which writes these values.
     */
    val whiteBalanceFallback: Boolean = false,
    /** Sensor limit used to distinguish analog from digital noise gain. */
    val maxAnalogSensitivityIso: Int? = null,
    /** Manual ISO past the sensor max ([DigitalGain]); 1 = none. */
    val digitalGain: Float = 1f,
    /** Verified session-specific geometry; independent of the vendor's stale mode/result tags. */
    val sensorReadoutProfile: String? = null,
    /** Paired physical capture calibration, in pre-correction active-array coordinates. */
    val lensIntrinsics: ImmutableFloatValues? = null,
    /** Camera2 LENS_DISTORTION (k1,k2,k3,p1,p2), never the deprecated radialDistortion. */
    val lensDistortion: ImmutableFloatValues? = null,
    /** Crop mode factor carried with the frame (paths without live capture metadata); 0 = look it up ([OutputCrop]). */
    val outputCrop: Float = 0f
) {
    /**
     * This frame's metadata for a merge whose output is linear RGB: no Quad mosaic is left, so the flag and the
     * develop refusal that comes with it both go (other refusal reasons stay).
     */
    fun withoutQuadMosaic(): RawFrameMetadata = if (!quadBayer) this else copy(quadBayer = false,
        rawDevelopmentUnsupportedReason = rawDevelopmentUnsupportedReason
            ?.takeUnless { it == RawBayerLayout.QUAD_REQUIRES_DEMOSAIC })

    fun normalizationOrNull(): RawNormalization? {
        val pattern = cfaPattern ?: return null
        val black = blackLevels?.toList() ?: return null
        val white = whiteLevel ?: return null
        return runCatching { RawNormalization(pattern, black, white) }.getOrNull()
    }
}

private fun physicalCaptureResults(result: TotalCaptureResult): Map<String, CaptureResult> = runCatching {
    if (Build.VERSION.SDK_INT >= 31) result.physicalCameraTotalResults
    else {
        @Suppress("DEPRECATION")
        result.physicalCameraResults
    }
}.getOrDefault(emptyMap())

internal fun physicalCaptureResult(result: TotalCaptureResult, physicalId: String?): CaptureResult? =
    physicalId?.let { physicalCaptureResults(result)[it] }

object RawFrameMetadataFactory {
    /**
     * Physical-result routing contract (the `captureValue` routing pattern).
     * An output binding takes precedence over the logical camera's active ID.
     * If that sensor's result is missing, callers fall back to the logical result.
     */
    internal fun selectPhysicalResultId(
        activePhysicalId: String?,
        availableIds: Set<String>,
        boundPhysicalId: String? = null
    ): String? = (boundPhysicalId ?: activePhysicalId)?.takeIf { it in availableIds }

    /** The physical-result id [capture] would pick for [result], for preview-side caches. */
    fun previewPhysicalId(result: TotalCaptureResult, boundPhysicalId: String?): String? =
        selectPhysicalResultId(result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID),
            physicalCaptureResults(result).keys, boundPhysicalId)

    fun capture(
        cameraId: String,
        image: Image,
        characteristics: CameraCharacteristics,
        result: TotalCaptureResult,
        exifOrientation: Int,
        levelOverrides: DngMetadataOverrides = DngMetadataOverrides(),
        boundPhysicalId: String? = null
    ): RawFrameMetadata = capture(cameraId, RawImageView.of(image), characteristics, result,
        exifOrientation, levelOverrides, boundPhysicalId = boundPhysicalId)

    /** [capture] over a live or staged RAW plane ([BufferedRawFrame.view]). */
    internal fun capture(
        cameraId: String,
        image: RawImageView,
        characteristics: CameraCharacteristics,
        result: TotalCaptureResult,
        exifOrientation: Int,
        levelOverrides: DngMetadataOverrides = DngMetadataOverrides(),
        vendorFullResolution: Boolean = false,
        boundPhysicalId: String? = null,
        cfaOverride: Int? = null,
        /** Manual WB: camera-space neutral / RGGB gains to override the HAL's reported white. */
        wbNeutralOverride: DoubleArray? = null,
        wbGainsOverride: FloatArray? = null,
        /** The photo came from a session of its own, see [StillAwbRepair.heldFor]. */
        ownSession: Boolean = false
    ): RawFrameMetadata {
        val cfaValue = cfaOverride ?: characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
        val cfaResult = runCatching { cfaValue?.let(BayerPattern::fromCamera2) }
        val cfa = cfaResult.getOrNull()

        // An explicitly bound output can differ from the logical camera's active sensor.
        val logicalActiveId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
        val physicalResults = physicalCaptureResults(result)
        val physicalId = selectPhysicalResultId(logicalActiveId, physicalResults.keys, boundPhysicalId)
        val physical = physicalResults[physicalId]
        fun <T> sensorKey(key: CaptureResult.Key<T>): T? = physical?.get(key) ?: result.get(key)
        // Plain sRGB matrices (OPPO Find X9 Ultra, Pixels up to the 7 series) would render faded colour.
        val staticColor = CameraColorRepair.of(characteristics, sensorKey(CaptureResult.COLOR_CORRECTION_TRANSFORM)
            .toImmutableDoubles()?.toDoubleArray())

        // Lapis DCG14 stores RAW14 with its own levels while the HAL still reports the 10-bit ones
        // (see LapisRootSession.storageWhite). Only frames whose own samples pass 10 bits take the
        // storage levels: the mode switch still delivers a few 10-bit frames, and 1024 / 16383 on
        // those would read every pixel as below black.
        val levelSample = image.buffer?.let { buffer ->
            DngLevelRepair.sample(buffer, image.rowStride, image.pixelStride, image.width, image.height)
        }
        val lapisDcg = LapisRootSession.spec(characteristics)?.dcg == true &&
            (levelSample == null || levelSample.max > 1023)
        val dcgBlack = if (lapisDcg) FloatArray(4) { LapisRootSession.storageBlack(characteristics, it).toFloat() } else null
        val dynamicBlack = dcgBlack ?: sensorKey(CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL)
            ?.takeIf { it.size == 4 && it.all(Float::isFinite) }
        val staticBlack = characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)
            ?.let { pattern -> FloatArray(4) { index ->
                pattern.getOffsetForIndex(index and 1, index shr 1).toFloat()
            } }
        val reportedBlackSource = when {
            levelOverrides.blackLevels != null -> BlackLevelSource.USER_OVERRIDE
            dynamicBlack != null -> BlackLevelSource.DYNAMIC
            staticBlack != null -> BlackLevelSource.STATIC
            else -> BlackLevelSource.MISSING
        }

        val dynamicWhite = (if (lapisDcg) LapisRootSession.storageWhite(characteristics)?.toFloat() else null)
            ?: sensorKey(CaptureResult.SENSOR_DYNAMIC_WHITE_LEVEL)?.takeIf { it > 0 }?.toFloat()
        val staticWhite = characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL)
            ?.takeIf { it > 0 }?.toFloat()
        val (reportedBlack, reportedWhite) = levelOverrides.captureSensorLevels(
            dynamicBlack ?: staticBlack, dynamicWhite ?: staticWhite
        )
        val reportedWhiteSource = when {
            levelOverrides.whiteLevel != null -> WhiteLevelSource.USER_OVERRIDE
            dynamicWhite != null -> WhiteLevelSource.DYNAMIC
            staticWhite != null -> WhiteLevelSource.STATIC
            else -> WhiteLevelSource.MISSING
        }

        // Missing/insane pairs (Vivo X300 Ultra default mode: white=0
        // placeholders or white <= black) would fail the save or write a
        // black DNG. Sample the frame's own bytes instead; the tags stay
        // self-consistent with the payload. Sane HALs never sample.
        val sampled = if (DngLevelRepair.needsRepair(reportedBlack, reportedWhite)) levelSample else null
        val repaired = sampled?.let(DngLevelRepair::repair)
        // DCG / deeper storage on any phone: 10- or 12-bit levels reported for a 12- or 14-bit payload
        // (samples past the reported white) scale up by the matching power of two. User overrides and
        // device profiles (levelOverrides) win; a repaired pair already came from the samples.
        val deeper = if (repaired == null && levelOverrides.blackLevels == null &&
            levelOverrides.whiteLevel == null && reportedBlack != null && reportedWhite != null) {
            levelSample?.let { DngLevelRepair.deeperStorage(reportedBlack, reportedWhite, it) }
        } else null
        if (deeper != null) {
            android.util.Log.i("RawLensLevels", "DEEPER_STORAGE route=$cameraId frame=${result.frameNumber} " +
                "reported=${reportedBlack?.joinToString()}/$reportedWhite -> ${deeper.first.joinToString()}/${deeper.second} " +
                "sampleMax=${levelSample?.max}")
        }
        val black = repaired?.first ?: deeper?.first ?: reportedBlack
        val white = repaired?.second ?: deeper?.second ?: reportedWhite
        val blackSource = if (repaired != null || deeper != null) BlackLevelSource.SAMPLED else reportedBlackSource
        val whiteSource = if (repaired != null || deeper != null) WhiteLevelSource.SAMPLED else reportedWhiteSource

        if (levelOverrides.blackLevels != null || levelOverrides.whiteLevel != null) {
            android.util.Log.i("RawLensLevels", "CAPTURE_LEVELS route=$cameraId frame=${result.frameNumber} " +
                "black=${black?.joinToString()} source=$blackSource white=$white source=$whiteSource " +
                "halWhite=${dynamicWhite ?: staticWhite}")
        }

        val fullSize = if (vendorFullResolution || image.binned) Size(image.width, image.height) else null
        val pixelSize = fullSize ?: characteristics.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val imageCrop = image.cropRect.snapshot()!!
        val plane = image.buffer?.takeIf { image.planeCount == 1 }
        // The vendor stream is configured at full resolution while standard
        // Camera2 characteristics can still describe the binned photo mode.
        val fullArray = fullSize?.let { IntRectSnapshot(0, 0, it.width, it.height) }
        val activeArray = fullArray ?: characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE).snapshot()
        val preCorrection = fullArray ?: characteristics
            .get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE).snapshot()
        val rawCrop = if (Build.VERSION.SDK_INT >= 34) {
            sensorKey(CaptureResult.SCALER_RAW_CROP_REGION).snapshot()
        } else null
        val geometry = RawBufferGeometry.resolve(
            image.width,
            image.height,
            rawCrop,
            preCorrection,
            pixelSize?.width,
            pixelSize?.height,
            imageCrop
        )

        val lensMap = sensorKey(CaptureResult.STATISTICS_LENS_SHADING_CORRECTION_MAP)
            ?.let { map ->
                val factors = FloatArray(map.gainFactorCount)
                map.copyGainFactors(factors, 0)
                val lens = LensShadingAuto.lensOf(cameraId, result.get(CaptureResult.SENSOR_TIMESTAMP))
                LensShadingAuto.logMap("still", lens, map, "ae=${result.get(CaptureResult.CONTROL_AE_MODE)} " +
                    "iso=${sensorKey(CaptureResult.SENSOR_SENSITIVITY)} ns=${sensorKey(CaptureResult.SENSOR_EXPOSURE_TIME)} " +
                    "black=${black?.joinToString()} white=$white")
                // Pre-shaded RAW detection (white corners from a double correction), on the map as returned.
                if (plane != null && cfaValue != null && black != null && white != null && !image.binned) runCatching {
                    LensShadingAuto.observe(lens, factors, map.rowCount, map.columnCount, plane,
                        image.rowStride, image.pixelStride, image.width, image.height, cfaValue,
                        black.average().toFloat(), white.toFloat())
                }
                LensShadingAuto.apply(lens, factors)
                LensShadingStrength.scale(factors)
                LensShadingSnapshot(map.rowCount, map.columnCount, ImmutableFloatValues(factors))
            }
        val hotPixels = sensorKey(CaptureResult.STATISTICS_HOT_PIXEL_MAP)
            ?.map { it.snapshot() }.orEmpty()
        val reportedGains = sensorKey(CaptureResult.COLOR_CORRECTION_GAINS)?.let {
            ImmutableFloatValues(floatArrayOf(it.red, it.greenEven, it.greenOdd, it.blue))
        }
        val reportedNeutral = sensorKey(CaptureResult.SENSOR_NEUTRAL_COLOR_POINT)?.toDoubleValues()
        val awbMode = if (result.get(CaptureResult.CONTROL_MODE) == CaptureResult.CONTROL_MODE_OFF) 0
            else sensorKey(CaptureResult.CONTROL_AWB_MODE)
        // Xiaomi tele stills return AWB still SEARCHING with a stale neutral (StillAwbRepair):
        // estimate from this frame's RAW like a missing AWB; the converged preview is the backup.
        val stillAwbUnsettled = StillAwbRepair.unsettled(awbMode, sensorKey(CaptureResult.CONTROL_AWB_STATE))
        val awbMissing = RawWhiteBalanceFallback.halAwbMissing(
            reportedNeutral?.toDoubleArray(), reportedGains?.toFloatArray())
        // Never a NaN into a DNG: the writers refuse it and the photo would be lost.
        val usableNeutral = RawWhiteBalanceFallback.usableNeutral(reportedNeutral?.toDoubleArray())
        val heldAwb = if (ownSession && wbNeutralOverride == null && wbGainsOverride == null) StillAwbRepair.heldFor(
            cameraId, physicalId, awbMode, sensorKey(CaptureResult.SENSOR_TIMESTAMP)) else null
        val fallbackNeutral = if (heldAwb == null && (awbMissing || stillAwbUnsettled) &&
            cfaValue != null && black != null && white != null && plane != null
        ) {
            runCatching {
                RawWhiteBalanceFallback.estimatePhoto(plane, image.format, image.rowStride, image.pixelStride,
                    image.width, image.height, cfaValue, black, white,
                    RawWhiteBalanceFallback.locusFor(characteristics),
                    RawWhiteBalanceFallback.exposureEv100(sensorKey(CaptureResult.SENSOR_EXPOSURE_TIME),
                        LapisRootSession.realIso(characteristics, sensorKey(CaptureResult.SENSOR_SENSITIVITY)), sensorKey(CaptureResult.LENS_APERTURE)))
            }.getOrNull()
        } else null
        val previewAwb = heldAwb ?: if (fallbackNeutral == null && stillAwbUnsettled) StillAwbRepair.replacementFor(
            cameraId, physicalId, awbMode, sensorKey(CaptureResult.CONTROL_AWB_STATE),
            sensorKey(CaptureResult.SENSOR_TIMESTAMP)) else null
        if (heldAwb != null || stillAwbUnsettled && !awbMissing) {
            android.util.Log.i("RawLensColor", "STILL_AWB_REPAIR route=$cameraId frame=${result.frameNumber} ownSession=$ownSession " +
                "stillNeutral=${reportedNeutral?.toDoubleArray()?.joinToString { "%.4f".format(java.util.Locale.US, it) }} " +
                "rawEstimate=${fallbackNeutral?.joinToString { "%.4f".format(java.util.Locale.US, it) }} " +
                "previewNeutral=${previewAwb?.neutral?.joinToString { "%.4f".format(java.util.Locale.US, it) }}")
        }
        // Auto white only: the user's AutoWbBias taste shift (manual WB is taken as-is).
        val gains = wbGainsOverride?.let(::ImmutableFloatValues)
            ?: (fallbackNeutral?.let { RawWhiteBalanceFallback.gainsFor(it) }
                ?: previewAwb?.gains ?: reportedGains?.toFloatArray())
                ?.let { ImmutableFloatValues(AutoWbBias.gains(characteristics, it)) }
        val neutral = wbNeutralOverride?.let(::ImmutableDoubleValues)
            ?: (fallbackNeutral ?: previewAwb?.neutral ?: usableNeutral)
                ?.let { ImmutableDoubleValues(AutoWbBias.neutral(characteristics, it)) }
        val noise = sensorKey(CaptureResult.SENSOR_NOISE_PROFILE)?.let { pairs ->
            ImmutableDoubleValues(DoubleArray(pairs.size * 2) { index ->
                if (index and 1 == 0) pairs[index / 2].first else pairs[index / 2].second
            })
        }
        val rawBinning = if (Build.VERSION.SDK_INT >= 31) {
            sensorKey(CaptureResult.SENSOR_RAW_BINNING_FACTOR_USED)
        } else null
        val pixelMode = if (Build.VERSION.SDK_INT >= 31) {
            sensorKey(CaptureResult.SENSOR_PIXEL_MODE)
        } else null

        val capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        val groupSize = if (Build.VERSION.SDK_INT >= 31) {
            characteristics.get(CameraCharacteristics.SENSOR_INFO_BINNING_FACTOR)
        } else null
        val groupedBayer = RawBayerLayout.requiresRemosaic(
            rawBinning,
            capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_ULTRA_HIGH_RESOLUTION_SENSOR) == true,
            pixelMode,
            groupSize?.width, groupSize?.height
        )
        val quadBayer = image.quadBayer || (groupedBayer && groupSize?.width == 2 && groupSize.height == 2)
        // Known packed formats carry stride 0 by design; geometry is
        // validated again at decode time, so the gate only refuses packed
        // frames it cannot name. Anything else keeps the 16-bit rules.
        val packedFormat = PackedRawFormat.ofInt(image.format)
        val unsupported = when {
            plane == null -> "RAW_SENSOR must expose exactly one image plane"
            image.pixelStride < 2 && packedFormat == null ->
                "RAW_SENSOR pixel stride cannot hold a 16-bit sample"
            packedFormat != null && (image.width % 4 != 0 || image.rowStride < packedFormat.packedRowBytes(image.width)) ->
                "Packed RAW row does not match the image width"
            packedFormat == null && image.rowStride < (image.width - 1) * image.pixelStride + 2 ->
                "RAW_SENSOR row stride is shorter than the image width"
            cfaValue == null -> "Camera2 did not report a CFA arrangement"
            cfaResult.isFailure -> cfaResult.exceptionOrNull()?.message
            geometry is RawBufferGeometry.Unsupported -> geometry.reason
            black == null -> "Camera2 did not report black levels"
            white == null -> "Camera2 did not report a white level"
            quadBayer -> RawBayerLayout.QUAD_REQUIRES_DEMOSAIC
            groupedBayer && (groupSize?.width != 1 || groupSize.height != 1) ->
                "Unsupported or missing RAW CFA group size: $groupSize"
            else -> null
        }

        val metadata = RawFrameMetadata(
            cameraId = cameraId,
            timestampNanos = image.timestamp,
            frameNumber = result.frameNumber,
            imageWidth = image.width,
            imageHeight = image.height,
            imageCrop = imageCrop,
            rawPlaneCount = image.planeCount,
            rawPlaneRowStride = plane?.let { image.rowStride },
            rawPlanePixelStride = plane?.let { image.pixelStride },
            exifOrientation = exifOrientation,
            sensorOrientationDegrees = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0,
            sensitivityIso = LapisRootSession.realIso(characteristics, sensorKey(CaptureResult.SENSOR_SENSITIVITY)),
            maxAnalogSensitivityIso = LapisRootSession.analogIsoMax(characteristics),
            digitalGain = DigitalGain.gainFor(LapisRootSession.realIso(characteristics, sensorKey(CaptureResult.SENSOR_SENSITIVITY)),
                LapisRootSession.isoRange(characteristics)?.upper),
            exposureTimeNanos = sensorKey(CaptureResult.SENSOR_EXPOSURE_TIME),
            frameDurationNanos = sensorKey(CaptureResult.SENSOR_FRAME_DURATION),
            rollingShutterSkewNanos = sensorKey(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW),
            cfaPattern = cfa,
            rawDevelopmentUnsupportedReason = unsupported,
            blackLevels = black?.let(::ImmutableFloatValues),
            blackLevelSource = blackSource,
            whiteLevel = white,
            whiteLevelSource = whiteSource,
            pixelArraySize = pixelSize?.let { it.width to it.height },
            activeArray = activeArray,
            preCorrectionActiveArray = preCorrection,
            rawCropRegion = rawCrop,
            bufferGeometry = geometry,
            // Camera2's returned map is the REMAINING correction even when the
            // sensor applies some shading correction. Do not discard that map.
            lensShadingAlreadyApplied = RawShadingCalibration.alreadyApplied(lensMap, characteristics
                .get(CameraCharacteristics.SENSOR_INFO_LENS_SHADING_APPLIED) == true),
            lensShadingMap = lensMap,
            hotPixels = hotPixels,
            wbGains = gains,
            neutralColorPoint = neutral,
            colorCorrectionTransform = sensorKey(CaptureResult.COLOR_CORRECTION_TRANSFORM)
                .toDoubleValues(),
            colorMatrix1 = staticColor.colorMatrix1,
            colorMatrix2 = staticColor.colorMatrix2,
            cameraCalibration1 = staticColor.calibration1,
            cameraCalibration2 = staticColor.calibration2,
            forwardMatrix1 = staticColor.forwardMatrix1,
            forwardMatrix2 = staticColor.forwardMatrix2,
            referenceIlluminant1 = staticColor.illuminant1,
            referenceIlluminant2 = staticColor.illuminant2,
            noiseProfile = noise,
            sensorPixelMode = pixelMode,
            rawBinningFactorUsed = rawBinning,
            activePhysicalCameraId = boundPhysicalId ?: logicalActiveId,
            afState = sensorKey(CaptureResult.CONTROL_AF_STATE),
            aeState = sensorKey(CaptureResult.CONTROL_AE_STATE),
            lensState = sensorKey(CaptureResult.LENS_STATE),
            quadBayer = quadBayer,
            aperture = sensorKey(CaptureResult.LENS_APERTURE)
                ?.takeIf { it.isFinite() && it > 0f },
            focalLengthMm = sensorKey(CaptureResult.LENS_FOCAL_LENGTH)
                ?.takeIf { it.isFinite() && it > 0f },
            focusDistanceM = sensorKey(CaptureResult.LENS_FOCUS_DISTANCE)
                ?.takeIf { it.isFinite() && it > 0f }?.let { 1f / it },
            flashFired = result.get(CaptureResult.FLASH_STATE)?.let {
                it == CaptureResult.FLASH_STATE_FIRED || it == CaptureResult.FLASH_STATE_PARTIAL
            },
            rawImageFormat = image.format,
            aeMode = if (result.get(CaptureResult.CONTROL_MODE) == CaptureResult.CONTROL_MODE_OFF) 0
                else result.get(CaptureResult.CONTROL_AE_MODE),
            awbMode = if (result.get(CaptureResult.CONTROL_MODE) == CaptureResult.CONTROL_MODE_OFF) 0
                else result.get(CaptureResult.CONTROL_AWB_MODE),
            exposureCompensationEv = result.get(CaptureResult.CONTROL_AE_EXPOSURE_COMPENSATION)?.let { steps ->
                characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
                    ?.toDouble()?.let { steps * it }?.takeIf(Double::isFinite)
            },
            // CONTROL_ZOOM_RATIO is API 30; Android 10 has no zoom-ratio key.
            digitalZoomRatio = (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R)
                result.get(CaptureResult.CONTROL_ZOOM_RATIO) else null)
                ?.takeIf { it.isFinite() && it >= 1f &&
                    capabilities?.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) != true },
            lensIntrinsics = (physical ?: result).get(CaptureResult.LENS_INTRINSIC_CALIBRATION)
                ?.let(::ImmutableFloatValues),
            lensDistortion = (physical ?: result).get(CaptureResult.LENS_DISTORTION)
                ?.let(::ImmutableFloatValues),
            lensMake = LensExifIdentity.make(Build.MANUFACTURER),
            lensModel = LensExifIdentity.model(
                Build.MODEL,
                sensorKey(CaptureResult.LENS_FOCAL_LENGTH),
                characteristics.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width,
                characteristics.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.height,
                sensorKey(CaptureResult.LENS_APERTURE)
                    ?: characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.singleOrNull()
            ),
            lensSpecification = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                ?.singleOrNull()?.takeIf { it.isFinite() && it > 0f }?.let { focal ->
                    characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)
                        ?.filter { it.isFinite() && it > 0f }?.minOrNull()?.let { aperture ->
                            ImmutableDoubleValues(doubleArrayOf(focal.toDouble(), focal.toDouble(),
                                aperture.toDouble(), aperture.toDouble()))
                        }
                },
            whiteBalanceFallback = fallbackNeutral != null || (reportedNeutral != null && usableNeutral == null)
        )
        logColorDiag(cameraId, metadata, physicalId, result)
        return LapisRootSession.normalized(metadata,characteristics)
    }

    private var lastColorDiagCamera: String? = null
    private var lastColorDiagNanos = 0L

    /**
     * One colour line per capture: bursts build metadata for every frame
     * within a few hundred ms, so repeats on the same camera inside
     * [COLOR_DIAG_INTERVAL_NANOS] are dropped. Never fails the save.
     */
    private fun logColorDiag(
        cameraId: String,
        metadata: RawFrameMetadata,
        physicalId: String?,
        result: TotalCaptureResult
    ) {
        val now = System.nanoTime()
        synchronized(this) {
            if (cameraId == lastColorDiagCamera && now - lastColorDiagNanos < COLOR_DIAG_INTERVAL_NANOS) return
            lastColorDiagCamera = cameraId
            lastColorDiagNanos = now
        }
        runCatching {
            val statics = SceneLinearColorMetadata.from(metadata)
            val used = ColorDiagnostics.ResultColor(
                source = (physicalId?.let { "used(phys:$it,per-key logical fallback)" } ?: "used(logical)") +
                    if (metadata.whiteBalanceFallback) "+grayWorldWb" else "",
                gains = metadata.wbGains?.toFloatArray(),
                neutral = metadata.neutralColorPoint?.toDoubleArray(),
                ccm = metadata.colorCorrectionTransform?.toDoubleArray(),
                awbMode = metadata.awbMode,
                awbState = result.get(CaptureResult.CONTROL_AWB_STATE)
            )
            val (physicalHeader, physicalColors) = result.physicalColorDiags()
            Log.i("RawLensColor", ColorDiagnostics.format(
                "CAPTURE color", "$cameraId frame=${metadata.frameNumber} $physicalHeader",
                used, listOf(result.colorDiag("logical")) + physicalColors, statics))
        }.onFailure { Log.w("RawLensColor", "CAPTURE color diag failed: ${it.message}") }
    }

    private const val COLOR_DIAG_INTERVAL_NANOS = 1_500_000_000L

    private fun Rect?.snapshot(): IntRectSnapshot? = this?.let {
        IntRectSnapshot(it.left, it.top, it.right, it.bottom)
    }

    private fun Point.snapshot() = IntPointSnapshot(x, y)

    private fun ColorSpaceTransform?.toDoubleValues(): ImmutableDoubleValues? =
        this.toImmutableDoubles()

    private fun Array<Rational>?.toDoubleValues(): ImmutableDoubleValues? =
        this.toImmutableDoubles()
}

/**
 * Camera2 storage order shared by saves and the WYSIWYG viewfinder: ColorSpaceTransform
 * elements in API order (frozen[column * 3 + row] = getElement(column, row)), converted
 * to mathematical row-major exactly once by [SceneLinearColorProcessor].
 */
internal fun ColorSpaceTransform?.toImmutableDoubles(): ImmutableDoubleValues? = this?.let {
    ImmutableDoubleValues(DoubleArray(9) { index ->
        it.getElement(index / 3, index % 3).toDouble()
    })
}

/**
 * A captured 3x3 ([toImmutableDoubles] above is column-major) in the row-major order of the DNG tags and
 * [DngMetadataOverrides]. Mixing the two wrote transposed matrices: Android refuses such a DNG.
 */
internal fun ImmutableDoubleValues.toRowMajorList(): List<Double> {
    require(size == 9)
    return List(9) { get((it % 3) * 3 + it / 3) }
}

internal fun Array<Rational>?.toImmutableDoubles(): ImmutableDoubleValues? = this?.let {
    ImmutableDoubleValues(DoubleArray(size) { index -> get(index).toDouble() })
}
