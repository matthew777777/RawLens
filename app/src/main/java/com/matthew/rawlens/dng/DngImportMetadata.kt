// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import androidx.exifinterface.media.ExifInterface

internal fun DngImportReader.Image.frameMetadata(exif: ExifInterface): RawFrameMetadata {
    // Linear merges may carry these in the image directory (TIFF/EP) and have no EXIF block.
    fun tag(id: Int)=tags[id]?.firstOrNull()?.takeIf { it.isFinite() && it>0 }
    val full=IntRectSnapshot(0,0,width,height)
    val focal=exif.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0.0).takeIf { it>0 }?.toFloat()
    val color=CameraColorRepair.ofDng(CameraColorRepair.StaticColor(matrix(50721),matrix(50722),matrix(50723),matrix(50724),
        matrix(50964),matrix(50965),tags[50778]?.first()?.toInt(),tags[50779]?.first()?.toInt()),
        exif.getAttribute(ExifInterface.TAG_MODEL)?.trim(),focal)
    return RawFrameMetadata(
        cameraId="imported-linear-dng",timestampNanos=0L,frameNumber=0L,
        imageWidth=width,imageHeight=height,imageCrop=full,rawPlaneCount=1,
        rawPlaneRowStride=width*6,rawPlanePixelStride=6,exifOrientation=orientation,
        sensorOrientationDegrees=0,sensitivityIso=exif.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY,0).takeIf { it>0 } ?: tag(34855)?.toInt(),
        exposureTimeNanos=exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME,0.0).let { if(it>0) it else tag(33434) }?.let { (it*1e9).toLong() },
        frameDurationNanos=null,rollingShutterSkewNanos=null,cfaPattern=pattern ?: BayerPattern.RGGB,
        rawDevelopmentUnsupportedReason=null,blackLevels=ImmutableFloatValues(floatArrayOf(0f,0f,0f,0f)),
        blackLevelSource=BlackLevelSource.STATIC,whiteLevel=1f,whiteLevelSource=WhiteLevelSource.STATIC,
        pixelArraySize=width to height,activeArray=full,preCorrectionActiveArray=full,rawCropRegion=null,
        bufferGeometry=RawBufferGeometry.Supported(0,0,RawCrop(0,0,width,height),"imported-linear-dng"),
        lensShadingAlreadyApplied=true,lensShadingMap=null,hotPixels=emptyList(),wbGains=null,
        neutralColorPoint=tags[50728]?.let { require(it.size==3); ImmutableDoubleValues(it) },
        colorCorrectionTransform=null,colorMatrix1=color.colorMatrix1,colorMatrix2=color.colorMatrix2,
        cameraCalibration1=color.calibration1,cameraCalibration2=color.calibration2,
        forwardMatrix1=color.forwardMatrix1,forwardMatrix2=color.forwardMatrix2,
        referenceIlluminant1=color.illuminant1,referenceIlluminant2=color.illuminant2,
        noiseProfile=null,sensorPixelMode=null,rawBinningFactorUsed=false,activePhysicalCameraId=null,
        aperture=exif.getAttributeDouble(ExifInterface.TAG_F_NUMBER,0.0).let { if(it>0) it else tag(33437) }?.toFloat(),
        focalLengthMm=focal)
}
