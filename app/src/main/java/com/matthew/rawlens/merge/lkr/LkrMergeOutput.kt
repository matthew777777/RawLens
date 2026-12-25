// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.content.Context

/** DNG / JPEG tail for sharp merges outside the ZSL and offline-take paths (200 MP and full-size bursts). */
internal object LkrMergeOutput {
    fun save(context: Context, merged: MfsrMerge.MfsrResult, mfsr: MfsrSettings, frames: List<RawFrameMetadata>,
             referenceSelection: String, outputFormat: CaptureFormat, jpeg: JpegOutputSettings,
             development: RawDevelopmentSettings, captureTime: Long, typeSuffix: String,
             provenanceEngine: MfsrEngine = MfsrEngine.LKR): List<String> {
        val provenance = sharpMergeProvenance(merged, mfsr.copy(engine = provenanceEngine), frames.size, frames, referenceSelection)
        val out = ArrayList<String>()
        if (outputFormat.includesDng) {
            merged.rgb.rewind()
            out += LinearRgbDngSaver(context).saveLinearRgbStriped(merged.width, merged.height,
                merged.rgb.asFloatBuffer(), merged.refMetadata, provenance, captureId = captureTime,
                gps = null, white = merged.hdrWhite)
        }
        if (outputFormat.includesJpeg || !outputFormat.includesDng) {
            val developer = RawDevelopmentCoordinator(context)
            try {
                merged.rgb.rewind()
                val developed = developer.developMfsrJpeg(merged.rgb, merged.width, merged.height,
                    merged.refMetadata, development, jpeg,
                    hdrWhite = if (merged.hdrBracket) merged.hdrWhite else 1f, highlightsRebuilt = merged.highlightsRebuilt)
                try {
                    out += JpegSaver(context).save(developed, merged.refMetadata, null,
                        captureTimeMillis = captureTime, typeSuffix = typeSuffix, gps = null,
                        description = LinearRgbDngWriter.provenanceBlock(provenance))
                } finally { developed.bitmap.recycle(); developed.gainmap?.recycle() }
            } catch (failure: Throwable) {
                // The merged DNG is already in the gallery: the caller sees one output fewer, not a failed merge.
                if (out.isEmpty()) throw failure
                android.util.Log.e("RawLensCamera", "LK-R merge: DNG saved, JPEG failed", failure)
            } finally { developer.close() }
        }
        return out
    }
}
