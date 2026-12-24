// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Test

class EncodedRawImportFallbackTest {
    @Test fun importFailureRetriesCurrentFrameAndLatchesForLaterSlots() {
        for (error in listOf(-5, 5)) {
            val fallback = EncodedRawImportFallback()
            var direct = 0
            var uploads = 0
            repeat(6) {
                assertEquals(17, fallback.submit(error, { direct++; error }, { uploads++; 17 }))
            }
            assertEquals(1, direct)
            assertEquals(6, uploads)
        }
    }

    @Test fun validFenceIncludingFdFiveAndOtherErrorsNeverRetry() {
        for (rc in listOf(0, 5, 17, -4, -7, -20)) {
            val fallback = EncodedRawImportFallback()
            assertEquals(rc, fallback.submit(-5, { rc }, { error("unexpected retry") }))
            assertEquals(19, fallback.submit(-5, { 19 }, { error("unexpected latch") }))
        }
    }

    @Test fun planeUploadCopiesOnlyThroughCropBottomPlusMargin() {
        // 4096x3072 plane, 3840x2880 crop at top=96 (F7 Open Gate): copies through row 2992.
        assertEquals(8192 * 2992, planeUploadCopyBytes(8192, 3072, 96, 2880))
        // Full-height crop copies the whole plane.
        assertEquals(8192 * 3072, planeUploadCopyBytes(8192, 3072, 0, 3072))
        // Center 16:9 crop of a 4096x3072 plane: top=384, height=2304 -> rows through 2704.
        assertEquals(8192 * 2704, planeUploadCopyBytes(8192, 3072, 384, 2304))
        // Degenerate crops never exceed the plane nor copy nothing.
        assertEquals(8192 * 3072, planeUploadCopyBytes(8192, 3072, 0, 99999))
        assertEquals(8192, planeUploadCopyBytes(8192, 3072, -50, 10))
    }

    @Test fun uploadFailureDoesNotResumeBrokenCameraImports() {
        val fallback = EncodedRawImportFallback()
        assertEquals(-5, fallback.submit(-5, { -5 }, { -5 }))
        assertEquals(23, fallback.submit(-5, { error("broken import retried") }, { 23 }))
    }
}
