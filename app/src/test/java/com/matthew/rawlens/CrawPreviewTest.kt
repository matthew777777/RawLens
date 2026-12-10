// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class CrawPreviewTest {
    private fun take(name: String) = javaClass.getResourceAsStream("/$name")!!.use { it.readBytes() }

    @Test fun readsTheEmbeddedJpeg() {
        val jpeg = CrawPreview.read(take("preview.craw").inputStream())
        assertNotNull(jpeg)
        assertEquals(listOf(0xff, 0xd8, 0xff, 0xd9), listOf(0, 1, jpeg!!.size - 2, jpeg.size - 1).map { jpeg[it].toInt() and 0xff })
    }

    @Test fun takesWithoutPreviewGiveNull() = assertNull(CrawPreview.read(take("no-preview.craw").inputStream()))

    @Test fun damagedOrForeignFilesGiveNull() {
        val good = take("preview.craw")
        assertNull(CrawPreview.read(good.copyOf().also { it[100] = (it[100] + 1).toByte() }.inputStream()))
        for (n in 0 until 300 step 7) assertNull(CrawPreview.read(good.copyOf(n).inputStream()))
        assertNull(CrawPreview.read(ByteArray(5000) { it.toByte() }.inputStream()))
    }
}
