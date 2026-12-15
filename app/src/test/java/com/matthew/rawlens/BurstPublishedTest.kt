// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentResolver
import android.database.Cursor
import android.net.Uri
import android.provider.MediaStore
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.mockito.Mockito.mock
import org.mockito.Mockito.`when`

class BurstPublishedTest {
    private fun cursorFor(names: List<String>, sizes: List<Long>, datesSecs: List<Long>): Cursor {
        val cursor = mock(Cursor::class.java)
        `when`(cursor.getColumnIndex(MediaStore.Video.Media._ID)).thenReturn(0)
        `when`(cursor.getColumnIndex(MediaStore.Video.Media.DISPLAY_NAME)).thenReturn(1)
        `when`(cursor.getColumnIndex(MediaStore.Video.Media.SIZE)).thenReturn(2)
        `when`(cursor.getColumnIndex(MediaStore.Video.Media.DATE_MODIFIED)).thenReturn(3)
        val moves = List(names.size + 1) { it < names.size }
        `when`(cursor.moveToNext()).thenReturn(moves[0], *moves.drop(1).toTypedArray())
        `when`(cursor.getString(1)).thenReturn(names[0], *names.drop(1).toTypedArray())
        `when`(cursor.getLong(0)).thenReturn(101L, *List(names.size - 1) { 102L + it }.toTypedArray())
        `when`(cursor.getLong(2)).thenReturn(sizes[0], *sizes.drop(1).toTypedArray())
        `when`(cursor.getLong(3)).thenReturn(datesSecs[0], *datesSecs.drop(1).toTypedArray())
        return cursor
    }

    private fun resolverWith(cursor: Cursor?): ContentResolver {
        val resolver = mock(ContentResolver::class.java)
        `when`(
            resolver.query(
                org.mockito.ArgumentMatchers.any(),
                org.mockito.ArgumentMatchers.any(),
                org.mockito.ArgumentMatchers.any(),
                org.mockito.ArgumentMatchers.any(),
                org.mockito.ArgumentMatchers.any()
            )
        ).thenReturn(cursor)
        return resolver
    }

    @Test fun publishedListsBurstTakes() {
        val cursor = cursorFor(
            listOf("IMG_20260926_010000_000_BURST.craw", "IMG_20260926_020000_000_BURST.craw"),
            listOf(1000L, 2000L),
            listOf(100L, 200L)
        )
        org.mockito.Mockito.mockStatic(MediaStore.Files::class.java).use { media ->
            media.`when`<Uri> { MediaStore.Files.getContentUri("external") }.thenReturn(mock(Uri::class.java))
            val rows = BurstMergeTakes.loadPublished(resolverWith(cursor)) { _, _ -> mock(Uri::class.java) }
            assertEquals(2, rows.size)
            assertEquals("IMG_20260926_010000_000_BURST.craw", rows[0].displayName)
            assertEquals(1000L, rows[0].sizeBytes)
            assertEquals(100_000L, rows[0].lastModified)
            assertEquals(2000L, rows[1].sizeBytes)
        }
    }

    @Test fun publishedQueriesFilesCollectionForNonVideoCraw() {
        val filesUri = mock(Uri::class.java)
        org.mockito.Mockito.mockStatic(MediaStore.Files::class.java).use { media ->
            media.`when`<Uri> { MediaStore.Files.getContentUri("external") }.thenReturn(filesUri)
            val resolver = resolverWith(cursorFor(
                listOf("IMG_20260926_010000_000_BURST.craw"), listOf(1000L), listOf(100L)))
            val rows = BurstMergeTakes.loadPublished(resolver) { _, _ -> mock(Uri::class.java) }
            assertEquals(1, rows.size)
            org.mockito.Mockito.verify(resolver).query(
                org.mockito.ArgumentMatchers.eq(filesUri),
                org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any(),
                org.mockito.ArgumentMatchers.any(), org.mockito.ArgumentMatchers.any())
        }
    }

    @Test fun grantedBurstFolderListsUnindexedCraw() {
        val tree = mock(Uri::class.java)
        val children = mock(Uri::class.java)
        val document = mock(Uri::class.java)
        val cursor = mock(Cursor::class.java)
        val docId = "primary:DCIM/RawLens/Bursts/IMG_BURST.craw"
        `when`(cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_DOCUMENT_ID)).thenReturn(0)
        `when`(cursor.getColumnIndexOrThrow(android.provider.DocumentsContract.Document.COLUMN_DISPLAY_NAME)).thenReturn(1)
        `when`(cursor.getColumnIndex(android.provider.DocumentsContract.Document.COLUMN_SIZE)).thenReturn(2)
        `when`(cursor.getColumnIndex(android.provider.DocumentsContract.Document.COLUMN_LAST_MODIFIED)).thenReturn(3)
        `when`(cursor.moveToNext()).thenReturn(true, false)
        `when`(cursor.getString(0)).thenReturn(docId)
        `when`(cursor.getString(1)).thenReturn("IMG_BURST.craw")
        `when`(cursor.getLong(2)).thenReturn(1234L)
        `when`(cursor.getLong(3)).thenReturn(5678L)
        org.mockito.Mockito.mockStatic(android.provider.DocumentsContract::class.java).use { docs ->
            docs.`when`<String> { android.provider.DocumentsContract.getTreeDocumentId(tree) }
                .thenReturn("primary:DCIM/RawLens/Bursts")
            docs.`when`<Uri> { android.provider.DocumentsContract.buildChildDocumentsUriUsingTree(tree, "primary:DCIM/RawLens/Bursts") }
                .thenReturn(children)
            docs.`when`<Uri> { android.provider.DocumentsContract.buildDocumentUriUsingTree(tree, docId) }
                .thenReturn(document)
            val rows = BurstMergeTakes.loadPublishedTree(resolverWith(cursor), tree)
            assertEquals(1, rows.size)
            assertEquals(document, rows.single().uri)
            assertEquals(1234L, rows.single().sizeBytes)
            assertEquals(5678L, rows.single().lastModified)
        }
    }

    @Test fun publishedSkipsNonBurstNames() {
        val cursor = cursorFor(
            listOf("notes.txt", "IMG_20260926_010000_000_BURST.craw"),
            listOf(10L, 1000L),
            listOf(1L, 100L)
        )
        org.mockito.Mockito.mockStatic(MediaStore.Files::class.java).use { media ->
            media.`when`<Uri> { MediaStore.Files.getContentUri("external") }.thenReturn(mock(Uri::class.java))
            val rows = BurstMergeTakes.loadPublished(resolverWith(cursor)) { _, _ -> mock(Uri::class.java) }
            assertEquals(1, rows.size)
            assertEquals("IMG_20260926_010000_000_BURST.craw", rows[0].displayName)
        }
    }

    @Test fun publishedEmptyWhenQueryFails() {
        assertTrue(BurstMergeTakes.loadPublished(resolverWith(null)).isEmpty())
    }

    @Test fun restageCopiesToStage() {
        val payload = closedBytes(frames = 4)
        val uri = mock(Uri::class.java)
        val resolver = mock(ContentResolver::class.java)
        `when`(resolver.openInputStream(uri)).thenReturn(ByteArrayInputStream(payload))
        val stage = Files.createTempDirectory("rawlens-restage").toFile()
        val published = PublishedTake("IMG_20260926_010000_000_BURST.craw", payload.size.toLong(), 0L, uri)
        val staged = BurstMergeTakes.restage(resolver, published, stage)
        assertEquals(File(stage, published.displayName).absolutePath, staged.absolutePath)
        assertTrue(staged.isFile)
        assertEquals(payload.size.toLong(), staged.length())
        // Restaged file is a valid staged take.
        assertEquals(listOf(staged), BurstCrawStore.stagedBursts(stage))
    }

    @Test fun restageRejectsNonBurstName() {
        val resolver = mock(ContentResolver::class.java)
        val stage = Files.createTempDirectory("rawlens-restage-bad").toFile()
        try {
            BurstMergeTakes.restage(
                resolver, PublishedTake("notes.txt", 10L, 0L, mock(Uri::class.java)), stage)
            fail("expected IllegalArgumentException")
        } catch (expected: IllegalArgumentException) {
        }
    }

    private fun closedBytes(frames: Int): ByteArray {
        return CrawFormat.closedStub(frames, ByteArray(64) { it.toByte() })
    }
}
