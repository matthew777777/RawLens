// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.ContentResolver
import android.provider.MediaStore
import android.provider.DocumentsContract
import android.net.Uri
import java.io.File

/**
 * Merges-screen listing: staged `_BURST.craw` takes only, never RAW
 * video. Rows carry footer frame counts plus decoded dimensions when
 * the native reader is present; without it (or on a corrupt take) the
 * row still lists with dimensions unknown rather than disappearing.
 */
internal data class BurstTakeRow(
    val file: File,
    val frameCount: Int,
    val fileBytes: Long,
    val lastModified: Long,
    val width: Int?,
    val height: Int?
)

/** A published `_BURST.craw` from the shared library (no local path). */
internal data class PublishedTake(
    val displayName: String,
    val sizeBytes: Long,
    val lastModified: Long,
    val uri: android.net.Uri
)

internal object BurstMergeTakes {
    /** Tree-walk bounds for granted/imported folders (DCIM→RawLens→Bursts = 3). */
    private const val MAX_TREE_DEPTH = 4
    private const val MAX_TREE_DIRS = 512

    fun loadStage(stageDir: File): List<BurstTakeRow> {
        val takes = BurstCrawStore.listTakes(stageDir)
        if (!CrawReader.available) return takes.map { it.toRow(null) }
        return takes.map { take ->
            take.toRow(runCatching { CrawReader.dimsOf(take.file) }.getOrNull())
        }
    }

    /** Published takes visible through any directly readable [dir] (legacy
     *  `DCIM/RawLens/Bursts` and friends). Rows carry real [File]s, so they
     *  merge in place like staged takes; inaccessible dirs list nothing. */
    fun loadDirect(dirs: List<File>): List<BurstTakeRow> =
        dirs.filter { it.isDirectory }
            .flatMap { dir -> loadStage(dir) }
            .distinctBy { it.file.absolutePath }

    /**
     * Published burst takes (`DCIM/RawLens/Bursts`, SAF fallback alike),
     * oldest first. These have no local path, so the merge copies the
     * selected one back into the stage dir first ([restage]).
     *
     * The Video, generic Files and Downloads collections are queried: a
     * `.craw` written by an older install (or copied in through a file
     * manager) may be indexed as a plain file rather than under Video, and
     * takes published without a folder grant land in Downloads
     * (`Download/RawLens/Bursts`, see BurstCrawStore.publishToBursts); a
     * Video-only query then silently misses every take.
     */
    fun loadPublished(
        resolver: ContentResolver,
        uriFor: (Uri?, Long) -> Uri? = { collection, id ->
            collection?.let { Uri.withAppendedPath(it, id.toString()) }
        }
    ): List<PublishedTake> =
        queryMedia(resolver, MediaStore.Video.Media.EXTERNAL_CONTENT_URI, uriFor) +
            queryMedia(resolver, MediaStore.Files.getContentUri("external"), uriFor) +
            queryMedia(resolver, MediaStore.Downloads.EXTERNAL_CONTENT_URI, uriFor)

    private fun queryMedia(
        resolver: ContentResolver,
        collection: Uri?,
        uriFor: (Uri?, Long) -> Uri?
    ): List<PublishedTake> {
        val collection = collection ?: return emptyList()   // null only on host-test stubs
        return try {
            resolver.query(
                collection,
                arrayOf(
                    MediaStore.MediaColumns._ID,
                    MediaStore.MediaColumns.DISPLAY_NAME,
                    MediaStore.MediaColumns.SIZE,
                    MediaStore.MediaColumns.DATE_MODIFIED
                ),
                "${MediaStore.MediaColumns.DISPLAY_NAME} LIKE ?",
                arrayOf("%_BURST.craw"),
                "${MediaStore.MediaColumns.DATE_MODIFIED} ASC"
            )?.use { cursor ->
                val idCol = cursor.getColumnIndex(MediaStore.MediaColumns._ID)
                val nameCol = cursor.getColumnIndex(MediaStore.MediaColumns.DISPLAY_NAME)
                val sizeCol = cursor.getColumnIndex(MediaStore.MediaColumns.SIZE)
                val dateCol = cursor.getColumnIndex(MediaStore.MediaColumns.DATE_MODIFIED)
                if (idCol < 0 || nameCol < 0) return emptyList()
                val out = ArrayList<PublishedTake>()
                while (cursor.moveToNext()) {
                    val name = runCatching { cursor.getString(nameCol) }.getOrNull()
                        ?: continue
                    if (!name.uppercase(java.util.Locale.US).endsWith("_BURST.CRAW")) continue
                    val id = runCatching { cursor.getLong(idCol) }.getOrNull() ?: continue
                    val size = if (sizeCol >= 0) {
                        runCatching { cursor.getLong(sizeCol) }.getOrDefault(0L)
                    } else 0L
                    val modifiedSecs = if (dateCol >= 0) {
                        runCatching { cursor.getLong(dateCol) }.getOrDefault(0L)
                    } else 0L
                    val itemUri = runCatching { uriFor(collection, id) }.getOrNull() ?: continue
                    out += PublishedTake(
                        displayName = name,
                        sizeBytes = size,
                        lastModified = modifiedSecs * 1000,
                        uri = itemUri
                    )
                }
                out
            } ?: emptyList()
        } catch (_: Exception) {
            emptyList()
        }
    }

    /** Read every `_BURST.craw` under a granted tree, without creating folders.
     * Custom CRAW files need not be indexed by MediaStore at all, and a grant
     * may point at `DCIM`, `DCIM/RawLens`, `DCIM/RawLens/Bursts` (any case, from
     * any install), or an arbitrary imported folder — so the walk is recursive
     * (depth ≤ [MAX_TREE_DEPTH], directory visits capped) and case-insensitive
     * rather than assuming one fixed hierarchy.
     */
    fun loadPublishedTree(resolver: ContentResolver, treeUri: Uri): List<PublishedTake> {
        return try {
            data class Entry(val id: String, val take: PublishedTake, val isDir: Boolean)
            fun children(id: String): List<Entry> {
                return resolver.query(
                    DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, id),
                    arrayOf(DocumentsContract.Document.COLUMN_DOCUMENT_ID, DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                        DocumentsContract.Document.COLUMN_MIME_TYPE,
                        DocumentsContract.Document.COLUMN_SIZE, DocumentsContract.Document.COLUMN_LAST_MODIFIED),
                    null, null, null
                )?.use { cursor ->
                    val idCol = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                    val nameCol = cursor.getColumnIndexOrThrow(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                    val mimeCol = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                    val sizeCol = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_SIZE)
                    val dateCol = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_LAST_MODIFIED)
                    buildList {
                        while (cursor.moveToNext()) {
                            val childId = cursor.getString(idCol) ?: continue
                            val name = cursor.getString(nameCol) ?: continue
                            val isDir = mimeCol >= 0 && cursor.getString(mimeCol) ==
                                DocumentsContract.Document.MIME_TYPE_DIR
                            add(Entry(childId, PublishedTake(name,
                                if (sizeCol >= 0) cursor.getLong(sizeCol) else 0L,
                                if (dateCol >= 0) cursor.getLong(dateCol) else 0L,
                                DocumentsContract.buildDocumentUriUsingTree(treeUri, childId)), isDir))
                        }
                    }
                } ?: emptyList()
            }
            val rootId = DocumentsContract.getTreeDocumentId(treeUri)
            val out = ArrayList<PublishedTake>()
            var visited = 0
            val queue = ArrayDeque<Pair<String, Int>>()
            queue.add(rootId to MAX_TREE_DEPTH)
            while (queue.isNotEmpty() && visited < MAX_TREE_DIRS) {
                val (dirId, depth) = queue.removeFirst()
                visited++
                for (entry in children(dirId)) {
                    if (entry.isDir) {
                        if (depth > 0) queue.add(entry.id to depth - 1)
                    } else if (entry.take.displayName.endsWith("_BURST.craw", ignoreCase = true)) {
                        out += entry.take
                    }
                }
            }
            out.distinctBy { it.displayName to it.sizeBytes }
                .sortedBy { it.lastModified }
        } catch (_: Exception) {
            emptyList()
        }
    }

    /**
     * Copies a published take back into [stageDir] so the file-based
     * reader and merge can use it. Reuses an identical staged copy when
     * one already exists. The published original is kept.
     */
    fun restage(resolver: ContentResolver, published: PublishedTake, stageDir: File): File {
        require(published.displayName.uppercase(java.util.Locale.US).endsWith("_BURST.CRAW")) {
            "Not a burst take: ${published.displayName}"
        }
        if (!stageDir.exists() && !stageDir.mkdirs()) {
            throw java.io.IOException("Could not create burst stage")
        }
        val staged = File(stageDir, published.displayName)
        if (staged.isFile && published.sizeBytes > 0 && staged.length() == published.sizeBytes &&
            BurstCrawStore.listTakes(stageDir).any { it.file.absolutePath == staged.absolutePath }
        ) {
            return staged
        }
        (resolver.openInputStream(published.uri)
            ?: throw java.io.IOException("Could not open ${published.displayName}")).use { input ->
            staged.outputStream().use { output -> input.copyTo(output) }
        }
        if (!staged.isFile || staged.length() <= 0) {
            throw java.io.IOException("Restage produced an empty file")
        }
        return staged
    }

    /**
     * Copies one user-picked `_BURST.craw` (file import, Photon-queue style)
     * into [stageDir] so it merges like a staged take. The picked original
     * is kept. Throws on a non-burst name or an unreadable/empty copy.
     */
    fun importTake(resolver: ContentResolver, uri: Uri, stageDir: File): File {
        val name = resolver.query(
            uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null
        )?.use { if (it.moveToFirst()) runCatching { it.getString(0) }.getOrNull() else null }
            ?: uri.lastPathSegment ?: throw java.io.IOException("Picked burst has no name")
        val size = resolver.query(
            uri, arrayOf(android.provider.OpenableColumns.SIZE), null, null, null
        )?.use { if (it.moveToFirst()) runCatching { it.getLong(0) }.getOrDefault(0L) else 0L }
            ?: 0L
        return restage(resolver, PublishedTake(name, size, 0L, uri), stageDir)
    }

    /**
     * Evenly spaced pool indices over [size] frames capped at [max]:
     * live-memory parity for offline merges (the engine input stays the
     * same size as an immediate merge). Returns all indices when the
     * take already fits.
     */
    fun evenSampleIndices(size: Int, max: Int): List<Int> {
        require(size >= 0 && max >= 0) { "Negative pool size $size/$max" }
        if (size <= max || max == 0) return (0 until size).toList()
        if (max == 1) return listOf(size / 2)
        return List(max) { k -> (k.toLong() * (size - 1) / (max - 1)).toInt() }
    }

    private fun BurstCrawStore.BurstTake.toRow(dims: Pair<Int, Int>?): BurstTakeRow =
        BurstTakeRow(file, frameCount, fileBytes, lastModified, dims?.first, dims?.second)
}
