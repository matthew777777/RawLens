// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Encoded Video on GPUs whose Vulkan refuses every camera buffer while their GLES reads them (Adreno 830: S25,
 * Xiaomi 15). GLES copies the RAW rows into a buffer Vulkan opens, instead of the CPU copying ~21 MB per frame.
 * A driver crash cannot be caught, so only GPUs that ran it on a phone; debug.rawlens.rec_rawgpu 0/1 forces it.
 */
internal object RawGpuCopy {
    /** First frames of a take compared with the CPU's reading. */
    const val CHECKS = 2
    private val PROVEN = Regex("Adreno.* 830\\b")

    fun wanted(gpu: String?, forced: String?): Boolean =
        if (forced == "0" || forced == "1") forced == "1" else gpu != null && PROVEN.containsMatchIn(gpu)
}
