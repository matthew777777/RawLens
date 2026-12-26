// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.hardware.HardwareBuffer

/**
 * GPU and picture-tracking half of stabilization while recording (see
 * [StabLive] for the plan, `vf_vulkan_vf_stab_live.inc` for the host side,
 * `vf_stablive.comp` for the warp). Lives on the record device of [VfVulkan].
 */
internal object VfStabLive {
    /** Pipeline and scratch for one frame size; [full422] = P210 staging, [eightBit] = writes NV12 pictures. Idempotent. */
    external fun initNative(spv: ByteArray, width: Int, height: Int, full422: Boolean, eightBit: Boolean): Int

    /** Warps staging [src] into [dst]; [dstLayout] = [EncoderLayout.strides] of an encoder picture, null = tight like [src]. Sync fd, or a negative code. */
    external fun submitNative(src: HardwareBuffer, dst: HardwareBuffer, yStrideB: Int, uvStrideB: Int, dstLayout: IntArray?, mesh: FloatArray, slot: Int): Int

    /** 0 when the frame is too small to track. One thread at a time per handle. */
    external fun trackerCreate(width: Int, height: Int): Long
    external fun trackerDestroy(handle: Long)
    external fun trackerPoints(handle: Long): FloatArray
    external fun trackerLoad(handle: Long, buffer: HardwareBuffer, yStrideB: Int): Boolean

    /** tx, ty (encode px), roll, log scale, rms, tracked, inliers of the last two loaded frames beyond [pred]; null = no match. */
    external fun trackerMatch(handle: Long, pred: FloatArray): FloatArray?
}
