// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// hdrplus_oracle <input-dir> <out.f32> <Fast|HQ> <Off|LinearFullRange> <strength>
// Writes Burst Photo's merged frame (float32, raw units, before its output gain).
import Foundation
import Metal

let a = CommandLine.arguments
oracleDir = a[1]
let meta = readMeta()
let urls = (0..<meta.count).map { URL(fileURLWithPath: "/oracle/frame\($0).dng") }
let started = Date()
_ = try perform_denoising(image_urls: urls, progress: ProcessingProgress(),
                          merging_algorithm: a[3] == "HQ" ? "Higher quality" : "Fast",
                          noise_reduction: Double(a[5])!, exposure_control: a[4], out_dir: "/oracle/out/", tmp_dir: "/oracle/tmp/")
let tex = last_texture!
let bytes = tex.width * tex.height * 4
let buf = device.makeBuffer(length: bytes, options: .storageModeShared)!
let cb = command_queue.makeCommandBuffer()!
let blit = cb.makeBlitCommandEncoder()!
blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
          sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1), to: buf, destinationOffset: 0,
          destinationBytesPerRow: tex.width * 4, destinationBytesPerImage: bytes)
blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()
try Data(bytes: buf.contents(), count: bytes).write(to: URL(fileURLWithPath: a[2]))
print("oracle: \(tex.width)x\(tex.height) N=\(meta.count) wall \(Date().timeIntervalSince(started)) s")
