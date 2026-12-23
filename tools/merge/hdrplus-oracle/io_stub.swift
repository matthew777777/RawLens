// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Replaces Burst Photo's DNG SDK layer (io_dng/io_dng_sdk.swift): frames come from an oracle input directory
// (frames.u16 + meta.txt, written by hdrplus_burst --export-oracle), the DNG writer is a no-op. Everything
// else that runs is upstream's own Swift and Metal.
import Foundation
import Metal

final class ImageCacheWrapper: NSObject {}

struct OracleBurst {
    var width = 0, height = 0, count = 0
    var black: [[Int]] = [], white: [Int] = [], isoT: [Double] = [], bias: [Int] = [], color: [[Double]] = []
}
var oracleDir = ""

func readMeta() -> OracleBurst {
    let text = try! String(contentsOfFile: oracleDir + "/meta.txt", encoding: .utf8)
    let rows = text.split(separator: "\n").map { $0.split(separator: " ").map { Double($0)! } }
    var b = OracleBurst()
    b.width = Int(rows[0][0]); b.height = Int(rows[0][1]); b.count = Int(rows[0][2])
    for r in rows[1...] {
        b.black.append(r[0..<4].map { Int($0) }); b.white.append(Int(r[4])); b.isoT.append(r[5])
        b.bias.append(Int(r[6])); b.color.append(Array(r[7..<10]))
    }
    return b
}

func load_images(_ urls: [URL], textureCache: NSCache<NSString, ImageCacheWrapper>) throws
    -> ([MTLTexture], Int, [Int], [[Int]], [Int], [Double], [[Double]]) {
    let b = readMeta()
    let f = FileHandle(forReadingAtPath: oracleDir + "/frames.u16")!
    var textures: [MTLTexture] = []
    for i in 0..<b.count {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Uint, width: b.width, height: b.height, mipmapped: false)
        d.usage = .shaderRead
        let t = device.makeTexture(descriptor: d)!
        t.label = "frame\(i)"
        let data = f.readData(ofLength: b.width * b.height * 2)
        data.withUnsafeBytes { p in
            t.replace(region: MTLRegionMake2D(0, 0, b.width, b.height), mipmapLevel: 0, withBytes: p.baseAddress!, bytesPerRow: b.width * 2)
        }
        textures.append(t)
    }
    return (textures, 2, b.white, b.black, b.bias, b.isoT, b.color)
}

func texture_to_dng(_ t: MTLTexture, _ in_url: URL, _ out_url: URL, _ white_level: Int32) throws {}
func convert_raws_to_dngs(_ urls: [URL], _ conv: String, _ dir: String, _ cache: NSCache<NSString, ImageCacheWrapper>, override_cache: Bool = false) throws -> [URL] { urls }
func trim_disk_cache(cache_dir: String, to_max_size: Double) throws {}

func makeOracleLibrary() -> MTLLibrary {
    let src = try! String(contentsOfFile: ProcessInfo.processInfo.environment["HDRP_ORACLE_METAL"]!, encoding: .utf8)
    return try! device.makeLibrary(source: src, options: nil)
}
