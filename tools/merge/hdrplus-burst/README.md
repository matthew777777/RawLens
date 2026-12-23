# HDR+ burst runner (desktop Vulkan)

> See [current repository state](../../../docs/CURRENT_STATE.md) for app integration, current merge names, build requirements and the scope of historical evidence.

Merges a real DNG burst through the exact merge the app ships
(`app/src/main/cpp/hdrplus/`, minus JNI) on desktop Vulkan
(KosmicKrisp on macOS) — the burst-merge workflow: point it at burst
frames, get a merged DNG back. DNG I/O uses the same vendored
tinydng the app uses natively.

## Build and run

```
cmake -S tools/merge/hdrplus-burst -B build/hdrplus-burst -DCMAKE_BUILD_TYPE=Release
cmake --build build/hdrplus-burst
./build/hdrplus-burst/hdrplus_burst app/src/main/assets out.dng [--hq] \
    [--ref i] [--strength f] [--tile-size 16|32] [--search-distance 32|64|128] \
    [--frame-strengths f,f,...] [--crop x,y,w,h] frame0.dng [frame1.dng ...]
```

macOS uses the LunarG Vulkan SDK with the KosmicKrisp driver (`$VULKAN_SDK`, else the newest `~/VulkanSDK`), set up
in `../hdrplus-vulkan.cmake`. Linux uses `find_package(Vulkan)`.

Frames must be 16-bit mono Bayer DNGs (uncompressed or lossless
JPEG) with identical geometry and CFA pattern; 2..64 frames.
`--ref` defaults to the middle frame; `--crop` x/y must be even
(CFA phase preserved). `--frame-strengths` takes one 1..22 strength
per input frame (step-4 per-frame weights; default: uniform
`--strength`); the reference entry is validated but unused.
`--strength-maps` takes a raw little-endian float32 file with N
concatenated row-major mw*mh strength maps (step-4 maps, both paths;
mw/mh cover W/H in 32px blocks); a present map supersedes
frame/global strength per block.

`--brackets` merges frames of different exposure as a bracket (off by default, like the app). `--exposure-off` is
upstream's "Exposure control: Off". `--export-oracle dir`, `--oracle-in dir` and `--out-f32 file` exchange raw frames
and results with `../hdrplus-oracle`; `--repeat n` is for timing.

## Output

16-bit normalized CFA DNG (black 0, white 65535), inheriting the
reference frame's CFA + color metadata (matrices, neutral,
illuminants) and dropping its noise profile (merged noise differs
from any single frame) — the same layout as the app's
`HdrPlusDngWriter`, including its quantization
(`clamp[0,1]*65535`, round half up).

Notes:

- Input black levels come from tinydng's int32 parse, so fractional
  DNG black levels (e.g. 63.75) quantize to whole DN — a sub-DN
  shift, far below the noise floor.
- Exit 0 iff the merge ran, the DNG wrote, and every output sample
  is finite.
