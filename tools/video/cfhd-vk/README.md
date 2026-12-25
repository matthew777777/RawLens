# cfhd-vk: CineForm (CFHD) encoder, CPU reference + Vulkan compute

CineForm is another video format made for editing. This folder has our encoder in two versions: a simple one for the CPU, to check against, and a fast one for the GPU.

Design and status: DESIGN.md. Format sources: GoPro CineForm SDK
(https://github.com/gopro/cineform-sdk, Apache-2.0 OR MIT); cfhd_tables.h is
generated from it.

- `cfhd_ref.{h,cpp}`: CPU reference encoder, intra YUV 4:2:2 10-bit;
  `writeHeaders()` = every tag word from the band body sizes (shared with the GPU host).
- `wavelet.comp`, `entropy.comp` (count / scan / zero / lowpass / write),
  `build_spv.sh outDir`: Vulkan shaders.
- `cfhd_encoder.{h,cpp}`: Vulkan library; `cfhd_vk.cpp`: CLI
  (`cfhd_vk in.yuv W H QUALITY out [shaderDir] [repeats] [frames] [p210]`,
  frames > 1 writes a .mov, `CFHD_CAP=bytes` = starting output capacity).
  Output == `cfhd_cli enc ... 4096 [p210]` byte for byte.
- `build_app_spv.sh`: rebuilds the app's SPIR-V (app/src/main/assets/spirv/cfhd).
- `phone.sh [workDir] [repeats]`: NDK build, push, phone GPU == Mac CPU bytes,
  per-pass GPU timing on an adb phone (set ANDROID_SERIAL with two devices).
- `mov_writer.h`: minimal QuickTime writer (CFHD video track).
- `cfhd_cli.cpp`: `enc` (one sample), `mov` (N frames), `wrap` (sample -> .mov).
- `cfhd_model.py` / `cfhd_parse.py`: numpy model + stream parser/band decoder
  used to pin the maths to the SDK (run with /usr/bin/python3, needs numpy).
- `sdk_tool.cpp`, `dump_tables.c`: build against the SDK (x86_64 only).
- `check.sh`: SDK byte parity (if `CFHD_SDK`/`CFHD_SDK_BUILD` set) + ffmpeg
  decode, chunked == whole, PSNR floors, GPU == CPU bytes (KosmicKrisp from the
  Vulkan SDK in ~/VulkanSDK, override with VULKAN_SDK / VK_DRIVER_FILES;
  `CFHD_NO_GPU=1` skips).

SDK build (Apple silicon, runs under Rosetta):
    git clone --depth 1 https://github.com/gopro/cineform-sdk sdk
    cmake -S sdk -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 && make -C build -j4
    CFHD_SDK=$PWD/sdk CFHD_SDK_BUILD=$PWD/build ./check.sh
