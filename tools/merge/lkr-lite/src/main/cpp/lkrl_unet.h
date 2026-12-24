// SPDX-License-Identifier: GPL-3.0-or-later
// LK-R Lite learned 2x prior (UNet2x, research/prior/train_unet2x.py) for the in-loop HQS pull.
#pragma once
#include <mutex>
#include <string>
#include <vector>

namespace lkrl {

// Model paths (desktop tools; the app no longer sets any) per scale (1x, 2x; tflite for LiteRT, .bin for
// the CPU network). Env LKRL_UNET_TFLITE / LKRL_UNET_BIN (2x), LKRL_UNET1_TFLITE / LKRL_UNET1_BIN (1x) override.
// UnetDefaultOn(s): the in-loop UNet replaces DCT at this scale when its model is configured (LKRL_UNET=0 off).
void UnetConfigure(int scale, const char* tflite, const char* bin);
bool UnetDefaultOn(int scale);
const char* UnetTflitePath(int scale);
const char* UnetBinPath(int scale);

// Writable app dir for the per-vendor LiteRT dispatch link folder (LkrBridge.nativeSetCacheDir).
void UnetSetCacheDir(const char* dir);
// The LiteRT dispatch folder for this SoC (vendor Dispatch/CompilerPlugin links, QNN libraries on Qualcomm), made on
// first use under the cache dir; for other LiteRT users in the app (the LK-R v2 prior). false + *err = no NPU route.
bool UnetDispatchDir(std::string* dir, std::string* err);
// The lock Lite holds while it sets up LiteRT NPU models: other LiteRT users take it too, so two compiles never overlap.
std::mutex& UnetNpuMutex();
// Starts LiteRT compile + a first run of each configured model in the background: the ~1.4 s warm-up.
void UnetPrewarm();
// Frees the NPU model of the other scale (memory: one model resident during a merge).
void UnetReleaseOther(int scale);

// x = UNet(z) in place: z planar 3 x H x W linear (H, W even). sigma = sqrt(0.18 a) * sigma_scale.
// Backends, first that works: LiteRT CompiledModel on the NPU (Android, LKRL_UNET_TFLITE, libLiteRt.so via
// dlopen, dispatch libraries in LKRL_UNET_DISPATCH_DIR), else the portable CPU network (LKRL_UNET_BIN).
// *device names the backend that ran.
bool UnetApply(int scale, float* z, int H, int W, float noise_a, float sigma_scale, std::string* device, std::string* err,
               const float* ns = nullptr);   // ns: per-pixel noise scale (H x W, lost frames) or null = 1
// 1: UNT1 model (input (sqrt z - 0.5) * 4, constant sigma); 2: UNT2 bias-free model (sqrt z * 4, sigma x per-pixel ns).
int UnetModelVersion(int scale);

// Packed form (GPU pack/unpack, unet_pack.comp / unet_unpack.comp): in NHWC ph x pw x 13, out NHWC ph x pw x 12.
// NPU when the model is exactly ph x pw, else the CPU network.
bool UnetRunPacked(int scale, const float* in, float* out, int ph, int pw, std::string* device, std::string* err);

// Zero copy (Android): the model's packed input size when the LiteRT NPU model is ready; AHardwareBuffer BLOB
// helpers; a run on AHWBs the GPU packs into / unpacks from (Gpu::importAhwb), no host copies.
bool UnetNpuShape(int scale, int* ph, int* pw);
void* UnetAllocAhwb(size_t bytes);
void UnetFreeAhwb(void* ahwb);
bool UnetRunAhwb(int scale, void* in_ahwb, void* out_ahwb, std::string* device, std::string* err);

// Vulkan network (unet_conv.comp): the CPU network's weights in the shader layout, all layers in one array.
// Layer l: weights at off[l] ([co][tap][ci], tap 9 conv / 4 tconv), biases at boff[l]; spec as LoadNet.
struct UnetGpuLayer { int ci, co, stride /* 0 = tconv */, relu, off, boff; };
bool UnetGpuWeights(int scale, std::vector<float>* wb, std::vector<UnetGpuLayer>* layers, std::string* err);

// Learned rejection weights (LK-R refresh, wnet_feat.comp + unet_conv.comp): model path from the app
// (LkrBridge.nativeSetWnet, asset lkr_wnet.bin) or env LKRL_WNET (a path; "0" = off). nullptr = hand rules + rescue.
void WnetConfigure(const char* path);
const char* WnetPath();

// GPU hang record: a hang during a merge (Gpu::submit timed out / device lost) stores this GPU's vendor + driver
// version in the cache dir (lkr_vknet_hang.txt); later Gpus on that driver run unet_conv's UNET_SAFE build
// (Gpu::vkNetUnsafe; the UNet and learned rejection always run, never DCT).
void RecordVulkanNetHang(unsigned vendor, unsigned driver);
bool VulkanNetHangRecorded(unsigned vendor, unsigned driver);

}  // namespace lkrl
