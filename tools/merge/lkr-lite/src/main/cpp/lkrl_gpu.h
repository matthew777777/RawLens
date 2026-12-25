// SPDX-License-Identifier: Apache-2.0
#pragma once

// Minimal Vulkan compute layer for the LK-Reloaded solver.
//
// Device/queue come from sr-pipeline's srp::Context (shared, linked from
// libsrpipeline). Unlike srp::SrpDispatchGroups (fence per dispatch), work
// here is RECORDED: pipelines and descriptor sets are created once per tile
// plan, many dispatches go into one command buffer with compute->compute
// barriers, and the host waits once per submit. Buffers are persistently
// mapped (device-local + host-visible when the heap offers it: unified
// memory on Apple and Mali).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

namespace srp {
struct Context;
}

namespace lkrl {

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* map = nullptr;
  size_t bytes = 0;
  uint32_t type = 0;        // memory type (Gpu::alloc)
  bool cached = false;      // host-cached memory (CPU reads fast); may be non-coherent
  bool coherent = true;
  // Gpu::image: a 2D array image in place of the buffer (buf and map stay null), read through a sampler or written as a storage image
  VkImage img = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  template <class T> T* as() const { return static_cast<T*>(map); }
};

struct Pipeline {
  VkShaderModule mod = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  mutable VkPipeline pipe = VK_NULL_HANDLE;   // null until the first dispatch when made with Gpu::lazyPipelines on
  uint32_t nbind = 0;
  uint32_t push = 0;
  uint32_t sampled = 0, stored = 0;   // bit i: binding i is a sampled / a storage image
  bool lazy = false;
  bool made() const { return pipe != VK_NULL_HANDLE || lazy; }   // usable (compiled, or will be on first use)
};

// CPU wall times: fence wait includes GPU execution and must not be added to
// timestamp shader time. Totals across independent workers overlap in wall time.
struct GpuStats {
  uint64_t allocations = 0, allocated_bytes = 0, live_bytes = 0, peak_bytes = 0;
  uint64_t pipelines = 0, sets = 0, submissions = 0, dispatches = 0, copies = 0;
  double alloc_ms = 0, pipeline_ms = 0, sets_ms = 0, record_ms = 0;
  double queue_ms = 0, wait_ms = 0, coherency_ms = 0, query_ms = 0;
};

class Gpu {
 public:
  Gpu();
  ~Gpu();
  bool ok() const { return dev_ != VK_NULL_HANDLE && !hung_; }
  bool hung() const { return hung_; }
  // unet_conv's 2 x 2 form unsafe here (the solver uses UNET_SAFE): Qualcomm driver < 0700 (Zenfone 9 0615 hung), or a
  // hang this driver had before (RecordVulkanNetHang).
  bool storage16() const { return storage16_; }   // half floats in storage buffers
  bool vkNetUnsafe() const { return vk_net_unsafe_ || HangCount() > 0; }
  // GPU hangs seen in this process (any Gpu; the JNI merge retries once on a fresh device after one).
  static int HangCount();   // a submission timed out or the device was lost (submit)
  // Compiled pipelines are shared by every Gpu of the process; with a file they also survive it
  // (the app passes one in its code cache directory). Call before creating a Gpu.
  static void SetPipelineCacheFile(const std::string& path);
  std::string info() const;

  // host_read: the CPU reads this buffer (prior input, results): prefer a
  // HOST_CACHED memory type. Device-local host-visible memory is uncached for
  // the CPU on Mali, where CPU reads are an order of magnitude slower.
  Buffer alloc(size_t bytes, bool host_read = false);
  // Android: a storage buffer on an AHardwareBuffer (BLOB) shared with another device (LiteRT NPU, zero copy).
  // Empty Buffer when the device lacks VK_ANDROID_external_memory_android_hardware_buffer. free() releases it.
  Buffer importAhwb(void* ahardware_buffer, size_t bytes);
  void free(Buffer& b);
  // A device-only image, always in the GENERAL layout (the full barrier after each dispatch covers it). Empty on failure.
  // Mali's texture unit works beside its load/store unit, which bounds the buffer passes: textureGather reads 4 exact texels at once.
  Buffer image(uint32_t w, uint32_t h, uint32_t layers, VkFormat format);
  // One memory seen as a buffer (written, a whole vec4 = 4 texels per store) and as a linear 2D texture (read through the texture unit):
  // storage images take one store per texel. Row pitch in bytes. Vulkan "Memory Aliasing": a linear image in the GENERAL layout and a
  // buffer read the same bytes the same way. Empty where the device cannot sample linear images of this format.
  Buffer linearTexture(uint32_t w, uint32_t h, VkFormat format, size_t* row_pitch);
  // An existing buffer's memory read as a linear 2D texture, rows packed: nothing is copied, and the buffer stays as it is (written by
  // shaders or the host). Free it like a buffer; the memory stays with its owner. Empty where the device needs another row pitch, a larger
  // allocation or another memory type.
  Buffer textureOf(const Buffer& b, uint32_t w, uint32_t h, VkFormat format, size_t texel_bytes);
  // Runs f when this Gpu goes away, while the device still works: for objects that outlive a merge but hold this
  // Gpu's buffers (LK-R v2's tile graphs). Whatever is still allocated after that is freed and reported by ~Gpu:
  // memory left to vkDestroyDevice stays with the process on Mali.
  void atDestroy(std::function<void()> f) { at_destroy_.push_back(std::move(f)); }

  Pipeline pipeline(const uint32_t* spv, size_t spv_bytes, uint32_t nbind, uint32_t push_bytes,
                    uint32_t sampled = 0, uint32_t stored = 0);
  // On: pipeline() leaves the shader compile to the first dispatch (a graph with ~100 shaders uses ~30 of them per schedule).
  bool lazyPipelines = false;
  bool bad_pipe_ = false;   // a shader failed to compile at its first dispatch
  int failed_pipelines = 0; // shaders this driver refused so far
  bool compile(const Pipeline& p);
  void destroy(Pipeline& p);
  // One descriptor set per (pipeline, buffer tuple); lives until resetSets().
  VkDescriptorSet set(const Pipeline& p, std::initializer_list<const Buffer*> bufs);
  void resetSets();

  // Recording. begin() opens the command buffer; dispatch() appends a
  // dispatch followed by a full compute barrier; submit() waits.
  void begin();
  void dispatch(const Pipeline& p, VkDescriptorSet s, const void* push,
                uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
  void copy(const Buffer& src, const Buffer& dst, size_t bytes);
  void fill(const Buffer& dst, uint32_t value);
  bool submit();
  int last_error = 0;   // VkResult of the last failed submit (wait: 1000 + result)          // end + submit + wait; false on device error
  uint64_t dispatches() const { return ndispatch_; }
  // GPU timestamp profiling per pipeline (ms accumulated over submits).
  void profile(bool on);
  bool profiling() const { return qpool_ != VK_NULL_HANDLE; }
  const GpuStats& stats() const { return stats_; }
  std::string profileReport() const;

 private:
  void barrier();
  srp::Context* ctx_ = nullptr;
  bool hung_ = false;
  bool vk_net_unsafe_ = false;
  bool storage16_ = false;
  uint32_t vendor_ = 0, driver_ = 0;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cmd_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  VkPipelineCache pcache_ = VK_NULL_HANDLE;
  int cfa_spec_[3] = {0, 0, 0};   // block-CFA add-on: shift, dx, dy (specialization constants 900-902)
 public:
  // Block-CFA data (Quad: shift 1, 4x4: shift 2): pipelines created after this read each sample's colour
  // from its block (lite_common.glsl dataChannel). 0, 0, 0 = Bayer (no specialization, as before).
  void setCfaBlock(int shift, int dx, int dy) { cfa_spec_[0] = shift; cfa_spec_[1] = dx; cfa_spec_[2] = dy; }
  int cfaShift() const { return cfa_spec_[0]; }
 private:   // seeded from / saved to a process-wide blob
  VkPhysicalDeviceMemoryProperties memprops_{};
  bool recording_ = false;
  double record_start_ms_ = 0;
  GpuStats stats_;
  std::vector<std::function<void()>> at_destroy_;
  std::unordered_map<VkBuffer, Buffer> live_;           // everything alloc / importAhwb handed out
  std::unordered_map<VkPipeline, Pipeline> live_pipes_;
  std::unordered_map<VkImage, Buffer> live_images_;
  std::vector<VkImage> new_images_;   // not yet in the GENERAL layout
  std::vector<VkImage> kept_images_;   // textureOf
  VkSampler nearest_ = VK_NULL_HANDLE;
  void layoutNewImages();
  std::vector<Buffer> noncoherent_;   // flushed before / invalidated after each submit
  uint64_t ndispatch_ = 0;
  VkQueryPool qpool_ = VK_NULL_HANDLE;
  float ts_period_ns_ = 1.0f;
  uint32_t nq_ = 0;
  std::vector<const Pipeline*> qwho_;
  std::vector<std::pair<const Pipeline*, double>> prof_;
  std::vector<int> profn_;   // dispatch count per prof_ entry
};

// Vulkan conv hang record (Adreno, lkrl_unet.cpp defines it; the Apache-only v2 build: v2_solver.cpp, no record).
void RecordVulkanNetHang(unsigned vendor, unsigned driver);
bool VulkanNetHangRecorded(unsigned vendor, unsigned driver);

}  // namespace lkrl
