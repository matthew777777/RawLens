// SPDX-License-Identifier: Apache-2.0
// MFSRv2 framework (M0 spike S1): typed buffers, compute pipelines, recorded sequences with
// per-node GPU timestamps, and a Kompute-shaped Node<State>/Graph. Pattern-level mimicry of
// PhotonCamera framework/kompute (KomputeNode, TensorPass, GpuTimings); no code copied.
#pragma once

#include "vk_context.hpp"

#include <chrono>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace mfsrv2 {

// Storage buffer. Host-mapped when the device offers a host-visible type (unified memory on
// Mali/Adreno/Apple); otherwise device-local plus a staging copy on upload/download.
class Buffer {
public:
    Buffer(Context& ctx, size_t bytes, const char* name = "", bool cpuReads = false);   // cpuReads: results the CPU works on
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    VkBuffer handle() const { return buf_; }
    size_t bytes() const { return bytes_; }
    const std::string& name() const { return name_; }
    void upload(const void* src, size_t bytes, size_t offset = 0);
    void download(void* dst, size_t bytes, size_t offset = 0);
    void* mapped() const { return mapped_; }                  // null where the CPU cannot see the memory
    // Around direct use of mapped(): before the CPU reads what the GPU wrote, after the CPU wrote.
    void willRead(size_t offset, size_t bytes) const { sync(offset, bytes, true); }
    void wrote(size_t offset, size_t bytes) const { sync(offset, bytes, false); }
    void fillZero();

private:
    void sync(size_t offset, size_t bytes, bool read) const;
    void staged(void* host, size_t bytes, size_t offset, bool up);
    Context& ctx_;
    VkBuffer buf_ = VK_NULL_HANDLE;
    MemoryPool::Block block_;
    void* mapped_ = nullptr;
    bool coherent_ = false;
    size_t bytes_ = 0;
    std::string name_;
};

// 2D image, optimal tiling, always in GENERAL layout (written as a storage image, read as a texture). Counted by the guard.
class Image {
public:
    // layers > 1: a 2D array; written one layer at a time, read as sampler2DArray
    Image(Context& ctx, uint32_t w, uint32_t h, VkFormat format, const char* name = "", uint32_t layers = 1);
    ~Image();
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    VkImageView view(int layer = -1) const { return layer < 0 || layerViews_.empty() ? view_ : layerViews_[(size_t)layer]; }
    uint32_t width() const { return w_; }
    uint32_t height() const { return h_; }

private:
    Context& ctx_;
    uint32_t w_, h_;
    VkImage img_ = VK_NULL_HANDLE;
    VkImageView view_ = VK_NULL_HANDLE;
    std::vector<VkImageView> layerViews_;
    MemoryPool::Block block_;
};

// What a binding holds: a storage buffer, an image to write, or a texture (nearest / linear, border replicated or zero).
struct Res {
    // kBlockMatch: combined image + QCOM block-match sampler; kBmImage / kBmSampler: the same split into a
    // VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM image and a separate sampler (the spec leaves open which drivers want)
    enum Kind { kBuffer, kStore, kNearest, kLinear, kZeroBorder, kBlockMatch, kBmImage, kBmSampler } kind = kBuffer;
    Buffer* buf = nullptr;
    Image* img = nullptr;
    int layer = -1;  // of an array image; -1 = all
    Res(Buffer* b) : buf(b) {}
    Res(Image* i, Kind k, int l = -1) : kind(k), img(i), layer(l) {}
    VkDescriptorType type() const {
        return kind == kBuffer ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : kind == kStore ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
             : kind == kBmImage ? VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM : kind == kBmSampler ? VK_DESCRIPTOR_TYPE_SAMPLER
             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
};

// Compute pipeline: one SPIR-V module, N storage-buffer bindings (set 0, binding i), push
// constants, integer specialisation constants (e.g. workgroup size, feature switches).
class Pipeline {
public:
    Pipeline(Context& ctx, const std::string& spvPath, uint32_t bindings, uint32_t pushBytes,
             const std::map<uint32_t, int32_t>& spec = {}, const std::vector<VkDescriptorType>& types = {});
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    VkPipeline handle() const { return pipe_; }
    VkPipelineLayout layout() const { return layout_; }
    VkDescriptorSetLayout setLayout() const { return dsl_; }
    uint32_t bindings() const { return bindings_; }
    uint32_t pushBytes() const { return push_; }
    const std::string& name() const { return name_; }
    double nsPerGroup = 0;  // measured cost, learned by Sequence; 0 = not known yet

private:
    Context& ctx_;
    VkShaderModule mod_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_ = VK_NULL_HANDLE;
    uint32_t bindings_, push_;
    std::string name_;
};

// One recorded command buffer. Nodes record into it; barriers are explicit (compute->compute
// memory barrier between dependent dispatches). Timestamp scopes give per-node GPU time.
class Sequence {
public:
    explicit Sequence(Context& ctx, uint32_t maxDispatches = 1024, uint32_t maxScopes = 64);
    ~Sequence();
    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;

    void begin();
    // With Context::Options::sliceMs the dispatch is cut into bands of workgroup rows and the sequence into several submissions,
    // each about that long by the measured cost of the pipeline.
    void dispatch(Pipeline& p, const std::vector<Res>& res, const void* push, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

    void barrier();
    void beginScope(const std::string& name);
    void endScope();
    void end();
    // Submit what is left + wait for everything since begin(). Returns wall ms of submit->fence.
    double submitAndWait();
    // The two halves of it: another sequence can be recorded, or the CPU can work, in between.
    void submit();
    double wait();
    bool finished() const;                             // after submit(): wait() would return at once. A lost GPU or one that hangs ends the merge (stuck)
    // GPU ms per scope from the last submit (empty if timestamps unsupported).
    std::vector<std::pair<std::string, double>> scopeTimes() const;
    uint32_t dispatchCount() const { return dispatches_; }
    uint32_t submissions() const { return used_; }

private:
    Context& ctx_;
    void flush();          // submit the recorded part without waiting and go on in the next command buffer
    void open();
    [[noreturn]] void stuck(VkResult r) const;          // reports how far the GPU got
    std::chrono::steady_clock::time_point submitted_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cmds_;
    uint32_t used_ = 0;
    double pendingMs_ = 0;  // estimated GPU time recorded since the last submission
    struct Cost { Pipeline* p; double groups; int dispatches; };
    std::vector<Cost> costs_;  // per scope
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSampler samplers_[4] = {};  // nearest, linear, nearest with zero border, QCOM block match (unnormalised, if supported)
    uint32_t maxScopes_;
    uint32_t dispatches_ = 0;
    std::vector<std::string> scopeNames_;
    int openScope_ = -1;
};

// Kompute-shaped node: one buffer contract, records >=1 dispatch, loops frames internally.
template <class State>
struct Node {
    virtual ~Node() = default;
    virtual const char* name() const = 0;
    virtual void record(Sequence& seq, State& st) = 0;
};

template <class State>
class Graph {
public:
    void add(Node<State>* n) { nodes_.push_back(n); }
    // Records all nodes into one sequence: scope per node, barrier between nodes.
    void record(Sequence& seq, State& st) {
        seq.begin();
        for (size_t i = 0; i < nodes_.size(); ++i) {
            seq.beginScope(nodes_[i]->name());
            nodes_[i]->record(seq, st);
            seq.endScope();
            if (i + 1 < nodes_.size()) seq.barrier();
        }
        seq.end();
    }

private:
    std::vector<Node<State>*> nodes_;
};

std::vector<uint32_t> readSpv(const std::string& path);

}  // namespace mfsrv2
