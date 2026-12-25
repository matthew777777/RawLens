// SPDX-License-Identifier: Apache-2.0
// Device memory in chunks that stay with the process and are handed out again. A new allocation costs about 1 ms per MiB on Android (the
// kernel clears the pages) and the stages of a merge need their textures one after the other, so reuse saves both time and peak memory.
// A block is NOT zeroed. Empty chunks are kept while a new one stays within the peak so far, and given back otherwise,
// so the pool does not raise the peak.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <list>
#include <atomic>
#include <map>
#include <mutex>
#include <thread>

namespace mfsrv2 {

class MemoryPool {
public:
    struct Chunk {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t type = 0;
        uint64_t size = 0, used = 0;
        void* host = nullptr;                      // mapped once, for as long as the chunk lives
        std::map<uint64_t, uint64_t> free;         // offset -> bytes
    };
    struct Block {
        Chunk* chunk = nullptr;
        uint64_t offset = 0, bytes = 0;
        void* host() const { return chunk && chunk->host ? static_cast<char*>(chunk->host) + offset : nullptr; }
    };
    MemoryPool(VkDevice d, uint64_t granularity) : dev_(d), gran_(granularity) {}
    ~MemoryPool();
    Block take(const VkMemoryRequirements& r, uint32_t type, bool map, const char* name);
    void give(const Block& b);
    uint64_t spare();                              // bytes held and not in use
    void trim();                                   // gives back the empty chunks
    // Gets empty chunks of `size` bytes, until the pool holds `count` times that, on a thread of its own: the kernel clears their pages while the merge does something else.
    void reserve(uint32_t type, uint64_t size, int count, bool map);
    void settle() { if (ahead_.joinable()) stop_ = true, ahead_.join(); }

private:
    static constexpr uint64_t kChunk = 32ull << 20;
    bool fit(Chunk& c, uint64_t bytes, uint64_t align, Block& out);
    VkDevice dev_;
    uint64_t gran_;
    std::list<Chunk> chunks_;
    uint64_t most_ = 0;                            // most bytes held at once so far
    std::mutex m_;
    std::thread ahead_;
    std::atomic<bool> stop_{false};
};

}  // namespace mfsrv2
