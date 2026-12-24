// SPDX-License-Identifier: Apache-2.0
#include "fatal.hpp"
#include "memory_pool.hpp"

#include "memguard.hpp"
#include "vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>

namespace mfsrv2 {

MemoryPool::~MemoryPool() {
    for (auto& c : chunks_) vkFreeMemory(dev_, c.mem, nullptr), memguard::release(c.size);
}

bool MemoryPool::fit(Chunk& c, uint64_t bytes, uint64_t align, Block& out) {
    auto best = c.free.end();
    for (auto i = c.free.begin(); i != c.free.end(); ++i)   // offsets are multiples of every alignment asked for so far or get padded
        if ((i->first + align - 1) / align * align + bytes <= i->first + i->second && (best == c.free.end() || i->second < best->second)) best = i;
    if (best == c.free.end()) return false;
    const uint64_t a = best->first, n = best->second, o = (a + align - 1) / align * align;
    c.free.erase(best);
    if (o > a) c.free[a] = o - a;
    if (a + n > o + bytes) c.free[o + bytes] = a + n - o - bytes;
    c.used += bytes;
    out = {&c, o, bytes};
    return true;
}

MemoryPool::Block MemoryPool::take(const VkMemoryRequirements& r, uint32_t type, bool map, const char* name) {
    std::lock_guard<std::mutex> l(m_);
    const uint64_t align = std::max<uint64_t>({r.alignment, gran_, 4096}), bytes = (r.size + align - 1) / align * align;
    Block b;
    for (auto& c : chunks_)
        if (c.type == type && fit(c, bytes, align, b)) return b;
    for (auto i = chunks_.begin(); i != chunks_.end();)     // nothing fits: empty chunks go before a new one comes
        if (!i->used) vkFreeMemory(dev_, i->mem, nullptr), memguard::release(i->size), i = chunks_.erase(i);
        else ++i;
    const uint64_t size = bytes >= kChunk / 4 ? bytes : kChunk;   // big ones exactly, small ones share
    if (std::getenv("MFSRV2_MEM_LOG")) {                    // what is in use and what is held when the pool has to grow
        uint64_t used = 0, held = 0;
        for (auto& c : chunks_) used += c.used, held += c.size;
        say("pool + %llu MiB for %s (%.1f), type %u; used %llu of %llu MiB\n", (unsigned long long)(size >> 20), name, bytes / 1048576.0, type, (unsigned long long)(used >> 20), (unsigned long long)(held >> 20));
    }
    memguard::allocate(size, name);
    chunks_.emplace_back();
    Chunk& c = chunks_.back();
    c.type = type, c.size = size, c.free[0] = size;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = size, ai.memoryTypeIndex = type;
    MFSRV2_VK(vkAllocateMemory(dev_, &ai, nullptr, &c.mem));
    if (map) MFSRV2_VK(vkMapMemory(dev_, c.mem, 0, VK_WHOLE_SIZE, 0, &c.host));
    fit(c, bytes, align, b);
    return b;
}

void MemoryPool::give(const Block& b) {
    if (!b.chunk) return;
    std::lock_guard<std::mutex> l(m_);
    b.chunk->used -= b.bytes;
    auto& f = b.chunk->free;
    auto i = f.emplace(b.offset, b.bytes).first;
    if (auto n = std::next(i); n != f.end() && i->first + i->second == n->first) i->second += n->second, f.erase(n);
    if (i != f.begin()) if (auto p = std::prev(i); p->first + p->second == i->first) p->second += i->second, f.erase(i);
}

void MemoryPool::trim() {
    std::lock_guard<std::mutex> l(m_);
    for (auto i = chunks_.begin(); i != chunks_.end();)
        if (!i->used) vkFreeMemory(dev_, i->mem, nullptr), memguard::release(i->size), i = chunks_.erase(i);
        else ++i;
}

}  // namespace mfsrv2
