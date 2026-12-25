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
    settle();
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
    const uint64_t size = bytes >= kChunk / 4 ? bytes : kChunk;   // big ones exactly, small ones share
    const bool tight = memguard::tight(size);               // little memory: hold nothing that is not in use
    uint64_t now = 0;
    for (auto& c : chunks_) now += c.size;
    while (tight || now + size > most_) {                   // nothing fits: empty chunks go, the small ones first, until the new one stays within the peak so far
        auto least = chunks_.end();
        for (auto i = chunks_.begin(); i != chunks_.end(); ++i)
            if (!i->used && (least == chunks_.end() || i->size < least->size)) least = i;
        if (least == chunks_.end()) break;
        now -= least->size, vkFreeMemory(dev_, least->mem, nullptr), memguard::release(least->size), chunks_.erase(least);
    }
    most_ = std::max(most_, now + size);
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

void MemoryPool::reserve(uint32_t type, uint64_t size, int count, bool map) {
    settle(), stop_ = false;
    ahead_ = std::thread([=, this] {
        for (int i = 0; i < count && !stop_ && !memguard::tight(size); ++i) {
            {
                std::lock_guard<std::mutex> l(m_);               // what the merge has fetched itself meanwhile counts
                uint64_t held = size;
                for (auto& q : chunks_) held += q.size;
                if (held > size * (uint64_t)count) return;
            }
            Chunk c;
            c.type = type, c.size = size, c.free[0] = size;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = size, ai.memoryTypeIndex = type;
            if (vkAllocateMemory(dev_, &ai, nullptr, &c.mem) != VK_SUCCESS) return;       // only a head start: take() allocates what is missing
            if (map && vkMapMemory(dev_, c.mem, 0, VK_WHOLE_SIZE, 0, &c.host) != VK_SUCCESS) { vkFreeMemory(dev_, c.mem, nullptr); return; }
            memguard::allocate(size, "memory ahead");
            std::lock_guard<std::mutex> l(m_);
            chunks_.push_back(std::move(c));
            uint64_t now = 0;
            for (auto& q : chunks_) now += q.size;
            most_ = std::max(most_, now);
        }
    });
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

uint64_t MemoryPool::spare() {
    std::lock_guard<std::mutex> l(m_);
    uint64_t n = 0;
    for (auto& c : chunks_) n += c.size - c.used;
    return n;
}

void MemoryPool::trim() {
    std::lock_guard<std::mutex> l(m_);
    for (auto i = chunks_.begin(); i != chunks_.end();)
        if (!i->used) vkFreeMemory(dev_, i->mem, nullptr), memguard::release(i->size), i = chunks_.erase(i);
        else ++i;
}

}  // namespace mfsrv2
