// SPDX-License-Identifier: Apache-2.0
#include <craw/AutoCodec.h>
#include <craw/CodecNames.h>
#include <craw/Encoder.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>

#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif

namespace craw {
namespace {

constexpr uint32_t kWidth = 2048, kHeight = 1024;
constexpr int kWarmUpSpans = 3;

// Smooth shading, edges and noise, 10-bit: costs about what camera frames cost.
std::vector<uint16_t> testFrame() {
    std::vector<uint16_t> raw(size_t(kWidth) * kHeight);
    uint32_t s = 1;
    for (uint32_t y = 0; y < kHeight; ++y)
        for (uint32_t x = 0; x < kWidth; ++x) {
            const bool green = ((x ^ y) & 1) == 0;
            uint32_t v = 64 + (x * 220 + y * 180) / 2048;
            if (((x / 90) ^ (y / 70)) & 1) v += v / 2;
            if (green) v += v / 2;
            s = s * 1664525u + 1013904223u;
            const uint32_t n = ((s >> 28) + ((s >> 22) & 15)) * (16 + v / 16) / 64;
            raw[size_t(y) * kWidth + x] = uint16_t(std::min<uint32_t>(v + n, 1023));
        }
    return raw;
}

// Chips with four fast cores that still count as low-end. Codec 5 fits their
// processor alone, but not a whole recording.
constexpr std::string_view kLowEndSocs[] = {
    "s5e8835",  // Exynos 1380: Galaxy M35, A35, A54
};
constexpr size_t kMinFastCores = 4;

std::vector<long> deviceCapacity() {
    std::vector<long> v;
#ifdef __linux__
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    for (long c = 0; c < n; ++c) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
        long value = 0;
        if (!(f >> value)) return {};
        v.push_back(value);
    }
#endif
    return v;
}

}  // namespace

std::vector<unsigned> fastCores(const std::vector<long>& capacity) {
    if (capacity.empty() || *std::min_element(capacity.begin(), capacity.end()) <= 0) return {};
    const long slowest = *std::min_element(capacity.begin(), capacity.end());
    // One group can span several clusters with nearly the same speed. The next
    // group starts at the first core that is clearly faster than the slowest.
    long next = 0;
    for (long c : capacity)
        if (c * 10 >= slowest * 16 && (next == 0 || c < next)) next = c;
    std::vector<unsigned> cores;
    for (size_t i = 0; i < capacity.size(); ++i)
        if (next == 0 || capacity[i] >= next) cores.push_back(unsigned(i));
    return cores;
}

const std::vector<unsigned>& deviceFastCores() {
    static const std::vector<unsigned> cores = fastCores(deviceCapacity());
    return cores;
}

void pinToFastCores() {
#ifdef __linux__
    thread_local bool done = false;
    if (done) return;
    done = true;
    const std::vector<unsigned>& cores = deviceFastCores();
    if (cores.empty() || long(cores.size()) == sysconf(_SC_NPROCESSORS_CONF)) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (unsigned c : cores) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof set, &set);  // best effort
#endif
}

bool lowEndPhone(const std::vector<unsigned>& fast, std::string_view socModel) {
    if (!fast.empty() && fast.size() < kMinFastCores) return true;
    const auto same = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    };
    for (std::string_view soc : kLowEndSocs)
        if (std::equal(soc.begin(), soc.end(), socModel.begin(), socModel.end(), same)) return true;
    return false;
}

bool lowEndPhone(std::string_view socModel) { return lowEndPhone(deviceFastCores(), socModel); }

std::vector<CodecSpeed> measureCodecSpeeds(unsigned workers, unsigned milliseconds) {
    using Clock = std::chrono::steady_clock;
    workers = std::clamp(workers, 1u, 64u);
    const std::chrono::duration<double> span(std::max(milliseconds, 20u) / 1e3);
    std::vector<CodecSpeed> speeds;
    for (const CodecInfo& codec : kCodecs)
        if (codec.lossless) speeds.push_back({codec.id, 0});
    const std::vector<uint16_t> frame = testFrame();
    std::vector<std::vector<double>> rates(workers, std::vector<double>(speeds.size(), 0.0));
    // One set of threads runs a fixed timetable without pauses: warm-up, then
    // each codec in turn. New or idle threads start on slow cores at low clocks;
    // a recording does not stay there.
    const auto t0 = Clock::now();
    auto work = [&](unsigned i) {
        try {
            pinToFastCores();
            const std::vector<uint16_t> raw = frame;  // own copy, like a recorder
            std::vector<uint8_t> out(raw.size() * 2 + (1u << 20));
            std::vector<double> busy(speeds.size(), 0.0);
            std::vector<unsigned> frames(speeds.size(), 0);
            FrameDesc d;
            d.width = kWidth;
            d.height = kHeight;
            d.frameCrc = false;
            for (;;) {
                const auto a = Clock::now();
                const int phase = int(std::chrono::duration<double>(a - t0) / span) - kWarmUpSpans;
                if (phase >= int(speeds.size())) break;
                const size_t k = size_t(std::max(phase, 0));
                d.codec = speeds[k].id;
                encodeFrame(raw.data(), kWidth, d, out.data(), out.size());
                if (phase < 0) continue;
                busy[k] += std::chrono::duration<double>(Clock::now() - a).count();
                ++frames[k];
            }
            for (size_t k = 0; k < speeds.size(); ++k)
                if (busy[k] > 0) rates[i][k] = frames[k] * double(raw.size()) / 1e6 / busy[k];
        } catch (...) {
            // Out of memory: this worker adds nothing.
        }
    };
    std::vector<std::thread> pool;
    try {
        for (unsigned i = 0; i < workers; ++i) pool.emplace_back(work, i);
    } catch (...) {
    }
    for (std::thread& t : pool) t.join();
    for (const std::vector<double>& r : rates)
        for (size_t k = 0; k < speeds.size(); ++k) speeds[k].mpPerSecond += r[k];
    return speeds;
}

uint8_t chooseCodec(const std::vector<CodecSpeed>& speeds, uint32_t width, uint32_t height, double fps, double load) {
    const double need = requiredMpPerSecond(width, height, fps);
    uint8_t chosen = kDefaultCodec;
    double fastest = 0;
    for (const CodecInfo& codec : kCodecs)
        for (const CodecSpeed& s : speeds)
            if (codec.lossless && s.id == codec.id && s.mpPerSecond > fastest) {
                fastest = s.mpPerSecond;
                chosen = s.id;
            }
    for (const CodecInfo& codec : kCodecs)  // later entries make smaller files
        for (const CodecSpeed& s : speeds)
            if (codec.lossless && s.id == codec.id && s.mpPerSecond >= kMinAutoSpeed && s.mpPerSecond * load >= need)
                chosen = s.id;
    return chosen;
}

}  // namespace craw
