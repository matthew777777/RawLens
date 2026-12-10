// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Memory and disk space for the CRAW recorder.
#include <jni.h>

#include <fcntl.h>
#include <linux/falloc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {

// PayloadPool: anonymous mappings, so that a slot sized for the worst case takes
// memory only for the pages an encoded frame wrote.
JNIEXPORT jobject JNICALL
Java_com_matthew_rawlens_CrawWriter_payloadMap(JNIEnv* env, jobject, jint bytes) {
    if (bytes <= 0) return nullptr;
    const auto size = static_cast<size_t>(bytes);
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    jobject buffer = env->NewDirectByteBuffer(p, bytes);
    if (!buffer) munmap(p, size);
    return buffer;
}

// The buffer must not be used afterwards.
JNIEXPORT void JNICALL
Java_com_matthew_rawlens_CrawWriter_payloadUnmap(JNIEnv* env, jobject, jobject buffer) {
    void* p = buffer ? env->GetDirectBufferAddress(buffer) : nullptr;
    if (p) munmap(p, static_cast<size_t>(env->GetDirectBufferCapacity(buffer)));
}

// RecordingSpace: blocks behind the end of the file; its size stays.
JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_CrawWriter_reserveSpace(JNIEnv*, jobject, jint fd, jlong offset, jlong bytes) {
    return fallocate64(fd, FALLOC_FL_KEEP_SIZE, offset, bytes) == 0;
}

// Truncating a file to its own size frees the blocks behind it.
JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_CrawWriter_releaseSpace(JNIEnv*, jobject, jint fd) {
    struct stat64 s{};
    return fstat64(fd, &s) == 0 && ftruncate64(fd, s.st_size) == 0;
}

}  // extern "C"
